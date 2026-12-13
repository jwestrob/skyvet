"""Automated multi-archive candidate vetting and artifact gatekeeper.

Provides four core verification workflows:
1. ``check_known_catalogs`` — Parallel SIMBAD (+ ``ident`` aliases), NED,
   AAVSO VSX, ALeRCE/ZTF, Gaia DR4 ``science_alerts``, OpenAlex/arXiv,
   optional local ``SkyLake`` DuckDB dedup, and optional ``skydex`` dedup.
2. ``verify_tess_centroid`` — In-dip vs. out-of-dip 2D difference-image
   centroid offset gate (``< 0.5 px``) + background anti-correlation test.
3. ``verify_desi_exposures`` — Individual-exposure ``cframe`` matched-filter
   SNR repeat test eliminating single-exposure cosmic rays.
4. ``audit_gaia_nss_orbit`` — Quality audit of Gaia DR4 NSS two-body orbits
   (``rv_assumed_sb2``, ``highest_peaks_ratio``, ``largest_gap_in_phase``,
   ``gof``, ``significance``, and dual-orbit period agreement).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass, field
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
import urllib.parse

from astropy.io import fits
import numpy as np
import pandas as pd
import requests
import yaml

from .archives import USER_AGENT, fetch_desi_cframe_exposures
from .lake import SkyLake
from .schemas import (
    ALERCE_ZTF_OBJECTS,
    ARXIV_API,
    GAIA_TAP_SYNC,
    NED_TAP_SYNC,
    OPENALEX_WORKS,
    SIMBAD_TAP_ENDPOINTS,
    VIZIER_ASU_ENDPOINTS,
    desi_arm_for_wavelength,
    parse_gaia_array,
)


# ---------------------------------------------------------------------------
# Structured Audit Reports
# ---------------------------------------------------------------------------


@dataclass
class CatalogHit:
    """Single catalog match returned by ``check_known_catalogs``."""

    service: str
    identifier: str
    object_type: str = ""
    sep_arcsec: float | None = None
    aliases: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class VetReport:
    """Consolidated multi-archive vetting and deduplication report."""

    ra: float
    dec: float
    radius_arcsec: float
    pm_radius_arcsec: float
    jname: str
    is_known: bool
    hits: list[CatalogHit] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)
    services: dict[str, str] = field(default_factory=dict)
    literature: list[dict[str, Any]] = field(default_factory=list)
    skylake_hits: list[dict[str, Any]] = field(default_factory=list)
    skydex_hits: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def summary(self) -> str:
        lines = [
            f"VetReport {self.jname} (RA={self.ra:.6f}, Dec={self.dec:+.6f}) | known={self.is_known}",
            f"  Services : {', '.join(f'{k}={v}' for k, v in sorted(self.services.items()))}",
            f"  Aliases  : {', '.join(self.aliases[:12]) if self.aliases else 'none'}",
        ]
        for h in self.hits[:10]:
            sep_s = f"{h.sep_arcsec:.2f}\"" if h.sep_arcsec is not None else "?"
            ot = f" ({h.object_type})" if h.object_type else ""
            lines.append(f"  Hit      : [{h.service}] {h.identifier}{ot} @ {sep_s}")
        for lit in self.literature[:5]:
            lines.append(
                f"  Lit      : [{lit.get('source')}] ({lit.get('year', '?')}) {lit.get('title', '')[:90]}"
            )
        for sh in self.skylake_hits[:5]:
            lines.append(
                f"  SkyLake  : [{sh.get('table')}] {sh.get('match_id')} @ {sh.get('sep_arcsec', 0.0):.2f}\""
            )
        for dx in self.skydex_hits[:5]:
            lines.append(f"  Skydex   : {dx.get('finding_id')} ({dx.get('reason')})")
        return "\n".join(lines)


@dataclass
class CentroidAudit:
    """Result of 2D TESS Target Pixel File difference-image centroid audit."""

    passed: bool
    centroid_offset_px: float
    centroid_offset_arcsec: float
    star_centroid_rc: tuple[float, float]
    diff_centroid_rc: tuple[float, float]
    out_peak_rc: tuple[int, int]
    diff_peak_rc: tuple[int, int]
    diff_in_aperture: bool
    diff_snr: float
    bkg_pearson_r: float
    bkg_jump_sigma: float
    bkg_artifact: bool
    n_in_cadences: int
    n_out_cadences: int
    flags: list[str] = field(default_factory=list)


@dataclass
class ExposureAudit:
    """Result of DESI DR1 individual-exposure ``cframe`` repeat verification."""

    targetid: int
    survey: str
    program: str
    healpix: int
    n_exposures: int
    passed: bool
    cosmic_ray_flag: bool
    lines: dict[str, dict[str, Any]] = field(default_factory=dict)
    exposures: list[dict[str, Any]] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


@dataclass
class NssOrbitAudit:
    """Result of Gaia DR4 NSS two-body orbital quality audit."""

    passed: bool
    source_id: int | None
    solution_type: str
    flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Coordinate & Identifier Utilities
# ---------------------------------------------------------------------------


def angular_separation_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Exact Haversine spherical separation in arcseconds."""
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    sin_d = math.sin(0.5 * (d2 - d1))
    sin_r = math.sin(0.5 * (r2 - r1))
    a = min(1.0, sin_d * sin_d + math.cos(d1) * math.cos(d2) * sin_r * sin_r)
    return math.degrees(2.0 * math.asin(math.sqrt(a))) * 3600.0


def format_jname(ra: float, dec: float) -> tuple[str, str]:
    """Return ``(JHHMM±DDMM, JHHMMSS±DDMMSS)`` coordinate designations."""
    ra_norm = ra % 360.0
    h_tot = ra_norm / 15.0
    hh = int(h_tot)
    m_tot = (h_tot - hh) * 60.0
    mm = int(m_tot)
    ss = int((m_tot - mm) * 60.0)
    sign = "+" if dec >= 0.0 else "-"
    ad = abs(dec)
    dd = int(ad)
    dm_tot = (ad - dd) * 60.0
    dm = int(dm_tot)
    ds = int((dm_tot - dm) * 60.0)
    return f"J{hh:02d}{mm:02d}{sign}{dd:02d}{dm:02d}", f"J{hh:02d}{mm:02d}{ss:02d}{sign}{dd:02d}{dm:02d}{ds:02d}"


def _norm_alias(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _parse_csv(text: str) -> list[list[str]]:
    return [row for row in csv.reader(io.StringIO(text.strip())) if row]


# ---------------------------------------------------------------------------
# 1. Parallel Multi-Archive Candidate Vetting
# ---------------------------------------------------------------------------


def _query_simbad(
    ra: float, dec: float, radius_arcsec: float, timeout: int
) -> tuple[str, list[CatalogHit]]:
    rad_deg = radius_arcsec / 3600.0
    adql = (
        f"SELECT TOP 8 oid, main_id, otype, ra, dec, pmra, pmdec "
        f"FROM basic "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {rad_deg:.6f})) = 1"
    )
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})

    for base in SIMBAD_TAP_ENDPOINTS:
        try:
            resp = sess.post(
                base,
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
                timeout=timeout,
            )
            if resp.status_code != 200:
                continue
            rows = _parse_csv(resp.text)
            if not rows or rows[0][0].lstrip().startswith("<") or "main_id" not in ",".join(rows[0]).lower():
                continue
            if len(rows) == 1:
                return "CLEAR", []

            # Fetch aliases from ident for matched OIDs so nothing like Ton 368 / Gaia19byg is missed
            oids = [r[0].strip() for r in rows[1:] if r and r[0].strip().isdigit()]
            alias_map: dict[str, list[str]] = {}
            if oids:
                id_sql = f"SELECT oidref, id FROM ident WHERE oidref IN ({', '.join(oids[:8])})"
                try:
                    ir = sess.post(
                        base,
                        data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": id_sql},
                        timeout=timeout,
                    )
                    if ir.status_code == 200 and not ir.text.lstrip().startswith("<"):
                        irows = _parse_csv(ir.text)
                        for p in irows[1:]:
                            if len(p) >= 2:
                                alias_map.setdefault(p[0].strip(), []).append(_norm_alias(p[1]))
                except Exception:
                    pass

            hits: list[CatalogHit] = []
            for p in rows[1:]:
                if len(p) < 5 or not p[3] or not p[4]:
                    continue
                oid = p[0].strip()
                main_id = _norm_alias(p[1])
                otype = p[2].strip()
                sep = angular_separation_arcsec(ra, dec, float(p[3]), float(p[4]))
                pmra = float(p[5]) if len(p) > 5 and p[5] else None
                pmdec = float(p[6]) if len(p) > 6 and p[6] else None
                pm_tot = math.hypot(pmra, pmdec) if (pmra is not None and pmdec is not None) else None
                aliases = sorted(set([main_id] + alias_map.get(oid, [])))
                extra: dict[str, Any] = {"oid": oid}
                if pm_tot is not None:
                    extra["pm_mas_yr"] = round(pm_tot, 2)
                    if pm_tot > 100.0:
                        extra["high_pm"] = True
                hits.append(
                    CatalogHit(
                        service="SIMBAD",
                        identifier=main_id,
                        object_type=otype,
                        sep_arcsec=round(sep, 3),
                        aliases=aliases,
                        extra=extra,
                    )
                )
            hits.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)
            return ("MATCH_FOUND" if hits else "CLEAR"), hits
        except Exception:
            continue
    return "UNAVAILABLE", []


def _query_ned(
    ra: float, dec: float, radius_arcsec: float, timeout: int
) -> tuple[str, list[CatalogHit]]:
    rad_deg = radius_arcsec / 3600.0
    adql = (
        f"SELECT TOP 6 prefname, prefphytype, ra, dec, z "
        f"FROM NEDTAP.objdir "
        f"WHERE CONTAINS(POINT('J2000', ra, dec), CIRCLE('J2000', {ra:.6f}, {dec:.6f}, {rad_deg:.6f})) = 1"
    )
    try:
        resp = requests.get(
            NED_TAP_SYNC,
            params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        rows = _parse_csv(resp.text)
        if not rows or rows[0][0].lstrip().startswith("<") or "prefname" not in ",".join(rows[0]).lower():
            return "UNAVAILABLE", []
        if len(rows) == 1:
            return "CLEAR", []
        hits: list[CatalogHit] = []
        for p in rows[1:]:
            if len(p) < 4 or not p[2] or not p[3]:
                continue
            sep = angular_separation_arcsec(ra, dec, float(p[2]), float(p[3]))
            name = _norm_alias(p[0])
            zval = float(p[4]) if len(p) >= 5 and p[4] else None
            hits.append(
                CatalogHit(
                    service="NED",
                    identifier=name,
                    object_type=p[1].strip() or "Extragalactic",
                    sep_arcsec=round(sep, 3),
                    aliases=[name],
                    extra={"z": zval} if zval is not None else {},
                )
            )
        hits.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)
        return ("MATCH_FOUND" if hits else "CLEAR"), hits
    except Exception:
        return "UNAVAILABLE", []


def _query_vsx(
    ra: float, dec: float, radius_arcsec: float, timeout: int
) -> tuple[str, list[CatalogHit]]:
    params = {
        "-source": "B/vsx/vsx",
        "-c": f"{ra:.6f} {dec:+.6f}",
        "-c.rs": f"{radius_arcsec:.1f}",
        "-out": "Name,Type,Period,RAJ2000,DEJ2000",
        "-out.max": "8",
    }
    for base in VIZIER_ASU_ENDPOINTS:
        try:
            resp = requests.get(
                base, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout
            )
            txt = resp.text
            if "VizieR" not in txt and "RAJ2000" not in txt:
                continue
            hits: list[CatalogHit] = []
            for ln in txt.splitlines():
                if not ln.strip() or ln.startswith("#") or ln.startswith("-"):
                    continue
                parts = [x.strip() for x in ln.split("\t")]
                if len(parts) < 5:
                    continue
                try:
                    vra, vdec = float(parts[3]), float(parts[4])
                except ValueError:
                    continue
                sep = angular_separation_arcsec(ra, dec, vra, vdec)
                name = _norm_alias(parts[0])
                vtype = parts[1].strip()
                per = float(parts[2]) if parts[2] else None
                hits.append(
                    CatalogHit(
                        service="AAVSO_VSX",
                        identifier=name,
                        object_type=vtype,
                        sep_arcsec=round(sep, 3),
                        aliases=[name],
                        extra={"period_days": per} if per is not None else {},
                    )
                )
            hits.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)
            return ("MATCH_FOUND" if hits else "CLEAR"), hits
        except Exception:
            continue
    return "UNAVAILABLE", []


def _query_alerce(
    ra: float, dec: float, radius_arcsec: float, timeout: int
) -> tuple[str, list[CatalogHit]]:
    try:
        resp = requests.get(
            ALERCE_ZTF_OBJECTS,
            params={
                "ra": f"{ra:.6f}",
                "dec": f"{dec:.6f}",
                "radius": f"{radius_arcsec:.1f}",
                "page_size": "8",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        data = resp.json()
        items = data.get("items")
        if not isinstance(items, list):
            return "UNAVAILABLE", []
        if not items:
            return "CLEAR", []
        hits: list[CatalogHit] = []
        for it in items:
            oid = str(it.get("oid") or "").strip()
            mra, mdec = it.get("meanra"), it.get("meandec")
            sep = (
                round(angular_separation_arcsec(ra, dec, float(mra), float(mdec)), 3)
                if mra is not None and mdec is not None
                else None
            )
            cls = str(it.get("class") or ("stellar" if it.get("stellar") else "transient"))
            hits.append(
                CatalogHit(
                    service="ALeRCE_ZTF",
                    identifier=oid,
                    object_type=cls,
                    sep_arcsec=sep,
                    aliases=[oid] if oid else [],
                    extra={"ndet": it.get("ndet")},
                )
            )
        hits.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)
        return "MATCH_FOUND", hits
    except Exception:
        return "UNAVAILABLE", []


def _query_gaia_science_alerts(
    ra: float, dec: float, radius_arcsec: float, timeout: int
) -> tuple[str, list[CatalogHit]]:
    """Two-step Gaia DR4 lookup: nearby source_ids -> gaiadr4.science_alerts."""
    rad_deg = radius_arcsec / 3600.0
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})
    try:
        q1 = (
            f"SELECT TOP 15 source_id, ra, dec, "
            f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f})) AS dist_deg "
            f"FROM gaiadr4.gaia_source "
            f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {rad_deg:.6f})) "
            f"ORDER BY dist_deg ASC"
        )
        r1 = sess.post(
            GAIA_TAP_SYNC,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q1},
            timeout=timeout,
        )
        rows1 = _parse_csv(r1.text)
        if not rows1 or rows1[0][0].lstrip().startswith("<") or "source_id" not in ",".join(rows1[0]).lower():
            return "UNAVAILABLE", []
        sep_map: dict[str, float] = {}
        sids: list[str] = []
        for p in rows1[1:]:
            if len(p) >= 3 and p[0]:
                sid = p[0].strip()
                sids.append(sid)
                if p[1] and p[2]:
                    sep_map[sid] = angular_separation_arcsec(ra, dec, float(p[1]), float(p[2]))
        if not sids:
            return "CLEAR", []

        q2 = (
            f"SELECT source_id, name, transit_id FROM gaiadr4.science_alerts "
            f"WHERE source_id IN ({', '.join(sids)})"
        )
        r2 = sess.post(
            GAIA_TAP_SYNC,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q2},
            timeout=timeout,
        )
        rows2 = _parse_csv(r2.text)
        if not rows2 or rows2[0][0].lstrip().startswith("<") or "source_id" not in ",".join(rows2[0]).lower():
            return "UNAVAILABLE", []
        if len(rows2) == 1:
            return "CLEAR", []

        hits: list[CatalogHit] = []
        for p in rows2[1:]:
            if len(p) >= 2:
                sid = p[0].strip()
                alert_name = _norm_alias(p[1])
                hits.append(
                    CatalogHit(
                        service="Gaia_DR4_Alerts",
                        identifier=alert_name,
                        object_type="ScienceAlert",
                        sep_arcsec=round(sep_map.get(sid, 0.0), 3),
                        aliases=[alert_name, f"Gaia DR4 {sid}"],
                        extra={"source_id": sid, "transit_id": p[2].strip() if len(p) > 2 else ""},
                    )
                )
        hits.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)
        return ("MATCH_FOUND" if hits else "CLEAR"), hits
    except Exception:
        return "UNAVAILABLE", []


def _query_literature(queries: Sequence[str], timeout: int) -> tuple[str, list[dict[str, Any]]]:
    if not queries:
        return "SKIPPED", []
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})
    found: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    any_ok = False

    for term in list(queries)[:3]:
        # OpenAlex
        try:
            r = sess.get(
                OPENALEX_WORKS,
                params={"search": f'"{term}"', "per-page": "3", "select": "title,publication_year,doi"},
                timeout=timeout,
            )
            if r.status_code == 200:
                any_ok = True
                for w in r.json().get("results") or []:
                    title = str(w.get("title") or "").strip()
                    key = title.lower()
                    if title and key not in seen_titles:
                        seen_titles.add(key)
                        found.append(
                            {
                                "source": "OpenAlex",
                                "query": term,
                                "year": w.get("publication_year"),
                                "title": title,
                                "doi": w.get("doi"),
                            }
                        )
        except Exception:
            pass

        # arXiv
        try:
            ra_resp = sess.get(
                ARXIV_API,
                params={"search_query": f'all:"{term}"', "max_results": "3"},
                timeout=timeout,
            )
            if ra_resp.status_code == 200 and "<feed" in ra_resp.text:
                any_ok = True
                entries = re.findall(r"<entry>(.*?)</entry>", ra_resp.text, re.S)
                for ent in entries[:3]:
                    tm = re.search(r"<title>(.*?)</title>", ent, re.S)
                    pm = re.search(r"<published>(\d{4})", ent)
                    im = re.search(r"<id>(.*?)</id>", ent)
                    if tm:
                        title = re.sub(r"\s+", " ", tm.group(1)).strip()
                        key = title.lower()
                        if title and key not in seen_titles:
                            seen_titles.add(key)
                            found.append(
                                {
                                    "source": "arXiv",
                                    "query": term,
                                    "year": int(pm.group(1)) if pm else None,
                                    "title": title,
                                    "url": im.group(1).strip() if im else None,
                                }
                            )
        except Exception:
            pass

    if not any_ok:
        return "UNAVAILABLE", []
    return ("MATCH_FOUND" if found else "CLEAR"), found


def _check_skydex_local(
    skydex_dir: str | Path,
    ra: float,
    dec: float,
    radius_arcsec: float,
    aliases: set[str],
) -> tuple[str, list[dict[str, Any]]]:
    root = Path(skydex_dir).expanduser()
    findings_dir = root / "findings" if (root / "findings").is_dir() else root
    if not findings_dir.is_dir():
        return "UNAVAILABLE", []

    norm_aliases = {re.sub(r"\s+", " ", a).upper() for a in aliases if a}
    hits: list[dict[str, Any]] = []
    for md in sorted(findings_dir.glob("*.md")):
        if md.name.startswith("_"):
            continue
        try:
            txt = md.read_text(encoding="utf-8", errors="replace")
            if not txt.startswith("---"):
                continue
            parts = txt.split("---", 2)
            if len(parts) < 3:
                continue
            meta = yaml.safe_load(parts[1])
            if not isinstance(meta, dict):
                continue
        except Exception:
            continue

        fid = str(meta.get("id") or md.stem)
        reasons: list[str] = []

        # Coordinate check
        coords = meta.get("coords")
        if isinstance(coords, dict) and coords.get("ra_deg") is not None and coords.get("dec_deg") is not None:
            try:
                sep = angular_separation_arcsec(ra, dec, float(coords["ra_deg"]), float(coords["dec_deg"]))
                if sep <= radius_arcsec:
                    reasons.append(f"cone {sep:.1f}\"")
            except (TypeError, ValueError):
                pass

        # Alias/ID check
        raw_ids = meta.get("identifiers")
        entry_tokens: set[str] = set()
        if isinstance(raw_ids, list):
            entry_tokens = {re.sub(r"\s+", " ", str(x)).upper() for x in raw_ids}
        elif isinstance(raw_ids, dict):
            entry_tokens = {re.sub(r"\s+", " ", str(v)).upper() for v in raw_ids.values()}
        elif isinstance(raw_ids, str):
            entry_tokens = {re.sub(r"\s+", " ", raw_ids).upper()}
        shared = sorted(norm_aliases & entry_tokens)
        if shared:
            reasons.append(f"id match ({shared[0]})")

        if reasons:
            hits.append(
                {
                    "finding_id": fid,
                    "file": md.name,
                    "kind": str(meta.get("kind") or ""),
                    "reason": "; ".join(reasons),
                }
            )
    return ("MATCH_FOUND" if hits else "CLEAR"), hits


def check_known_catalogs(
    ra: float,
    dec: float,
    *,
    radius_arcsec: float = 15.0,
    pm_radius_arcsec: float = 30.0,
    lake_path: str | Path | None = None,
    skydex_dir: str | Path | None = None,
    identifiers: Sequence[str] | None = None,
    check_literature: bool = True,
    timeout: int = 15,
) -> VetReport:
    """Run parallel multi-archive catalog vetting and alias harvesting.

    Queries SIMBAD (at ``pm_radius_arcsec`` to catch high-proper-motion stars
    like Ton 368, harvesting full ``ident`` alias lists), NED, AAVSO VSX,
    ALeRCE/ZTF, Gaia DR4 ``science_alerts`` (catching alerts like ``Gaia19byg``),
    OpenAlex/arXiv literature, optional local ``SkyLake`` DuckDB dedup, and
    optional local ``skydex`` dedup.
    """
    jshort, _ = format_jname(ra, dec)
    simbad_rad = max(float(radius_arcsec), float(pm_radius_arcsec))
    vsx_rad = max(float(radius_arcsec), 20.0)

    tasks: dict[str, Any] = {
        "SIMBAD": lambda: _query_simbad(ra, dec, simbad_rad, timeout),
        "NED": lambda: _query_ned(ra, dec, radius_arcsec, timeout),
        "AAVSO_VSX": lambda: _query_vsx(ra, dec, vsx_rad, timeout),
        "ALeRCE_ZTF": lambda: _query_alerce(ra, dec, radius_arcsec, timeout),
        "Gaia_DR4_Alerts": lambda: _query_gaia_science_alerts(ra, dec, radius_arcsec, timeout),
    }

    services: dict[str, str] = {}
    all_hits: list[CatalogHit] = []
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futs = {pool.submit(fn): name for name, fn in tasks.items()}
        for fut in as_completed(futs):
            name = futs[fut]
            try:
                status, hits = fut.result()
                services[name] = status
                all_hits.extend(hits)
            except Exception:
                services[name] = "UNAVAILABLE"

    all_hits.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)

    # Harvest deduplicated aliases from user identifiers + every archive hit
    alias_order: list[str] = []
    seen_alias: set[str] = set()

    def _add_alias(tok: str) -> None:
        clean = _norm_alias(tok)
        if clean and clean.upper() not in seen_alias:
            seen_alias.add(clean.upper())
            alias_order.append(clean)

    for ident in identifiers or ():
        _add_alias(ident)
    for hit in all_hits:
        _add_alias(hit.identifier)
        for al in hit.aliases:
            _add_alias(al)

    # Literature search on explicit identifiers + top harvested aliases + coordinate J-name
    lit_hits: list[dict[str, Any]] = []
    if check_literature:
        lit_terms: list[str] = []
        for ident in identifiers or ():
            if len(ident.strip()) >= 4:
                lit_terms.append(ident.strip())
        for hit in all_hits:
            if hit.sep_arcsec is not None and hit.sep_arcsec <= radius_arcsec:
                if hit.identifier and hit.identifier not in lit_terms:
                    lit_terms.append(hit.identifier)
        if jshort not in lit_terms:
            lit_terms.append(jshort)
        lit_status, lit_hits = _query_literature(lit_terms[:3], timeout=timeout)
        services["Literature"] = lit_status
    else:
        services["Literature"] = "SKIPPED"

    # Optional local SkyLake DuckDB dedup
    skylake_hits: list[dict[str, Any]] = []
    if lake_path is not None:
        try:
            with SkyLake(lake_path, read_only=True) as lake:
                cand_df = pd.DataFrame([{"ra": ra, "dec": dec}])
                mdf = lake.dedup(cand_df, radius_arcsec=radius_arcsec)
                skylake_hits = mdf.to_dict(orient="records")
            services["SkyLake"] = "MATCH_FOUND" if skylake_hits else "CLEAR"
        except Exception:
            services["SkyLake"] = "UNAVAILABLE"

    # Optional local skydex dedup
    skydex_hits: list[dict[str, Any]] = []
    if skydex_dir is not None:
        sd_status, skydex_hits = _check_skydex_local(
            skydex_dir, ra, dec, max(radius_arcsec, 60.0), set(alias_order)
        )
        services["Skydex"] = sd_status

    is_known = bool(all_hits or skylake_hits or skydex_hits)
    return VetReport(
        ra=float(ra),
        dec=float(dec),
        radius_arcsec=float(radius_arcsec),
        pm_radius_arcsec=float(pm_radius_arcsec),
        jname=jshort,
        is_known=is_known,
        hits=all_hits,
        aliases=alias_order,
        services=services,
        literature=lit_hits,
        skylake_hits=skylake_hits,
        skydex_hits=skydex_hits,
    )


# ---------------------------------------------------------------------------
# 2. TESS 2D Difference-Image Centroid & Background Anti-Correlation Audit
# ---------------------------------------------------------------------------


def _robust_sigma(vals: np.ndarray) -> float:
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return 1e-9
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med)))
    return max(1.4826 * mad, 1e-9)


def _local_flux_centroid(img: np.ndarray, peak_rc: tuple[int, int], half_box: int = 1) -> tuple[float, float]:
    r0, c0 = peak_rc
    r_lo = max(0, r0 - half_box)
    r_hi = min(img.shape[0], r0 + half_box + 1)
    c_lo = max(0, c0 - half_box)
    c_hi = min(img.shape[1], c0 + half_box + 1)
    sub = np.maximum(np.nan_to_num(img[r_lo:r_hi, c_lo:c_hi], nan=0.0), 0.0)
    tot = float(np.sum(sub))
    if tot <= 0.0:
        return float(r0), float(c0)
    rr, cc = np.indices(sub.shape)
    return float(r_lo + np.sum(rr * sub) / tot), float(c_lo + np.sum(cc * sub) / tot)


def verify_tess_centroid(
    tpf_bytes_or_path: bytes | str | Path | Mapping[str, np.ndarray],
    in_dip_mask: np.ndarray | Sequence[bool],
    out_dip_mask: np.ndarray | Sequence[bool],
    *,
    max_offset_px: float = 0.5,
    is_brightening: bool = False,
) -> CentroidAudit:
    """Verify a TESS event using a 2D difference-image centroid and background test.

    Parameters
    ----------
    tpf_bytes_or_path : bytes | str | Path | Mapping
        Raw FITS bytes, local path to a SPOC ``_tp.fits`` file, or a dict
        containing ``{"flux": 3D cube, "aperture_mask": 2D mask (optional),
        "flux_bkg": 3D cube (optional)}``.
    in_dip_mask, out_dip_mask : array-like of bool
        Boolean cadence masks selecting in-event and baseline cadences.
    max_offset_px : float
        Maximum permitted centroid shift in TESS pixels (default ``0.5 px``).
    """
    flux_bkg_cube: np.ndarray | None = None
    if isinstance(tpf_bytes_or_path, Mapping):
        flux_cube = np.asarray(tpf_bytes_or_path["flux"], dtype=np.float64)
        ap_raw = tpf_bytes_or_path.get("aperture_mask")
        in_ap = np.asarray(ap_raw, dtype=bool) if ap_raw is not None else None
        if "flux_bkg" in tpf_bytes_or_path and tpf_bytes_or_path["flux_bkg"] is not None:
            flux_bkg_cube = np.asarray(tpf_bytes_or_path["flux_bkg"], dtype=np.float64)
    else:
        raw = (
            tpf_bytes_or_path
            if isinstance(tpf_bytes_or_path, (bytes, bytearray))
            else Path(tpf_bytes_or_path).read_bytes()
        )
        with fits.open(io.BytesIO(raw), memmap=False) as hdul:
            tab = hdul[1].data
            flux_cube = np.asarray(tab["FLUX"], dtype=np.float64)
            names = {c.upper() for c in tab.columns.names}
            if "FLUX_BKG" in names:
                flux_bkg_cube = np.asarray(tab["FLUX_BKG"], dtype=np.float64)
            if len(hdul) > 2 and hdul[2].data is not None:
                ap_bits = np.asarray(hdul[2].data, dtype=np.int32)
                in_ap = (ap_bits & 2) > 0
            else:
                in_ap = None

    if in_ap is None or not np.any(in_ap):
        in_ap = np.zeros(flux_cube.shape[1:], dtype=bool)
        cr, cc = flux_cube.shape[1] // 2, flux_cube.shape[2] // 2
        in_ap[max(0, cr - 1) : cr + 2, max(0, cc - 1) : cc + 2] = True

    in_m = np.asarray(in_dip_mask, dtype=bool)
    out_m = np.asarray(out_dip_mask, dtype=bool)
    n_in = int(np.sum(in_m))
    n_out = int(np.sum(out_m))
    if n_in < 1 or n_out < 3:
        raise ValueError(f"Insufficient cadences for centroid audit (in={n_in}, out={n_out}).")

    img_out = np.nanmedian(flux_cube[out_m], axis=0)
    img_in = np.nanmedian(flux_cube[in_m], axis=0)
    diff_img = (img_in - img_out) if is_brightening else (img_out - img_in)

    out_peak = np.unravel_index(
        int(np.nanargmax(np.where(in_ap, np.nan_to_num(img_out, nan=-1e12), -1e12))),
        img_out.shape,
    )
    diff_peak = np.unravel_index(
        int(np.nanargmax(np.nan_to_num(diff_img, nan=-1e12))),
        diff_img.shape,
    )

    star_rc = _local_flux_centroid(img_out, (int(out_peak[0]), int(out_peak[1])), half_box=1)
    diff_rc = _local_flux_centroid(diff_img, (int(diff_peak[0]), int(diff_peak[1])), half_box=1)
    offset_px = float(math.hypot(star_rc[0] - diff_rc[0], star_rc[1] - diff_rc[1]))
    diff_in_ap = bool(in_ap[diff_peak])

    # Difference-image peak SNR against out-of-aperture background pixels
    bkg_pix = ~in_ap
    noise_vals = diff_img[bkg_pix] if np.sum(bkg_pix & np.isfinite(diff_img)) >= 5 else diff_img
    diff_noise = _robust_sigma(noise_vals)
    diff_snr = float(diff_img[diff_peak] / max(diff_noise, 1e-9))

    # Background anti-correlation test across in+out cadences
    both_m = in_m | out_m
    ap_lc = np.nansum(flux_cube[:, in_ap], axis=1)
    if flux_bkg_cube is not None and np.nanstd(flux_bkg_cube[both_m]) > 1e-9:
        bkg_lc = np.nanmedian(flux_bkg_cube[:, in_ap], axis=1)
    elif np.any(bkg_pix):
        bkg_lc = np.nanmedian(flux_cube[:, bkg_pix], axis=1)
    else:
        bkg_lc = np.zeros(flux_cube.shape[0], dtype=np.float64)

    ok_corr = both_m & np.isfinite(ap_lc) & np.isfinite(bkg_lc)
    if int(np.sum(ok_corr)) >= 5 and np.std(ap_lc[ok_corr]) > 0 and np.std(bkg_lc[ok_corr]) > 0:
        bkg_r = float(np.corrcoef(ap_lc[ok_corr], bkg_lc[ok_corr])[0, 1])
    else:
        bkg_r = 0.0

    bkg_out_med = float(np.nanmedian(bkg_lc[out_m]))
    bkg_in_med = float(np.nanmedian(bkg_lc[in_m]))
    bkg_sig = _robust_sigma(bkg_lc[out_m])
    # Positive jump in background during dip (negative during brightening)
    bkg_jump_sigma = float((bkg_in_med - bkg_out_med) / max(bkg_sig, 1e-9))
    if is_brightening:
        bkg_artifact = (bkg_jump_sigma > 3.5 and bkg_r > 0.45)
    else:
        bkg_artifact = (bkg_jump_sigma > 3.5 and bkg_r < -0.45)

    flags: list[str] = []
    if offset_px >= max_offset_px:
        flags.append(f"centroid_offset={offset_px:.2f}px >= {max_offset_px:.2f}px")
    if not diff_in_ap:
        flags.append("diff_peak_outside_aperture")
    if diff_snr < 3.5:
        flags.append(f"low_diff_snr={diff_snr:.2f}")
    if bkg_artifact:
        flags.append(f"background_anticorr(r={bkg_r:.2f}, jump={bkg_jump_sigma:+.1f}sigma)")

    passed = len(flags) == 0
    return CentroidAudit(
        passed=passed,
        centroid_offset_px=round(offset_px, 4),
        centroid_offset_arcsec=round(offset_px * 21.0, 2),
        star_centroid_rc=(round(star_rc[0], 4), round(star_rc[1], 4)),
        diff_centroid_rc=(round(diff_rc[0], 4), round(diff_rc[1], 4)),
        out_peak_rc=(int(out_peak[0]), int(out_peak[1])),
        diff_peak_rc=(int(diff_peak[0]), int(diff_peak[1])),
        diff_in_aperture=diff_in_ap,
        diff_snr=round(diff_snr, 3),
        bkg_pearson_r=round(bkg_r, 4),
        bkg_jump_sigma=round(bkg_jump_sigma, 3),
        bkg_artifact=bkg_artifact,
        n_in_cadences=n_in,
        n_out_cadences=n_out,
        flags=flags,
    )


# ---------------------------------------------------------------------------
# 3. DESI DR1 Individual-Exposure cframe SNR Repeat Verification
# ---------------------------------------------------------------------------


def _matched_filter_line_snr(
    wave: np.ndarray,
    flux: np.ndarray,
    ivar: np.ndarray,
    mask: np.ndarray,
    obs_wave: float,
    *,
    line_sigma_a: float = 1.8,
    half_win_a: float = 5.5,
) -> float | None:
    good = (ivar > 0.0) & (mask == 0) & np.isfinite(flux) & np.isfinite(wave)
    cont_sel = good & (np.abs(wave - obs_wave) > 12.0) & (np.abs(wave - obs_wave) <= 65.0)
    if int(np.sum(cont_sel)) < 12:
        return None
    base = float(np.median(flux[cont_sel]))

    sel = good & (np.abs(wave - obs_wave) <= half_win_a)
    if int(np.sum(sel)) < 3:
        return None
    resid = flux[sel] - base
    prof = np.exp(-0.5 * ((wave[sel] - obs_wave) / line_sigma_a) ** 2)
    num = float(np.sum(resid * prof * ivar[sel]))
    den = float(np.sum(prof * prof * ivar[sel]))
    if den <= 0.0:
        return None
    return num / math.sqrt(den)


def verify_desi_exposures(
    targetid: int,
    survey: str,
    program: str,
    healpix: int,
    obs_waves: Sequence[float] | Mapping[str, float],
    *,
    min_snr: float = 3.0,
    min_confirmed_frac: float = 0.5,
    timeout: int = 45,
    use_cache: bool = True,
    force: bool = False,
    cache_dir: str | Path | None = None,
) -> ExposureAudit:
    """Verify emission lines across individual DESI DR1 ``cframe`` exposures.

    Eliminates single-exposure cosmic rays that survive coaddition by checking
    each claimed line's matched-filter SNR in every individual exposure.
    """
    if isinstance(obs_waves, Mapping):
        wave_items = [(str(k), float(v)) for k, v in obs_waves.items()]
    else:
        wave_items = [(f"{float(w):.2f}A", float(w)) for w in obs_waves]
    if not wave_items:
        raise ValueError("obs_waves must contain at least one observed wavelength.")

    frames = fetch_desi_cframe_exposures(
        targetid, survey, program, healpix,
        obs_waves=[w for _, w in wave_items],
        timeout=timeout, use_cache=use_cache, force=force, cache_dir=cache_dir,
    )

    # Group downloaded frames by (night, expid, fiber)
    exp_map: dict[tuple[int, int, int], dict[str, Any]] = {}
    for fr in frames:
        key = (fr["night"], fr["expid"], fr["fiber"])
        rec = exp_map.setdefault(
            key,
            {
                "night": fr["night"],
                "expid": fr["expid"],
                "fiber": fr["fiber"],
                "petal": fr["petal"],
                "fib_in_petal": fr["fib_in_petal"],
                "arms": {},
                "line_snrs": {},
            },
        )
        rec["arms"][fr["arm"]] = fr

    exp_list = sorted(exp_map.values(), key=lambda x: (x["night"], x["expid"]))
    n_exp = len(exp_list)

    lines_summary: dict[str, dict[str, Any]] = {}
    cosmic_ray_flag = False
    flags: list[str] = []

    for label, obs_w in wave_items:
        arm = desi_arm_for_wavelength(obs_w)
        snrs: list[float | None] = []
        for exp in exp_list:
            fr = exp["arms"].get(arm)
            if fr is None:
                snr = None
            else:
                snr = _matched_filter_line_snr(
                    fr["wavelength"], fr["flux"], fr["ivar"], fr["mask"], obs_w
                )
            exp["line_snrs"][label] = round(snr, 2) if snr is not None else None
            snrs.append(snr)

        valid_snrs = [s for s in snrs if s is not None]
        n_valid = len(valid_snrs)
        n_conf = sum(1 for s in valid_snrs if s >= min_snr)
        frac = (n_conf / n_valid) if n_valid > 0 else 0.0
        max_snr = max(valid_snrs) if valid_snrs else 0.0
        min_other = min(valid_snrs) if valid_snrs else 0.0

        # Single-exposure cosmic ray signature: strong in 1 exposure, absent in others
        is_cr = n_valid >= 2 and n_conf == 1 and max_snr >= 5.0 and min_other < 1.5
        if is_cr:
            cosmic_ray_flag = True
            flags.append(f"{label}: single-exposure spike (max={max_snr:.1f}sigma, n_conf=1/{n_valid})")
        elif n_valid == 0:
            flags.append(f"{label}: no valid cframe coverage")
        elif frac < min_confirmed_frac or (n_valid >= 2 and n_conf < 2):
            flags.append(f"{label}: confirmed in {n_conf}/{n_valid} exposures (< required)")

        lines_summary[label] = {
            "obs_wave": obs_w,
            "arm": arm,
            "n_valid": n_valid,
            "n_confirmed": n_conf,
            "confirmed_frac": round(frac, 3),
            "snrs": [round(s, 2) if s is not None else None for s in snrs],
            "cosmic_ray_suspect": is_cr,
        }

    # Strip raw numpy arrays from returned exposures list
    clean_exps = [
        {k: v for k, v in exp.items() if k != "arms"} for exp in exp_list
    ]
    if n_exp < 2:
        flags.append(f"single_exposure_target (n_exposures={n_exp})")

    passed = (n_exp >= 2) and (not cosmic_ray_flag) and (len(flags) == 0)
    return ExposureAudit(
        targetid=int(targetid),
        survey=survey,
        program=program,
        healpix=int(healpix),
        n_exposures=n_exp,
        passed=passed,
        cosmic_ray_flag=cosmic_ray_flag,
        lines=lines_summary,
        exposures=clean_exps,
        flags=flags,
    )


# ---------------------------------------------------------------------------
# 4. Gaia DR4 NSS Two-Body Orbital Solution Audit
# ---------------------------------------------------------------------------


def _as_bool(val: Any) -> bool | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    s = str(val).strip().lower()
    if s in {"true", "t", "1", "yes"}:
        return True
    if s in {"false", "f", "0", "no"}:
        return False
    return None


def _as_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def audit_gaia_nss_orbit(
    row: Mapping[str, Any],
    *,
    companion_orbit_row: Mapping[str, Any] | None = None,
    min_significance: float = 5.0,
    max_gof: float = 5.0,
    min_gof: float = -3.0,
    max_phase_gap: float = 0.35,
    min_peaks_ratio: float = 1.2,
    max_period_rel_diff: float = 0.05,
) -> NssOrbitAudit:
    """Audit a Gaia DR4 ``nss_two_body_orbit`` row for common false-positive failure modes.

    Checks:
    - ``rv_assumed_sb2`` (double-lined spectroscopic binary contamination)
    - ``highest_peaks_ratio`` (parsed via ``parse_gaia_array`` for periodogram uniqueness)
    - ``largest_gap_in_phase`` (orbital phase coverage gaps)
    - ``gof`` (Hipparcos goodness of fit)
    - ``significance`` (orbital model significance)
    - Dual-orbit period agreement (against ``companion_orbit_row`` or ``period_alt``)
    """
    sid_raw = row.get("source_id")
    source_id = int(sid_raw) if sid_raw is not None and str(sid_raw).strip() else None
    sol_type = str(row.get("solution_type") or row.get("nss_solution_type") or "UNKNOWN")

    flags: list[str] = []
    warnings_list: list[str] = []
    metrics: dict[str, Any] = {}

    # 1. Hidden SB2 flag
    sb2 = _as_bool(row.get("rv_assumed_sb2"))
    metrics["rv_assumed_sb2"] = sb2
    if sb2 is True:
        flags.append("rv_assumed_sb2=True (double-lined spectroscopic binary contamination)")

    # 2. highest_peaks_ratio (Gaia DR4 array literal like '(1.956746, NaN)')
    hpr_vals = parse_gaia_array(row.get("highest_peaks_ratio"))
    finite_hpr = [v for v in hpr_vals if math.isfinite(v)]
    primary_hpr = finite_hpr[0] if finite_hpr else None
    metrics["highest_peaks_ratio_parsed"] = finite_hpr
    metrics["highest_peaks_ratio_primary"] = primary_hpr
    if primary_hpr is not None and primary_hpr < min_peaks_ratio:
        flags.append(f"low_highest_peaks_ratio={primary_hpr:.3f} < {min_peaks_ratio}")

    # 3. largest_gap_in_phase
    gap = _as_float(row.get("largest_gap_in_phase"))
    metrics["largest_gap_in_phase"] = gap
    if gap is not None and gap > max_phase_gap:
        flags.append(f"large_phase_gap={gap:.3f} > {max_phase_gap}")

    # 4. Goodness of fit (gof)
    gof = _as_float(row.get("gof"))
    metrics["gof"] = gof
    if gof is not None:
        if gof > max_gof:
            flags.append(f"high_gof={gof:.2f} > {max_gof}")
        elif gof < min_gof:
            warnings_list.append(f"overfit_or_inflated_err_gof={gof:.2f} < {min_gof}")

    # 5. Orbital significance
    sig = _as_float(row.get("significance"))
    metrics["significance"] = sig
    if sig is not None and sig < min_significance:
        flags.append(f"low_significance={sig:.2f} < {min_significance}")

    # 6. Dual-orbit period agreement (e.g. Astrometric vs SB1 or Gaia vs TESS/ZTF)
    p1 = _as_float(row.get("period"))
    p2 = (
        _as_float(companion_orbit_row.get("period"))
        if companion_orbit_row is not None
        else _as_float(row.get("period_alt") or row.get("period_secondary"))
    )
    metrics["period"] = p1
    if p1 is not None and p2 is not None and p1 > 0.0 and p2 > 0.0:
        rel_diff = abs(p1 - p2) / min(p1, p2)
        ratio = max(p1, p2) / min(p1, p2)
        is_harmonic_2x = abs(ratio - 2.0) <= 2.0 * max_period_rel_diff
        metrics["period_alt"] = p2
        metrics["period_rel_diff"] = round(rel_diff, 5)
        metrics["period_ratio"] = round(ratio, 5)
        metrics["dual_orbit_harmonic_2x"] = is_harmonic_2x
        if rel_diff > max_period_rel_diff:
            if is_harmonic_2x:
                warnings_list.append(
                    f"dual_orbit_2x_harmonic (P1={p1:.3f}d, P2={p2:.3f}d, ratio={ratio:.3f})"
                )
            else:
                flags.append(
                    f"dual_orbit_period_discordant (P1={p1:.3f}d, P2={p2:.3f}d, rel_diff={rel_diff:.3f})"
                )

    return NssOrbitAudit(
        passed=len(flags) == 0,
        source_id=source_id,
        solution_type=sol_type,
        flags=flags,
        warnings=warnings_list,
        metrics=metrics,
    )
