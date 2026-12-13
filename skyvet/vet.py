"""Automated multi-archive candidate vetting and artifact gatekeeper.

Provides four core verification workflows:
1. ``check_known_catalogs`` — Parallel SIMBAD (+ ``ident`` aliases and proper-motion
   back-propagation), NED, AAVSO VSX, ALeRCE/ZTF, Gaia DR4 ``science_alerts``,
   OpenAlex/arXiv literature, optional extended variable/binary/planet catalogs
   (Prsa+2022 TESS EB, ASAS-SN Variables, ExoFOP CTOI, Gaia DR4 Vari/NSS),
   optional local ``SkyLake`` DuckDB dedup, and optional local ``skydex`` dedup.
2. ``verify_tess_centroid`` — In-dip vs. out-of-dip 2D difference-image
   centroid offset gate (``< 0.5 px``), empirical temporal-scatter SNR,
   ``QUALITY == 0`` filtering, and background anti-correlation test.
3. ``verify_desi_exposures`` — Individual-exposure ``cframe`` matched-filter
   SNR repeat test eliminating single-exposure cosmic rays.
4. ``audit_gaia_nss_orbit`` — Quality audit of Gaia DR4 NSS two-body orbits
   (``rv_assumed_sb2``, ``highest_peaks_ratio``, ``largest_gap_in_phase``,
   ``gof``, ``significance``, solution-type-aware calibration, and dual-orbit
   period agreement for single rows or full DataFrames).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass, field
import io
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence
import urllib.parse

from astropy.io import fits
import numpy as np
import pandas as pd
import requests
import yaml

from .archives import (
    USER_AGENT,
    _atomic_write_text,
    _polite_wait,
    fetch_desi_cframe_exposures,
    gaia_tap_query,
    get_cache_dir,
    heasarc_tap_query,
)
from .lake import SkyLake
from .schemas import (
    ALERCE_ZTF_OBJECTS,
    ARXIV_API,
    CDS_SESAME_URL,
    NED_TAP_SYNC,
    OPENALEX_WORKS,
    SIMBAD_TAP_ENDPOINTS,
    VIZIER_ASU_ENDPOINTS,
    desi_arm_for_wavelength,
    parse_gaia_array,
    validate_coordinates,
)

EXOFOP_CTOI_CSV_URL = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"
_EXOFOP_CACHE_TTL_S = 86_400.0

# Generic optical/IR static catalog labels that denote a counterpart rather than
# a known variable, transient, binary, exoplanet candidate, or peculiar object.
_STATIC_SIMBAD_OTYPES = frozenset(
    {
        "",
        "*",
        "star",
        "pm*",
        "highpm*",
        "ir",
        "nir",
        "mir",
        "fir",
        "opt",
        "vis",
        "blu",
        "red",
        "uv",
    }
)
_VARIABLE_OR_CANDIDATE_SERVICES = frozenset(
    {
        "AAVSO_VSX",
        "ALeRCE_ZTF",
        "Gaia_DR4_Alerts",
        "TESS_EB_Prsa2022",
        "ASASSN_Var",
        "ExoFOP_CTOI",
        "Gaia_DR4_Vari_NSS",
    }
)
_VARIABLE_SIMBAD_TOKENS = (
    "v*",
    "eb*",
    "cv*",
    "sb*",
    "rr*",
    "lp*",
    "by*",
    "rs*",
    "el*",
    "ro*",
    "fl*",
    "cep",
    "puls",
    "nova",
    "sn",
    "mir",
    "y*o",
    "erupt",
    "trans",
    "catac",
    "sym",
    "ecl",
    "var",
    "xrb",
    "lmxb",
    "hmxb",
    "psr",
    "bh",
    "blaz",
    "bll",
    "qso",
    "agn",
    "sy",
    "pl",
)
_NED_BARE_PHOT_PREFIXES = ("WISEA ", "WISE ", "2MASS ", "SSTSL", "GALEX", "SDSS ")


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
    status: str = "CLEAR"
    complete: bool = True
    n_ok: int = 0
    n_failed: int = 0
    error_details: dict[str, str] = field(default_factory=dict)
    has_static_counterpart: bool = False
    is_known_variable_or_candidate: bool = False
    max_pm_30arcsec: float | None = None
    exact_matches: list[CatalogHit] = field(default_factory=list)
    high_pm_matches: list[CatalogHit] = field(default_factory=list)
    photometry_only_hits: list[CatalogHit] = field(default_factory=list)
    is_known_external: bool = False
    gaia_nss_self_hits: list[CatalogHit] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def summary(self) -> str:
        comp_str = "complete" if self.complete else f"INCOMPLETE ({self.n_failed} failed)"
        lines = [
            f"VetReport {self.jname} (RA={self.ra:.6f}, Dec={self.dec:+.6f}) | "
            f"status={self.status} | known={self.is_known} | "
            f"external={self.is_known_external} | "
            f"var_or_cand={self.is_known_variable_or_candidate} | "
            f"static={self.has_static_counterpart} | {comp_str}",
            f"  Services : {', '.join(f'{k}={v}' for k, v in sorted(self.services.items()))}",
        ]
        if self.error_details:
            errs = "; ".join(f"{k}: {v}" for k, v in sorted(self.error_details.items()))
            lines.append(f"  Errors   : {errs}")
        if self.aliases:
            shown = ", ".join(self.aliases[:12])
            extra_n = len(self.aliases) - 12
            suffix = f" (+{extra_n} more)" if extra_n > 0 else ""
            lines.append(f"  Aliases  : {shown}{suffix}")
        else:
            lines.append("  Aliases  : none")
        for h in self.hits[:10]:
            sep_s = f"{h.sep_arcsec:.2f}\"" if h.sep_arcsec is not None else "?"
            ot = f" ({h.object_type})" if h.object_type else ""
            tags: list[str] = []
            if h.extra.get("pm_mas_yr") is not None:
                tags.append(f"PM={h.extra['pm_mas_yr']:.1f} mas/yr")
            if h.extra.get("high_pm"):
                tags.append("high_pm")
            if h.extra.get("photometry_only"):
                tags.append("static/photometry")
            tag_s = f" [{', '.join(tags)}]" if tags else ""
            lines.append(f"  Hit      : [{h.service}] {h.identifier}{ot} @ {sep_s}{tag_s}")
        if len(self.hits) > 10:
            lines.append(f"  ... and {len(self.hits) - 10} more catalog hits")
        for lit in self.literature[:5]:
            lines.append(
                f"  Lit      : [{lit.get('source')}] ({lit.get('year', '?')}) {lit.get('title', '')[:90]}"
            )
        if len(self.literature) > 5:
            lines.append(f"  ... and {len(self.literature) - 5} more literature items")
        for sh in self.skylake_hits[:5]:
            lines.append(
                f"  SkyLake  : [{sh.get('table')}] {sh.get('match_id')} @ {sh.get('sep_arcsec', 0.0):.2f}\""
            )
        if len(self.skylake_hits) > 5:
            lines.append(f"  ... and {len(self.skylake_hits) - 5} more SkyLake hits")
        for dx in self.skydex_hits[:5]:
            lines.append(f"  Skydex   : {dx.get('finding_id')} ({dx.get('reason')})")
        if len(self.skydex_hits) > 5:
            lines.append(f"  ... and {len(self.skydex_hits) - 5} more Skydex hits")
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
    sky_residual_flag: bool = False


@dataclass
class NssOrbitAudit:
    """Result of Gaia DR4 NSS two-body orbital quality audit."""

    passed: bool
    source_id: int | None
    solution_type: str
    flags: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    n_checks_evaluated: int = 0


# ---------------------------------------------------------------------------
# Coordinate, Sexagesimal, and Object-Name Utilities
# ---------------------------------------------------------------------------


def angular_separation_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Exact Haversine spherical separation in arcseconds."""
    r1_d, d1_d = validate_coordinates(ra1, dec1, allow_wrap_ra=True)
    r2_d, d2_d = validate_coordinates(ra2, dec2, allow_wrap_ra=True)
    r1, d1, r2, d2 = map(math.radians, (r1_d, d1_d, r2_d, d2_d))
    sin_d = math.sin(0.5 * (d2 - d1))
    sin_r = math.sin(0.5 * (r2 - r1))
    a = min(1.0, max(0.0, sin_d * sin_d + math.cos(d1) * math.cos(d2) * sin_r * sin_r))
    return math.degrees(2.0 * math.asin(math.sqrt(a))) * 3600.0


def format_jname(ra: float, dec: float) -> tuple[str, str]:
    """Return ``(JHHMM±DDMM, JHHMMSS±DDMMSS)`` coordinate designations.

    Uses exact integer-second rounding with carry rollover so boundary angles
    (such as ``ra=-10.0`` or ``359.99999``) never suffer float truncation.
    """
    ra_norm, dec_f = validate_coordinates(ra, dec, allow_wrap_ra=True)
    ra_sec_tot = int(round(ra_norm * 240.0)) % 86400
    hh, rem = divmod(ra_sec_tot, 3600)
    mm, ss = divmod(rem, 60)

    sign = "+" if dec_f >= 0.0 else "-"
    dec_sec_tot = min(90 * 3600, int(round(abs(dec_f) * 3600.0)))
    dd, drem = divmod(dec_sec_tot, 3600)
    dm, ds = divmod(drem, 60)
    return (
        f"J{hh:02d}{mm:02d}{sign}{dd:02d}{dm:02d}",
        f"J{hh:02d}{mm:02d}{ss:02d}{sign}{dd:02d}{dm:02d}{ds:02d}",
    )


def parse_sky_coords(ra_val: float | str, dec_val: float | str) -> tuple[float, float]:
    """Parse decimal degrees or sexagesimal strings into validated ``(ra_deg, dec_deg)``."""
    if not isinstance(ra_val, str) and not isinstance(dec_val, str):
        return validate_coordinates(float(ra_val), float(dec_val))

    ra_s = str(ra_val).strip()
    dec_s = str(dec_val).strip()
    # Fast path for plain decimal floats (including nan/inf so validate_coordinates catches them)
    try:
        return validate_coordinates(float(ra_s), float(dec_s))
    except ValueError:
        pass

    # Sexagesimal parsing via Astropy (requires explicit h/:/d markers)
    has_sexa = any(ch in ra_s for ch in (":", "h", "H", " ")) or any(
        ch in dec_s for ch in (":", "d", "D", " ")
    )
    if not has_sexa:
        raise ValueError(f"Could not parse sky coordinates: ra={ra_val!r}, dec={dec_val!r}")

    import astropy.units as u
    from astropy.coordinates import SkyCoord

    try:
        sc = SkyCoord(ra_s, dec_s, unit=(u.hourangle, u.deg), frame="icrs")
        return validate_coordinates(float(sc.ra.deg), float(sc.dec.deg))
    except Exception as exc:
        raise ValueError(
            f"Could not parse sexagesimal sky coordinates: ra={ra_val!r}, dec={dec_val!r}"
        ) from exc


def resolve_object_name(name: str, *, timeout: int = 15) -> dict[str, Any]:
    """Resolve an astronomical object name to ICRS ``(ra, dec)`` via CDS Sesame.

    Falls back to Gaia DR4 ``science_alerts`` for ``GaiaNNxxx`` alert names and
    HEASARC TAP for ``1eRASS`` / ``2SXPS`` X-ray designations.
    """
    clean = _norm_alias(name)
    if not clean:
        raise ValueError("Object name must be non-empty.")

    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})

    # 1. CDS Sesame (SIMBAD + NED + VizieR)
    try:
        url = f"{CDS_SESAME_URL}?{urllib.parse.quote(clean)}"
        resp = sess.get(url, timeout=timeout)
        if resp.status_code == 200:
            for line in resp.text.splitlines():
                if line.startswith("%J "):
                    parts = line.split()
                    if len(parts) >= 3:
                        ra_f, dec_f = validate_coordinates(float(parts[1]), float(parts[2]))
                        return {"name": clean, "ra": ra_f, "dec": dec_f, "resolver": "CDS_Sesame"}
    except Exception:
        pass

    # 2. Gaia Science Alerts fallback (e.g. Gaia19byg)
    if re.match(r"^Gaia\d{2}[A-Za-z]{2,}$", clean):
        escaped = clean.replace("'", "''")
        sql = (
            "SELECT TOP 1 g.source_id, g.ra, g.dec, a.name "
            "FROM gaiadr4.science_alerts AS a "
            "JOIN gaiadr4.gaia_source AS g ON a.source_id = g.source_id "
            f"WHERE a.name = '{escaped}'"
        )
        try:
            df = gaia_tap_query(sql, timeout=timeout, max_attempts=2, min_spacing=0.0, use_cache=False)
            if len(df) > 0:
                ra_f, dec_f = validate_coordinates(float(df.iloc[0]["ra"]), float(df.iloc[0]["dec"]))
                return {"name": clean, "ra": ra_f, "dec": dec_f, "resolver": "Gaia_DR4_Alerts"}
        except Exception:
            pass

    # 3. HEASARC fallback for 1eRASS / 2SXPS designations
    low = clean.lower()
    heasarc_tbl = "erass1main" if low.startswith("1erass") else ("swift2sxps" if low.startswith("2sxps") else None)
    if heasarc_tbl is not None:
        escaped = clean.replace("'", "''")
        sql = f"SELECT TOP 1 name, ra, dec FROM {heasarc_tbl} WHERE name = '{escaped}'"
        try:
            df = heasarc_tap_query(sql, timeout=timeout, max_attempts=2, min_spacing=0.0, use_cache=False)
            if len(df) > 0:
                ra_f, dec_f = validate_coordinates(float(df.iloc[0]["ra"]), float(df.iloc[0]["dec"]))
                return {"name": clean, "ra": ra_f, "dec": dec_f, "resolver": f"HEASARC_{heasarc_tbl}"}
        except Exception:
            pass

    raise ValueError(f"Could not resolve astronomical object name '{clean}' via Sesame, Gaia Alerts, or HEASARC.")


def _norm_alias(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _parse_csv(text: str) -> list[list[str]]:
    return [row for row in csv.reader(io.StringIO(text.strip())) if row]


def _min_pm_trajectory_sep_arcsec(
    ra_q: float,
    dec_q: float,
    ra_cat: float,
    dec_cat: float,
    pmra_mas_yr: float | None,
    pmdec_mas_yr: float | None,
    epoch: float | None,
) -> tuple[float, float]:
    """Compute separation (arcsec) after propagating a J2000 catalog position with PM.

    If ``epoch`` is given, propagates strictly to ``epoch`` (years); otherwise
    evaluates the minimum separation along the linear trajectory over
    ``[1990.0, 2035.0]`` (typical archival to current survey epochs).
    Returns ``(sep_arcsec, best_epoch)``.
    """
    raw_sep = angular_separation_arcsec(ra_q, dec_q, ra_cat, dec_cat)
    if pmra_mas_yr is None or pmdec_mas_yr is None:
        return raw_sep, 2000.0
    if not (math.isfinite(pmra_mas_yr) and math.isfinite(pmdec_mas_yr)):
        return raw_sep, 2000.0
    pm_tot = math.hypot(pmra_mas_yr, pmdec_mas_yr)
    if pm_tot <= 0.0:
        return raw_sep, 2000.0

    cos_dec = max(math.cos(math.radians(dec_cat)), 1e-4)

    def _sep_at(ep: float) -> float:
        dt = ep - 2000.0
        dra = (pmra_mas_yr * dt / 3_600_000.0) / cos_dec
        ddec = pmdec_mas_yr * dt / 3_600_000.0
        dec_p = max(-90.0, min(90.0, dec_cat + ddec))
        ra_p = (ra_cat + dra) % 360.0
        return angular_separation_arcsec(ra_q, dec_q, ra_p, dec_p)

    if epoch is not None:
        return _sep_at(float(epoch)), float(epoch)

    # Tangent-plane analytical minimum dt in [-10, +35] yr around J2000
    dra_arcsec = ((ra_q - ra_cat + 180.0) % 360.0 - 180.0) * 3600.0 * cos_dec
    ddec_arcsec = (dec_q - dec_cat) * 3600.0
    vx = pmra_mas_yr / 1000.0  # arcsec/yr
    vy = pmdec_mas_yr / 1000.0
    v2 = vx * vx + vy * vy
    dt_star = (dra_arcsec * vx + ddec_arcsec * vy) / v2
    dt_clamped = max(-10.0, min(35.0, dt_star))
    best_ep = 2000.0 + dt_clamped
    return _sep_at(best_ep), best_ep


def _is_photometry_only_hit(hit: CatalogHit) -> bool:
    if hit.extra.get("photometry_only"):
        return True
    if hit.service == "SIMBAD":
        return hit.object_type.strip().lower() in _STATIC_SIMBAD_OTYPES
    if hit.service == "NED":
        ot = hit.object_type.strip()
        zval = hit.extra.get("z")
        if not ot and zval is None:
            return True
        if not ot and any(hit.identifier.upper().startswith(p) for p in _NED_BARE_PHOT_PREFIXES):
            return True
    return False


def _is_variable_or_candidate_hit(hit: CatalogHit) -> bool:
    if hit.service in _VARIABLE_OR_CANDIDATE_SERVICES:
        return True
    ot = hit.object_type.strip().lower()
    if not ot or ot in _STATIC_SIMBAD_OTYPES:
        return False
    return any(tok in ot for tok in _VARIABLE_SIMBAD_TOKENS)


# ---------------------------------------------------------------------------
# 1. Parallel Multi-Archive Candidate Vetting
# ---------------------------------------------------------------------------


def _query_simbad(
    ra: float, dec: float, radius_arcsec: float, timeout: int
) -> tuple[str, list[CatalogHit], str | None]:
    rad_deg = radius_arcsec / 3600.0
    adql = (
        f"SELECT TOP 25 oid, main_id, otype, ra, dec, pmra, pmdec, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f})) * 3600.0 AS sep_arcsec "
        f"FROM basic "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {rad_deg:.6f})) = 1 "
        f"ORDER BY sep_arcsec ASC"
    )
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})
    errs: list[str] = []

    for base in SIMBAD_TAP_ENDPOINTS:
        try:
            resp = sess.post(
                base,
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
                timeout=timeout,
            )
            if resp.status_code != 200:
                errs.append(f"{base}: HTTP {resp.status_code}")
                continue
            rows = _parse_csv(resp.text)
            if not rows or rows[0][0].lstrip().startswith("<") or "main_id" not in ",".join(rows[0]).lower():
                errs.append(f"{base}: unexpected non-CSV response")
                continue
            if len(rows) == 1:
                return "CLEAR", [], None

            oids = [r[0].strip() for r in rows[1:] if r and r[0].strip().isdigit()]
            alias_map: dict[str, list[str]] = {}
            if oids:
                id_sql = f"SELECT oidref, id FROM ident WHERE oidref IN ({', '.join(oids[:15])})"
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
                cat_ra = float(p[3])
                cat_dec = float(p[4])
                sep = angular_separation_arcsec(ra, dec, cat_ra, cat_dec)
                pmra = float(p[5]) if len(p) > 5 and p[5] else None
                pmdec = float(p[6]) if len(p) > 6 and p[6] else None
                pm_tot = math.hypot(pmra, pmdec) if (pmra is not None and pmdec is not None) else None
                aliases = sorted(set([main_id] + alias_map.get(oid, [])))
                extra: dict[str, Any] = {
                    "oid": oid,
                    "ra": cat_ra,
                    "dec": cat_dec,
                }
                if pmra is not None and pmdec is not None and pm_tot is not None:
                    extra["pmra"] = round(pmra, 3)
                    extra["pmdec"] = round(pmdec, 3)
                    extra["pm_mas_yr"] = round(pm_tot, 2)
                    if pm_tot > 100.0:
                        extra["high_pm"] = True
                if otype.strip().lower() in _STATIC_SIMBAD_OTYPES:
                    extra["photometry_only"] = True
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
            return ("MATCH_FOUND" if hits else "CLEAR"), hits, None
        except Exception as exc:
            errs.append(f"{base}: {type(exc).__name__}: {exc}")
            continue
    return "UNAVAILABLE", [], "; ".join(errs) or "All SIMBAD mirrors unavailable"


def _query_ned(
    ra: float, dec: float, radius_arcsec: float, timeout: int
) -> tuple[str, list[CatalogHit], str | None]:
    rad_deg = radius_arcsec / 3600.0
    adql = (
        f"SELECT TOP 20 prefname, prefphytype, ra, dec, z, "
        f"DISTANCE(POINT('J2000', ra, dec), POINT('J2000', {ra:.6f}, {dec:.6f})) * 3600.0 AS sep_arcsec "
        f"FROM NEDTAP.objdir "
        f"WHERE CONTAINS(POINT('J2000', ra, dec), CIRCLE('J2000', {ra:.6f}, {dec:.6f}, {rad_deg:.6f})) = 1 "
        f"ORDER BY sep_arcsec ASC"
    )
    try:
        resp = requests.get(
            NED_TAP_SYNC,
            params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return "UNAVAILABLE", [], f"HTTP {resp.status_code}"
        rows = _parse_csv(resp.text)
        if not rows or rows[0][0].lstrip().startswith("<") or "prefname" not in ",".join(rows[0]).lower():
            return "UNAVAILABLE", [], "Unexpected non-CSV response from NED TAP"
        if len(rows) == 1:
            return "CLEAR", [], None
        hits: list[CatalogHit] = []
        for p in rows[1:]:
            if len(p) < 4 or not p[2] or not p[3]:
                continue
            sep = angular_separation_arcsec(ra, dec, float(p[2]), float(p[3]))
            name = _norm_alias(p[0])
            raw_type = p[1].strip()
            zval = float(p[4]) if len(p) >= 5 and p[4] else None
            extra: dict[str, Any] = {}
            if zval is not None:
                extra["z"] = zval
            if not raw_type and zval is None:
                extra["photometry_only"] = True
            hits.append(
                CatalogHit(
                    service="NED",
                    identifier=name,
                    object_type=raw_type,
                    sep_arcsec=round(sep, 3),
                    aliases=[name],
                    extra=extra,
                )
            )
        hits.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)
        return ("MATCH_FOUND" if hits else "CLEAR"), hits, None
    except Exception as exc:
        return "UNAVAILABLE", [], f"{type(exc).__name__}: {exc}"


def _is_html_error_response(text: str) -> bool:
    head = text[:1200].lstrip().lower()
    if head.startswith(("<!doctype", "<html", "<head", "<title", "<body")):
        return True
    if "<html" in head and ("maintenance" in head or "error" in head or "unavailable" in head):
        return True
    return False


def _vizier_asu_get(params: dict[str, str], timeout: int) -> tuple[str | None, str | None]:
    """Query VizieR ASU TSV across CfA and CDS mirrors, rejecting HTML error/maintenance pages."""
    errs: list[str] = []
    for base in VIZIER_ASU_ENDPOINTS:
        try:
            resp = requests.get(
                base, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout
            )
            if resp.status_code != 200:
                errs.append(f"{base}: HTTP {resp.status_code}")
                continue
            txt = resp.text
            if _is_html_error_response(txt):
                errs.append(f"{base}: HTML error/maintenance page returned")
                continue
            if "VizieR" not in txt and "RAJ2000" not in txt:
                errs.append(f"{base}: unexpected non-VizieR response")
                continue
            return txt, None
        except Exception as exc:
            errs.append(f"{base}: {type(exc).__name__}: {exc}")
            continue
    return None, "; ".join(errs) or "All VizieR mirrors unavailable"


def _query_vsx(
    ra: float, dec: float, radius_arcsec: float, timeout: int
) -> tuple[str, list[CatalogHit], str | None]:
    params = {
        "-source": "B/vsx/vsx",
        "-c": f"{ra:.6f} {dec:+.6f}",
        "-c.rs": f"{radius_arcsec:.1f}",
        "-out": "Name,Type,Period,RAJ2000,DEJ2000",
        "-out.max": "15",
    }
    txt, err = _vizier_asu_get(params, timeout)
    if txt is None:
        return "UNAVAILABLE", [], err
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
    return ("MATCH_FOUND" if hits else "CLEAR"), hits, None


def _query_alerce(
    ra: float, dec: float, radius_arcsec: float, timeout: int
) -> tuple[str, list[CatalogHit], str | None]:
    try:
        resp = requests.get(
            ALERCE_ZTF_OBJECTS,
            params={
                "ra": f"{ra:.6f}",
                "dec": f"{dec:.6f}",
                "radius": f"{radius_arcsec:.1f}",
                "page_size": "15",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return "UNAVAILABLE", [], f"HTTP {resp.status_code}"
        data = resp.json()
        items = data.get("items")
        if not isinstance(items, list):
            return "UNAVAILABLE", [], "Unexpected JSON payload (missing 'items')"
        if not items:
            return "CLEAR", [], None
        hits: list[CatalogHit] = []
        for it in items:
            oid = str(it.get("oid") or "").strip()
            mra, mdec = it.get("meanra"), it.get("meandec")
            sep = (
                round(angular_separation_arcsec(ra, dec, float(mra), float(mdec)), 3)
                if mra is not None and mdec is not None
                else None
            )
            raw_cls = str(it.get("class") or "").strip()
            extra: dict[str, Any] = {"ndet": it.get("ndet")}
            if not raw_cls or raw_cls.lower() in {"none", "stellar", "star", "unclassified"}:
                extra["photometry_only"] = True
            hits.append(
                CatalogHit(
                    service="ALeRCE_ZTF",
                    identifier=oid,
                    object_type=raw_cls,
                    sep_arcsec=sep,
                    aliases=[oid] if oid else [],
                    extra=extra,
                )
            )
        hits.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)
        return "MATCH_FOUND", hits, None
    except Exception as exc:
        return "UNAVAILABLE", [], f"{type(exc).__name__}: {exc}"


def _query_gaia_science_alerts(
    ra: float,
    dec: float,
    radius_arcsec: float,
    timeout: int,
    *,
    use_cache: bool = False,
) -> tuple[str, list[CatalogHit], str | None]:
    """Two-step Gaia DR4 lookup via ``gaia_tap_query`` (with retries/backoff)."""
    rad_deg = radius_arcsec / 3600.0
    attempts = 1 if timeout <= 3 else 3
    try:
        q1 = (
            f"SELECT TOP 15 source_id, ra, dec, "
            f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f})) AS dist_deg "
            f"FROM gaiadr4.gaia_source "
            f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {rad_deg:.6f})) "
            f"ORDER BY dist_deg ASC"
        )
        df1 = gaia_tap_query(
            q1,
            timeout=timeout,
            max_attempts=attempts,
            min_spacing=0.0,
            use_cache=use_cache,
        )
        if len(df1) == 0:
            return "CLEAR", [], None

        sep_map: dict[str, float] = {}
        sids: list[str] = []
        # Iterate columns directly (never df.iterrows(), which casts int64 source_id to float64!)
        for sid_val, r_val, d_val in zip(
            df1["source_id"].tolist(),
            df1["ra"].tolist() if "ra" in df1.columns else [None] * len(df1),
            df1["dec"].tolist() if "dec" in df1.columns else [None] * len(df1),
        ):
            if pd.isna(sid_val):
                continue
            sid = str(int(sid_val))
            sids.append(sid)
            if r_val is not None and d_val is not None and not pd.isna(r_val) and not pd.isna(d_val):
                sep_map[sid] = angular_separation_arcsec(ra, dec, float(r_val), float(d_val))
        if not sids:
            return "CLEAR", [], None

        q2 = (
            f"SELECT source_id, name, transit_id FROM gaiadr4.science_alerts "
            f"WHERE source_id IN ({', '.join(sids)})"
        )
        df2 = gaia_tap_query(
            q2,
            timeout=timeout,
            max_attempts=attempts,
            min_spacing=0.0,
            use_cache=use_cache,
        )
        if len(df2) == 0:
            return "CLEAR", [], None

        hits: list[CatalogHit] = []
        tids_col = df2["transit_id"].tolist() if "transit_id" in df2.columns else [None] * len(df2)
        for sid_val, name_val, tid_val in zip(
            df2["source_id"].tolist(),
            df2["name"].tolist(),
            tids_col,
        ):
            if pd.isna(sid_val):
                continue
            sid = str(int(sid_val))
            alert_name = _norm_alias(str(name_val))
            tid_str = "" if tid_val is None or pd.isna(tid_val) else str(tid_val)
            hits.append(
                CatalogHit(
                    service="Gaia_DR4_Alerts",
                    identifier=alert_name,
                    object_type="ScienceAlert",
                    sep_arcsec=round(sep_map.get(sid, 0.0), 3),
                    aliases=[alert_name, f"Gaia DR4 {sid}"],
                    extra={"source_id": sid, "transit_id": tid_str},
                )
            )
        hits.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)
        return ("MATCH_FOUND" if hits else "CLEAR"), hits, None
    except Exception as exc:
        return "UNAVAILABLE", [], f"{type(exc).__name__}: {exc}"


# --- Extended Variable / Binary / Exoplanet Catalogs (Mission 1 field feedback) ---


def _query_tess_eb_prsa(
    ra: float, dec: float, radius_arcsec: float, timeout: int
) -> tuple[str, list[CatalogHit], str | None]:
    """Query Prsa et al. (2022) TESS Eclipsing Binary catalog (VizieR J/ApJS/258/16/tess-ebs)."""
    params = {
        "-source": "J/ApJS/258/16/tess-ebs",
        "-c": f"{ra:.6f} {dec:+.6f}",
        "-c.rs": f"{radius_arcsec:.1f}",
        "-out": "TIC,RAJ2000,DEJ2000,Per,Morph,Tmag",
        "-out.max": "10",
    }
    txt, err = _vizier_asu_get(params, timeout)
    if txt is None:
        return "UNAVAILABLE", [], err
    hits: list[CatalogHit] = []
    for ln in txt.splitlines():
        if not ln.strip() or ln.startswith("#") or ln.startswith("-"):
            continue
        parts = [x.strip() for x in ln.split("\t")]
        if len(parts) < 5:
            continue
        try:
            vra, vdec = float(parts[1]), float(parts[2])
        except ValueError:
            continue
        tic_clean = parts[0].lstrip("0") or parts[0]
        sep = angular_separation_arcsec(ra, dec, vra, vdec)
        per = float(parts[3]) if parts[3] else None
        morph = float(parts[4]) if len(parts) > 4 and parts[4] else None
        extra: dict[str, Any] = {"tic": tic_clean}
        if per is not None:
            extra["period_days"] = per
        if morph is not None:
            extra["morphology"] = morph
        hits.append(
            CatalogHit(
                service="TESS_EB_Prsa2022",
                identifier=f"TIC {tic_clean}",
                object_type="TESS_EB",
                sep_arcsec=round(sep, 3),
                aliases=[f"TIC {tic_clean}"],
                extra=extra,
            )
        )
    hits.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)
    return ("MATCH_FOUND" if hits else "CLEAR"), hits, None


def _query_asassn_var(
    ra: float, dec: float, radius_arcsec: float, timeout: int
) -> tuple[str, list[CatalogHit], str | None]:
    """Query ASAS-SN Variable Stars catalog (VizieR II/366/catv2021)."""
    params = {
        "-source": "II/366/catv2021",
        "-c": f"{ra:.6f} {dec:+.6f}",
        "-c.rs": f"{radius_arcsec:.1f}",
        "-out": "ASASSN-V,Type,Per,Prob,RAJ2000,DEJ2000",
        "-out.max": "10",
    }
    txt, err = _vizier_asu_get(params, timeout)
    if txt is None:
        return "UNAVAILABLE", [], err
    hits: list[CatalogHit] = []
    for ln in txt.splitlines():
        if not ln.strip() or ln.startswith("#") or ln.startswith("-"):
            continue
        parts = [x.strip() for x in ln.split("\t")]
        if len(parts) < 6:
            continue
        try:
            vra, vdec = float(parts[4]), float(parts[5])
        except ValueError:
            continue
        sep = angular_separation_arcsec(ra, dec, vra, vdec)
        name = f"ASASSN-V {_norm_alias(parts[0])}"
        vtype = parts[1].strip()
        extra: dict[str, Any] = {}
        if parts[2]:
            try:
                extra["period_days"] = float(parts[2])
            except ValueError:
                pass
        if parts[3]:
            try:
                extra["prob"] = float(parts[3])
            except ValueError:
                pass
        hits.append(
            CatalogHit(
                service="ASASSN_Var",
                identifier=name,
                object_type=vtype or "Var",
                sep_arcsec=round(sep, 3),
                aliases=[name],
                extra=extra,
            )
        )
    hits.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)
    return ("MATCH_FOUND" if hits else "CLEAR"), hits, None


def _query_exofop_ctoi(
    ra: float,
    dec: float,
    radius_arcsec: float,
    timeout: int,
    *,
    cache_dir: str | Path | None = None,
) -> tuple[str, list[CatalogHit], str | None]:
    """Query ExoFOP TESS Community TOI (CTOI) catalog (disk-cached with 24h TTL)."""
    cache_path = get_cache_dir(cache_dir) / "exofop" / "exofop_ctoi.csv"
    df: pd.DataFrame | None = None
    try:
        if cache_path.exists():
            age_s = time.time() - cache_path.stat().st_mtime
            if age_s < _EXOFOP_CACHE_TTL_S and cache_path.stat().st_size > 100:
                df = pd.read_csv(cache_path, low_memory=False)
    except Exception:
        cache_path.unlink(missing_ok=True)
        df = None

    if df is None:
        try:
            resp = requests.get(EXOFOP_CTOI_CSV_URL, headers={"User-Agent": USER_AGENT}, timeout=timeout)
            if resp.status_code != 200 or "CTOI" not in resp.text[:500]:
                return "UNAVAILABLE", [], f"ExoFOP CTOI HTTP {resp.status_code}"
            _atomic_write_text(cache_path, resp.text)
            df = pd.read_csv(io.StringIO(resp.text), low_memory=False)
        except Exception as exc:
            return "UNAVAILABLE", [], f"{type(exc).__name__}: {exc}"

    if df is None or "RA" not in df.columns or "Dec" not in df.columns:
        return "UNAVAILABLE", [], "ExoFOP CTOI CSV missing RA/Dec columns"

    ras = pd.to_numeric(df["RA"], errors="coerce").to_numpy(dtype=np.float64)
    decs = pd.to_numeric(df["Dec"], errors="coerce").to_numpy(dtype=np.float64)
    rad_deg = radius_arcsec / 3600.0
    ok = np.isfinite(ras) & np.isfinite(decs) & (np.abs(decs - dec) <= rad_deg + 0.01)
    cand_idx = np.where(ok)[0]
    hits: list[CatalogHit] = []
    for idx in cand_idx:
        sep = angular_separation_arcsec(ra, dec, float(ras[idx]), float(decs[idx]))
        if sep <= radius_arcsec:
            row = df.iloc[int(idx)]
            ctoi_id = str(row.get("CTOI", "")).strip()
            tic_id = str(row.get("TIC ID", "")).strip()
            toi_prom = str(row.get("Promoted to TOI", "")).strip()
            disp = str(row.get("TFOPWG Disposition") or row.get("User Disposition") or "CTOI").strip()
            if disp.lower() == "nan":
                disp = "CTOI"
            aliases = [f"CTOI {ctoi_id}"]
            if tic_id and tic_id.lower() != "nan":
                aliases.append(f"TIC {tic_id}")
            if toi_prom and toi_prom.lower() not in {"", "nan"}:
                aliases.append(f"TOI {toi_prom}")
            hits.append(
                CatalogHit(
                    service="ExoFOP_CTOI",
                    identifier=f"CTOI {ctoi_id}",
                    object_type=disp,
                    sep_arcsec=round(sep, 3),
                    aliases=aliases,
                    extra={"tic": tic_id, "promoted_to_toi": toi_prom},
                )
            )
    hits.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)
    return ("MATCH_FOUND" if hits else "CLEAR"), hits, None


def _query_gaia_vari_nss(
    ra: float,
    dec: float,
    radius_arcsec: float,
    timeout: int,
    *,
    use_cache: bool = False,
) -> tuple[str, list[CatalogHit], str | None]:
    """Query Gaia DR4 ``vari_eclipsing_binary``, ``vari_classifier_result``, and ``nss_two_body_orbit``."""
    rad_deg = radius_arcsec / 3600.0
    attempts = 1 if timeout <= 3 else 2
    try:
        q1 = (
            f"SELECT TOP 10 source_id, ra, dec, "
            f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f})) AS dist_deg "
            f"FROM gaiadr4.gaia_source "
            f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {rad_deg:.6f})) "
            f"ORDER BY dist_deg ASC"
        )
        df1 = gaia_tap_query(q1, timeout=timeout, max_attempts=attempts, min_spacing=0.0, use_cache=use_cache)
        if len(df1) == 0:
            return "CLEAR", [], None

        sep_map: dict[str, float] = {}
        sids: list[str] = []
        for sid_val, r_val, d_val in zip(
            df1["source_id"].tolist(),
            df1["ra"].tolist() if "ra" in df1.columns else [None] * len(df1),
            df1["dec"].tolist() if "dec" in df1.columns else [None] * len(df1),
        ):
            if pd.isna(sid_val):
                continue
            sid = str(int(sid_val))
            sids.append(sid)
            if r_val is not None and d_val is not None and not pd.isna(r_val) and not pd.isna(d_val):
                sep_map[sid] = angular_separation_arcsec(ra, dec, float(r_val), float(d_val))
        if not sids:
            return "CLEAR", [], None

        sid_list = ", ".join(sids)
        hits: list[CatalogHit] = []

        # 1. Gaia DR4 NSS two-body orbits
        df_nss = gaia_tap_query(
            f"SELECT source_id, solution_type, period, significance FROM gaiadr4.nss_two_body_orbit WHERE source_id IN ({sid_list})",
            timeout=timeout, max_attempts=attempts, min_spacing=0.0, use_cache=use_cache,
        )
        if len(df_nss) > 0:
            for sid_val, st_val, per_val in zip(
                df_nss["source_id"].tolist(),
                df_nss["solution_type"].tolist() if "solution_type" in df_nss.columns else ["NSS"] * len(df_nss),
                df_nss["period"].tolist() if "period" in df_nss.columns else [None] * len(df_nss),
            ):
                if pd.isna(sid_val):
                    continue
                sid = str(int(sid_val))
                st = str(st_val or "NSS")
                per = None if per_val is None or pd.isna(per_val) else float(per_val)
                hits.append(
                    CatalogHit(
                        service="Gaia_DR4_Vari_NSS",
                        identifier=f"Gaia DR4 {sid}",
                        object_type=f"NSS:{st}",
                        sep_arcsec=round(sep_map.get(sid, 0.0), 3),
                        aliases=[f"Gaia DR4 {sid}"],
                        extra={"source_id": sid, "period_days": per, "table": "gaiadr4.nss_two_body_orbit"},
                    )
                )

        # 2. Gaia DR4 variability classifier
        df_vc = gaia_tap_query(
            f"SELECT source_id, classifier_best_class_name, classifier_best_class_prob "
            f"FROM gaiadr4.vari_classifier_result WHERE source_id IN ({sid_list})",
            timeout=timeout, max_attempts=attempts, min_spacing=0.0, use_cache=use_cache,
        )
        if len(df_vc) > 0:
            for sid_val, cls_val, prob_val in zip(
                df_vc["source_id"].tolist(),
                df_vc["classifier_best_class_name"].tolist() if "classifier_best_class_name" in df_vc.columns else ["Vari"] * len(df_vc),
                df_vc["classifier_best_class_prob"].tolist() if "classifier_best_class_prob" in df_vc.columns else [None] * len(df_vc),
            ):
                if pd.isna(sid_val):
                    continue
                sid = str(int(sid_val))
                cls = str(cls_val or "Vari")
                prob = None if prob_val is None or pd.isna(prob_val) else float(prob_val)
                hits.append(
                    CatalogHit(
                        service="Gaia_DR4_Vari_NSS",
                        identifier=f"Gaia DR4 {sid}",
                        object_type=f"Vari:{cls}",
                        sep_arcsec=round(sep_map.get(sid, 0.0), 3),
                        aliases=[f"Gaia DR4 {sid}"],
                        extra={"source_id": sid, "prob": prob, "table": "gaiadr4.vari_classifier_result"},
                    )
                )

        hits.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)
        return ("MATCH_FOUND" if hits else "CLEAR"), hits, None
    except Exception as exc:
        return "UNAVAILABLE", [], f"{type(exc).__name__}: {exc}"


def _query_literature(
    queries: Sequence[str], timeout: int
) -> tuple[str, list[dict[str, Any]], str | None]:
    if not queries:
        return "SKIPPED", [], None
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})
    oa_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    oa_mailto = (
        os.environ.get("OPENALEX_MAILTO", "").strip()
        or os.environ.get("SKYVET_CONTACT_EMAIL", "").strip()
    )

    found: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    oa_ok = False
    oa_failed = False
    arxiv_ok = False
    arxiv_failed = False
    errs: list[str] = []

    for term in list(queries)[:3]:
        # OpenAlex
        try:
            oa_params: dict[str, str] = {
                "search": f'"{term}"',
                "per-page": "3",
                "select": "title,publication_year,doi",
            }
            if oa_key:
                oa_params["api_key"] = oa_key
            if oa_mailto:
                oa_params["mailto"] = oa_mailto
            r = sess.get(OPENALEX_WORKS, params=oa_params, timeout=timeout)
            if r.status_code == 200:
                oa_ok = True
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
            elif r.status_code in (401, 403, 429):
                oa_failed = True
                hint = " (set OPENALEX_API_KEY env var)" if not oa_key else ""
                errs.append(f"OpenAlex HTTP {r.status_code}{hint}")
            else:
                oa_failed = True
                errs.append(f"OpenAlex HTTP {r.status_code}")
        except Exception as exc:
            oa_failed = True
            errs.append(f"OpenAlex {type(exc).__name__}: {exc}")

        # arXiv (respect 3-second polite spacing to avoid HTTP 429)
        try:
            _polite_wait("arxiv_api", 3.0)
            ra_resp = sess.get(
                ARXIV_API,
                params={"search_query": f'all:"{term}"', "max_results": "3"},
                timeout=timeout,
            )
            if ra_resp.status_code == 200 and "<feed" in ra_resp.text:
                arxiv_ok = True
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
            elif ra_resp.status_code == 429:
                arxiv_failed = True
                errs.append("arXiv HTTP 429 (rate limited)")
            else:
                arxiv_failed = True
                errs.append(f"arXiv HTTP {ra_resp.status_code}")
        except Exception as exc:
            arxiv_failed = True
            errs.append(f"arXiv {type(exc).__name__}: {exc}")

    err_summary = "; ".join(dict.fromkeys(errs)) if errs else None
    if found:
        return "MATCH_FOUND", found, err_summary
    if oa_failed or arxiv_failed or not (oa_ok or arxiv_ok):
        return "UNAVAILABLE", [], err_summary or "OpenAlex and arXiv unavailable"
    return "CLEAR", [], None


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

        coords = meta.get("coords")
        if isinstance(coords, dict) and coords.get("ra_deg") is not None and coords.get("dec_deg") is not None:
            try:
                sep = angular_separation_arcsec(ra, dec, float(coords["ra_deg"]), float(coords["dec_deg"]))
                if sep <= radius_arcsec:
                    reasons.append(f"cone {sep:.1f}\"")
            except (TypeError, ValueError):
                pass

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
    epoch: float | None = None,
    lake_path: str | Path | None = None,
    skydex_dir: str | Path | None = None,
    identifiers: Sequence[str] | None = None,
    check_literature: bool = True,
    check_variable_catalogs: bool = False,
    exclude_gaia_source_ids: Sequence[int | str] | None = None,
    exclude_gaia_nss_self: bool = False,
    use_cache: bool = False,
    cache_dir: str | Path | None = None,
    timeout: int = 15,
) -> VetReport:
    """Run parallel multi-archive catalog vetting and alias harvesting.

    Queries SIMBAD (ordered by distance, harvesting ``ident`` aliases and
    verifying proper-motion back-propagation for ``pm_radius_arcsec``), NED,
    AAVSO VSX, ALeRCE/ZTF, Gaia DR4 ``science_alerts``, optional OpenAlex/arXiv
    literature, optional extended variable/binary/exoplanet catalogs
    (``check_variable_catalogs=True`` adds Prsa+2022 TESS EB, ASAS-SN Variables,
    ExoFOP CTOI, and Gaia DR4 Vari/NSS), optional local ``SkyLake`` DuckDB
    dedup, and optional local ``skydex`` dedup.

    Distinguishes static counterparts (``has_static_counterpart``) and bare
    photometry (``photometry_only_hits``) from known variables/transients/
    candidates (``is_known_variable_or_candidate``), separates external catalog
    matches (``is_known_external``) from Gaia DR4 Vari/NSS self-matches
    (configurable via ``exclude_gaia_source_ids`` / ``exclude_gaia_nss_self``),
    and explicitly reports service outages via ``complete``, ``status``,
    ``n_ok``, ``n_failed``, and ``error_details``.
    """
    ra_f, dec_f = validate_coordinates(ra, dec, radius_arcsec)
    validate_coordinates(ra_f, dec_f, pm_radius_arcsec, allow_zero_radius=True)
    if epoch is not None and not math.isfinite(float(epoch)):
        raise ValueError(f"epoch must be finite, got {epoch}")

    rad_f = float(radius_arcsec)
    pm_rad_f = float(pm_radius_arcsec)
    jshort, _ = format_jname(ra_f, dec_f)
    simbad_rad = max(rad_f, pm_rad_f)
    vsx_rad = rad_f

    tasks: dict[str, Any] = {
        "SIMBAD": lambda: _query_simbad(ra_f, dec_f, simbad_rad, timeout),
        "NED": lambda: _query_ned(ra_f, dec_f, rad_f, timeout),
        "AAVSO_VSX": lambda: _query_vsx(ra_f, dec_f, vsx_rad, timeout),
        "ALeRCE_ZTF": lambda: _query_alerce(ra_f, dec_f, rad_f, timeout),
        "Gaia_DR4_Alerts": lambda: _query_gaia_science_alerts(
            ra_f, dec_f, rad_f, timeout, use_cache=use_cache
        ),
    }
    if check_variable_catalogs:
        tasks["TESS_EB_Prsa2022"] = lambda: _query_tess_eb_prsa(ra_f, dec_f, max(rad_f, 21.0), timeout)
        tasks["ASASSN_Var"] = lambda: _query_asassn_var(ra_f, dec_f, max(rad_f, 15.0), timeout)
        tasks["ExoFOP_CTOI"] = lambda: _query_exofop_ctoi(
            ra_f, dec_f, max(rad_f, 21.0), timeout, cache_dir=cache_dir
        )
        tasks["Gaia_DR4_Vari_NSS"] = lambda: _query_gaia_vari_nss(
            ra_f, dec_f, rad_f, timeout, use_cache=use_cache
        )

    services: dict[str, str] = {}
    error_details: dict[str, str] = {}
    raw_hits: list[CatalogHit] = []
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futs = {pool.submit(fn): name for name, fn in tasks.items()}
        for fut in as_completed(futs):
            name = futs[fut]
            try:
                status, hits, err = fut.result()
                services[name] = status
                if err:
                    error_details[name] = err
                raw_hits.extend(hits)
            except Exception as exc:
                services[name] = "UNAVAILABLE"
                error_details[name] = f"{type(exc).__name__}: {exc}"

    # Partition hits honestly: exact on-position vs PM-verified high-PM vs photometry-only.
    # Reject unrelated low-PM field objects lying outside radius_arcsec in the PM annulus,
    # and optionally isolate Gaia DR4 Vari/NSS target self-hits from external novelty checks.
    excl_sids: set[str] = set()
    if exclude_gaia_source_ids is not None:
        for item in exclude_gaia_source_ids:
            if item is None:
                continue
            tok = re.sub(r"^\s*Gaia\s+DR\d+\s+", "", str(item).strip(), flags=re.IGNORECASE)
            if tok:
                excl_sids.add(tok)

    kept_hits: list[CatalogHit] = []
    exact_matches: list[CatalogHit] = []
    high_pm_matches: list[CatalogHit] = []
    photometry_only_hits: list[CatalogHit] = []
    gaia_nss_self_hits: list[CatalogHit] = []

    # Track maximum proper motion within pm_radius_arcsec before annulus filtering
    pm_vals = [
        float(h.extra["pm_mas_yr"])
        for h in raw_hits
        if h.extra.get("pm_mas_yr") is not None and math.isfinite(float(h.extra["pm_mas_yr"]))
    ]
    max_pm_val: float | None = round(max(pm_vals), 2) if pm_vals else None

    for hit in raw_hits:
        sep = hit.sep_arcsec
        is_phot = _is_photometry_only_hit(hit)

        if hit.service == "Gaia_DR4_Vari_NSS":
            sid = str(hit.extra.get("source_id") or "")
            tbl = str(hit.extra.get("table") or "")
            if (sid and sid in excl_sids) or (
                exclude_gaia_nss_self and tbl == "gaiadr4.nss_two_body_orbit"
            ):
                hit.extra["gaia_self_excluded"] = True
                gaia_nss_self_hits.append(hit)
                continue

        if hit.service == "SIMBAD" and sep is not None and sep > rad_f:
            cat_ra = hit.extra.get("ra")
            cat_dec = hit.extra.get("dec")
            pmra = hit.extra.get("pmra")
            pmdec = hit.extra.get("pmdec")
            pm_tot = hit.extra.get("pm_mas_yr") or 0.0
            if cat_ra is not None and cat_dec is not None and pm_tot >= 100.0:
                sep_ep, best_ep = _min_pm_trajectory_sep_arcsec(
                    ra_f, dec_f, float(cat_ra), float(cat_dec), pmra, pmdec, epoch
                )
                hit.extra["sep_epoch_arcsec"] = round(sep_ep, 3)
                hit.extra["pm_best_epoch"] = round(best_ep, 2)
                if sep_ep <= rad_f:
                    hit.extra["pm_verified"] = True
                    hit.extra["high_pm"] = True
                    kept_hits.append(hit)
                    if is_phot:
                        photometry_only_hits.append(hit)
                    else:
                        high_pm_matches.append(hit)
            # Low-PM / unverified annulus objects outside radius_arcsec are dropped
            continue

        kept_hits.append(hit)
        if is_phot:
            photometry_only_hits.append(hit)
        else:
            exact_matches.append(hit)

    # Update service status if all raw hits were filtered (annulus stars or excluded Gaia self-hits)
    if services.get("SIMBAD") == "MATCH_FOUND" and not any(h.service == "SIMBAD" for h in kept_hits):
        services["SIMBAD"] = "CLEAR"
    if services.get("Gaia_DR4_Vari_NSS") == "MATCH_FOUND" and not any(
        h.service == "Gaia_DR4_Vari_NSS" for h in kept_hits
    ):
        services["Gaia_DR4_Vari_NSS"] = "CLEAR"

    kept_hits.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)
    exact_matches.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)
    high_pm_matches.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)
    photometry_only_hits.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)
    gaia_nss_self_hits.sort(key=lambda h: h.sep_arcsec if h.sep_arcsec is not None else 9e9)

    # Harvest deduplicated aliases from user identifiers + verified hits
    alias_order: list[str] = []
    seen_alias: set[str] = set()

    def _add_alias(tok: str) -> None:
        clean = _norm_alias(tok)
        if clean and clean.upper() not in seen_alias:
            seen_alias.add(clean.upper())
            alias_order.append(clean)

    for ident in identifiers or ():
        _add_alias(ident)
    for hit in kept_hits:
        _add_alias(hit.identifier)
        for al in hit.aliases:
            _add_alias(al)

    # Literature search
    lit_hits: list[dict[str, Any]] = []
    if check_literature:
        lit_terms: list[str] = []
        for ident in identifiers or ():
            if len(ident.strip()) >= 4:
                lit_terms.append(ident.strip())
        for hit in exact_matches + high_pm_matches:
            if hit.identifier and hit.identifier not in lit_terms:
                lit_terms.append(hit.identifier)
        if jshort not in lit_terms:
            lit_terms.append(jshort)
        lit_status, lit_hits, lit_err = _query_literature(lit_terms[:3], timeout=timeout)
        services["Literature"] = lit_status
        if lit_err:
            error_details["Literature"] = lit_err
    else:
        services["Literature"] = "SKIPPED"

    # Optional local SkyLake DuckDB dedup
    skylake_hits: list[dict[str, Any]] = []
    if lake_path is not None:
        try:
            with SkyLake(lake_path, read_only=True) as lake:
                cand_df = pd.DataFrame([{"ra": ra_f, "dec": dec_f}])
                mdf = lake.dedup(cand_df, radius_arcsec=rad_f)
                skylake_hits = mdf.to_dict(orient="records")
            services["SkyLake"] = "MATCH_FOUND" if skylake_hits else "CLEAR"
        except Exception as exc:
            services["SkyLake"] = "UNAVAILABLE"
            error_details["SkyLake"] = f"{type(exc).__name__}: {exc}"

    # Optional local skydex dedup
    skydex_hits: list[dict[str, Any]] = []
    if skydex_dir is not None:
        sd_status, skydex_hits = _check_skydex_local(
            skydex_dir, ra_f, dec_f, max(rad_f, 60.0), set(alias_order)
        )
        services["Skydex"] = sd_status
        if sd_status == "UNAVAILABLE":
            error_details["Skydex"] = f"Directory not found: {skydex_dir}"

    has_static = bool(kept_hits)
    is_known_var = any(_is_variable_or_candidate_hit(h) for h in exact_matches + high_pm_matches)
    is_known = bool(exact_matches or high_pm_matches or skylake_hits or skydex_hits)
    external_matches = [
        h for h in exact_matches + high_pm_matches if h.service != "Gaia_DR4_Vari_NSS"
    ]
    is_known_external = bool(external_matches or skylake_hits or skydex_hits or lit_hits)

    n_ok = sum(1 for st in services.values() if st in {"CLEAR", "MATCH_FOUND"})
    n_failed = sum(1 for st in services.values() if st == "UNAVAILABLE")
    complete = n_failed == 0
    if is_known:
        rep_status = "KNOWN"
    elif not complete:
        rep_status = "INCOMPLETE"
    else:
        rep_status = "CLEAR"

    return VetReport(
        ra=ra_f,
        dec=dec_f,
        radius_arcsec=rad_f,
        pm_radius_arcsec=pm_rad_f,
        jname=jshort,
        is_known=is_known,
        hits=kept_hits,
        aliases=alias_order,
        services=services,
        literature=lit_hits,
        skylake_hits=skylake_hits,
        skydex_hits=skydex_hits,
        status=rep_status,
        complete=complete,
        n_ok=n_ok,
        n_failed=n_failed,
        error_details=error_details,
        has_static_counterpart=has_static,
        is_known_variable_or_candidate=is_known_var,
        max_pm_30arcsec=max_pm_val,
        exact_matches=exact_matches,
        high_pm_matches=high_pm_matches,
        photometry_only_hits=photometry_only_hits,
        is_known_external=is_known_external,
        gaia_nss_self_hits=gaia_nss_self_hits,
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


def _safe_nanmedian_2d(cube: np.ndarray) -> np.ndarray:
    """Compute per-pixel nanmedian along axis 0 without All-NaN slice warnings."""
    out = np.full(cube.shape[1:], np.nan, dtype=np.float64)
    has_fin = np.any(np.isfinite(cube), axis=0)
    if np.any(has_fin):
        rr, cc = np.where(has_fin)
        for r, c in zip(rr, cc):
            col = cube[:, r, c]
            out[r, c] = float(np.median(col[np.isfinite(col)]))
    return out


def _safe_row_nanmedian(mat: np.ndarray) -> np.ndarray:
    """Compute per-row nanmedian over 2D (n_cad, n_pix) without All-NaN warnings."""
    out = np.full(mat.shape[0], np.nan, dtype=np.float64)
    has_fin = np.any(np.isfinite(mat), axis=1)
    if np.any(has_fin):
        out[has_fin] = np.nanmedian(mat[has_fin], axis=1)
    return out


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
    in_dip_mask: np.ndarray | Sequence[bool] | None = None,
    out_dip_mask: np.ndarray | Sequence[bool] | None = None,
    *,
    time_windows: Sequence[tuple[float, float]] | None = None,
    ephemeris: tuple[float, float, float] | None = None,
    local_baseline_days: float | None = None,
    quality_mask: bool = True,
    max_offset_px: float = 0.5,
    is_brightening: bool = False,
) -> CentroidAudit:
    """Verify a TESS event using a 2D difference-image centroid and background test.

    Parameters
    ----------
    tpf_bytes_or_path : bytes | str | Path | Mapping
        Raw FITS bytes, local path to a SPOC ``_tp.fits`` file, or a dict
        containing ``{"flux": 3D cube, "aperture_mask": 2D mask (optional),
        "flux_bkg": 3D cube (optional), "time": 1D array (optional),
        "quality": 1D array (optional)}``.
    in_dip_mask, out_dip_mask : array-like of bool, optional
        Boolean cadence masks selecting in-event and baseline cadences. May be
        omitted if ``time_windows`` or ``ephemeris`` is provided.
    time_windows : Sequence[tuple[float, float]], optional
        List of ``(t_start, t_end)`` BTJD windows selecting in-event cadences.
    ephemeris : tuple[float, float, float], optional
        Periodic ``(period_days, t0_btjd, duration_days)`` ephemeris selecting
        in-transit cadences across all transits in the sector.
    local_baseline_days : float, optional
        When set (and timestamps are available), restricts out-of-event
        baseline cadences to within ``local_baseline_days`` of in-event
        cadences, removing whole-sector drift on shallow single dips.
    quality_mask : bool
        When ``True`` (default), excludes cadences with ``QUALITY != 0``.
    max_offset_px : float
        Maximum permitted centroid shift in TESS pixels (default ``0.5 px``).
    """
    flux_bkg_cube: np.ndarray | None = None
    time_arr: np.ndarray | None = None
    qual_arr: np.ndarray | None = None

    if isinstance(tpf_bytes_or_path, Mapping):
        flux_cube = np.asarray(tpf_bytes_or_path["flux"], dtype=np.float64)
        ap_raw = tpf_bytes_or_path.get("aperture_mask")
        in_ap = np.asarray(ap_raw, dtype=bool) if ap_raw is not None else None
        if "flux_bkg" in tpf_bytes_or_path and tpf_bytes_or_path["flux_bkg"] is not None:
            flux_bkg_cube = np.asarray(tpf_bytes_or_path["flux_bkg"], dtype=np.float64)
        if "time" in tpf_bytes_or_path and tpf_bytes_or_path["time"] is not None:
            time_arr = np.asarray(tpf_bytes_or_path["time"], dtype=np.float64)
        if "quality" in tpf_bytes_or_path and tpf_bytes_or_path["quality"] is not None:
            qual_arr = np.asarray(tpf_bytes_or_path["quality"], dtype=np.int64)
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
            if "TIME" in names:
                time_arr = np.asarray(tab["TIME"], dtype=np.float64)
            if "QUALITY" in names:
                qual_arr = np.asarray(tab["QUALITY"], dtype=np.int64)
            if len(hdul) > 2 and hdul[2].data is not None:
                ap_bits = np.asarray(hdul[2].data, dtype=np.int32)
                in_ap = (ap_bits & 2) > 0
            else:
                in_ap = None

    n_cad = flux_cube.shape[0]
    if in_ap is None or not np.any(in_ap):
        in_ap = np.zeros(flux_cube.shape[1:], dtype=bool)
        cr, cc = flux_cube.shape[1] // 2, flux_cube.shape[2] // 2
        in_ap[max(0, cr - 1) : cr + 2, max(0, cc - 1) : cc + 2] = True

    # Build in/out masks from time_windows or ephemeris when raw masks are omitted
    if in_dip_mask is None:
        if time_arr is None:
            raise ValueError("TIME array is required when in_dip_mask is omitted.")
        in_m = np.zeros(n_cad, dtype=bool)
        if time_windows is not None:
            for t0, t1 in time_windows:
                lo, hi = (min(float(t0), float(t1)), max(float(t0), float(t1)))
                in_m |= np.isfinite(time_arr) & (time_arr >= lo) & (time_arr <= hi)
            if out_dip_mask is None and local_baseline_days is None:
                local_baseline_days = 1.5
        elif ephemeris is not None:
            period, t0, dur = (float(ephemeris[0]), float(ephemeris[1]), float(ephemeris[2]))
            if period <= 0.0 or dur <= 0.0:
                raise ValueError(f"ephemeris period and duration must be positive, got {ephemeris}")
            phase_dt = ((time_arr - t0 + 0.5 * period) % period) - 0.5 * period
            in_m = np.isfinite(time_arr) & (np.abs(phase_dt) <= 0.5 * dur)
        else:
            raise ValueError("Provide in_dip_mask/out_dip_mask, time_windows, or ephemeris.")
    else:
        in_m = np.asarray(in_dip_mask, dtype=bool).copy()

    if out_dip_mask is None:
        if time_arr is None:
            out_m = ~in_m
        elif ephemeris is not None:
            period, t0, dur = (float(ephemeris[0]), float(ephemeris[1]), float(ephemeris[2]))
            phase_dt = ((time_arr - t0 + 0.5 * period) % period) - 0.5 * period
            out_m = np.isfinite(time_arr) & (np.abs(phase_dt) > 0.75 * dur)
        else:
            out_m = np.isfinite(time_arr) & (~in_m)
    else:
        out_m = np.asarray(out_dip_mask, dtype=bool).copy()

    if in_m.shape != (n_cad,) or out_m.shape != (n_cad,):
        raise ValueError(
            f"in_dip_mask and out_dip_mask must match cube length {n_cad}, "
            f"got {in_m.shape} and {out_m.shape}."
        )

    # Filter QUALITY == 0 and cadences with finite aperture data (eliminates All-NaN warnings)
    finite_ap = np.any(np.isfinite(flux_cube[:, in_ap]), axis=1)
    if quality_mask and qual_arr is not None:
        good_cad = finite_ap & (qual_arr == 0)
    else:
        good_cad = finite_ap
    in_m &= good_cad
    out_m &= good_cad

    # Optional flanking local baseline around in-event cadences (eliminates slow sector drift)
    use_local_linear = False
    if local_baseline_days is not None and time_arr is not None and np.any(in_m):
        lb = float(local_baseline_days)
        if not math.isfinite(lb) or lb <= 0.0:
            raise ValueError(f"local_baseline_days must be positive and finite, got {local_baseline_days}")
        in_times = time_arr[in_m & np.isfinite(time_arr)]
        if in_times.size > 0:
            t_sorted = np.sort(in_times)
            idx_r = np.searchsorted(t_sorted, time_arr)
            idx_l = np.clip(idx_r - 1, 0, t_sorted.size - 1)
            idx_r = np.clip(idx_r, 0, t_sorted.size - 1)
            dt_near = np.minimum(np.abs(time_arr - t_sorted[idx_l]), np.abs(time_arr - t_sorted[idx_r]))
            local_out = out_m & np.isfinite(time_arr) & (dt_near <= lb)
            if int(np.sum(local_out)) >= 5:
                out_m = local_out
                use_local_linear = True

    n_in = int(np.sum(in_m))
    n_out = int(np.sum(out_m))
    if n_in < 1 or n_out < 3:
        raise ValueError(f"Insufficient valid cadences for centroid audit (in={n_in}, out={n_out}).")

    img_out = _safe_nanmedian_2d(flux_cube[out_m])
    img_in = _safe_nanmedian_2d(flux_cube[in_m])

    # When using a local flanking baseline, evaluate a per-pixel linear baseline
    # at the dip midpoint so linear sector trends cancel cleanly.
    t_ref = float(np.nanmedian(time_arr[in_m])) if (use_local_linear and time_arr is not None) else 0.0
    t_out_local = (time_arr[out_m] - t_ref) if (use_local_linear and time_arr is not None) else None
    slope_map = np.zeros(flux_cube.shape[1:], dtype=np.float64)
    if use_local_linear and t_out_local is not None and np.all(np.isfinite(t_out_local)) and np.ptp(t_out_local) > 0.0:
        t_mean = float(np.mean(t_out_local))
        t_c = t_out_local - t_mean
        denom_t = float(np.sum(t_c * t_c))
        if denom_t > 1e-12:
            img_out_lin = img_out.copy()
            for r in range(flux_cube.shape[1]):
                for c in range(flux_cube.shape[2]):
                    y = flux_cube[out_m, r, c]
                    fin = np.isfinite(y)
                    if int(np.sum(fin)) >= 5:
                        tc_f = t_out_local[fin]
                        tc_m = float(np.mean(tc_f))
                        dt_f = tc_f - tc_m
                        dt2 = float(np.sum(dt_f * dt_f))
                        if dt2 > 1e-12:
                            yf = y[fin]
                            ym = float(np.mean(yf))
                            slope = float(np.sum(dt_f * (yf - ym)) / dt2)
                            slope_map[r, c] = slope
                            # Robust intercept at t = t_ref (dt = 0)
                            img_out_lin[r, c] = float(np.median(yf - slope * tc_f))
            img_out = img_out_lin

    diff_img = (img_in - img_out) if is_brightening else (img_out - img_in)

    out_peak = np.unravel_index(
        int(np.nanargmax(np.where(in_ap, np.nan_to_num(img_out, nan=-1e12), -1e12))),
        img_out.shape,
    )
    # Full-stamp difference peak search (catches off-aperture corner-pixel blends!)
    diff_peak = np.unravel_index(
        int(np.nanargmax(np.nan_to_num(diff_img, nan=-1e12))),
        diff_img.shape,
    )

    star_rc = _local_flux_centroid(img_out, (int(out_peak[0]), int(out_peak[1])), half_box=1)
    diff_rc = _local_flux_centroid(diff_img, (int(diff_peak[0]), int(diff_peak[1])), half_box=1)
    offset_px = float(math.hypot(star_rc[0] - diff_rc[0], star_rc[1] - diff_rc[1]))
    diff_in_ap = bool(in_ap[diff_peak])

    # Calibrated difference-image SNR using empirical temporal out-of-dip scatter
    # at diff_peak (detrended by local slope when local_baseline_days is active).
    rp, cp = int(diff_peak[0]), int(diff_peak[1])
    pix_out_raw = flux_cube[out_m, rp, cp]
    fin_p = np.isfinite(pix_out_raw)
    if use_local_linear and t_out_local is not None:
        pix_out = pix_out_raw[fin_p] - slope_map[rp, cp] * t_out_local[fin_p]
    else:
        pix_out = pix_out_raw[fin_p]
    bkg_pix = ~in_ap
    spatial_vals = diff_img[bkg_pix] if int(np.sum(bkg_pix & np.isfinite(diff_img))) >= 5 else diff_img
    spatial_sig = _robust_sigma(spatial_vals)

    if pix_out.size >= 5:
        sig_t = _robust_sigma(pix_out)
        se_white = 1.2533 * sig_t * math.sqrt(1.0 / n_in + 1.0 / n_out)
        block_len = max(1, min(n_in, pix_out.size // 6))
        n_blocks = pix_out.size // block_len
        if n_blocks >= 6:
            trimmed = pix_out[: n_blocks * block_len].reshape(n_blocks, block_len)
            block_meds = np.median(trimmed, axis=1)
            se_block = _robust_sigma(block_meds) * math.sqrt(1.0 + 1.0 / n_blocks)
        else:
            se_block = 0.0
        se_diff = max(se_white, se_block)
        if se_diff <= 1e-8 and spatial_sig > 1e-8:
            se_diff = spatial_sig
    else:
        se_diff = spatial_sig

    diff_snr = float(diff_img[diff_peak] / max(se_diff, 1e-9))

    # Background anti-correlation test restricted strictly to valid in+out cadences
    both_m = in_m | out_m
    ap_lc = np.full(n_cad, np.nan, dtype=np.float64)
    ap_lc[both_m] = np.nansum(flux_cube[both_m][:, in_ap], axis=1)

    bkg_lc = np.full(n_cad, np.nan, dtype=np.float64)
    use_flux_bkg = False
    if flux_bkg_cube is not None:
        bkg_sub = flux_bkg_cube[both_m][:, in_ap]
        fin_bkg = bkg_sub[np.isfinite(bkg_sub)]
        if fin_bkg.size > 0 and float(np.std(fin_bkg)) > 1e-9:
            bkg_lc[both_m] = _safe_row_nanmedian(bkg_sub)
            use_flux_bkg = True
    if not use_flux_bkg:
        if np.any(bkg_pix):
            bkg_lc[both_m] = _safe_row_nanmedian(flux_cube[both_m][:, bkg_pix])
        else:
            bkg_lc[both_m] = 0.0

    ok_corr = both_m & np.isfinite(ap_lc) & np.isfinite(bkg_lc)
    if int(np.sum(ok_corr)) >= 5 and np.std(ap_lc[ok_corr]) > 0 and np.std(bkg_lc[ok_corr]) > 0:
        bkg_r = float(np.corrcoef(ap_lc[ok_corr], bkg_lc[ok_corr])[0, 1])
    else:
        bkg_r = 0.0

    bkg_out_vals = bkg_lc[out_m & np.isfinite(bkg_lc)]
    bkg_in_vals = bkg_lc[in_m & np.isfinite(bkg_lc)]
    if bkg_out_vals.size > 0 and bkg_in_vals.size > 0:
        bkg_out_med = float(np.median(bkg_out_vals))
        bkg_in_med = float(np.median(bkg_in_vals))
        bkg_sig = _robust_sigma(bkg_out_vals)
        bkg_jump_sigma = float((bkg_in_med - bkg_out_med) / max(bkg_sig, 1e-9))
    else:
        bkg_jump_sigma = 0.0

    if is_brightening:
        bkg_artifact = bkg_jump_sigma > 3.5 and bkg_r > 0.45
    else:
        bkg_artifact = bkg_jump_sigma > 3.5 and bkg_r < -0.45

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


def _matched_filter_line_stats(
    wave: np.ndarray,
    flux: np.ndarray,
    ivar: np.ndarray,
    mask: np.ndarray,
    obs_wave: float,
    *,
    line_sigma_a: float = 1.8,
    half_win_a: float = 5.5,
) -> tuple[float | None, float | None]:
    """Return ``(snr, amplitude)`` of a Gaussian matched filter at ``obs_wave``."""
    good = (ivar > 0.0) & (mask == 0) & np.isfinite(flux) & np.isfinite(wave)
    cont_sel = good & (np.abs(wave - obs_wave) > 12.0) & (np.abs(wave - obs_wave) <= 65.0)
    if int(np.sum(cont_sel)) < 12:
        return None, None
    base = float(np.median(flux[cont_sel]))

    sel = good & (np.abs(wave - obs_wave) <= half_win_a)
    if int(np.sum(sel)) < 3:
        return None, None
    resid = flux[sel] - base
    prof = np.exp(-0.5 * ((wave[sel] - obs_wave) / line_sigma_a) ** 2)
    num = float(np.sum(resid * prof * ivar[sel]))
    den = float(np.sum(prof * prof * ivar[sel]))
    if den <= 0.0:
        return None, None
    return num / math.sqrt(den), num / den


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
    snr, _ = _matched_filter_line_stats(
        wave, flux, ivar, mask, obs_wave, line_sigma_a=line_sigma_a, half_win_a=half_win_a
    )
    return snr


def verify_desi_exposures(
    targetid: int,
    survey: str,
    program: str,
    healpix: int,
    obs_waves: Sequence[float] | Mapping[str, float],
    *,
    min_snr: float = 3.0,
    min_confirmed_frac: float = 0.5,
    direction: str | Mapping[str, str] = "emission",
    check_petal_sky: bool = True,
    sky_veto_snr: float = 5.0,
    timeout: int = 45,
    use_cache: bool = True,
    force: bool = False,
    cache_dir: str | Path | None = None,
) -> ExposureAudit:
    """Verify spectral features across individual DESI DR1 ``cframe`` exposures.

    Eliminates single-exposure cosmic rays and same-petal sky-subtraction
    residuals (OH sky lines, Milky Way H-alpha) by checking each feature's
    matched-filter SNR in every individual exposure and against the same-petal
    ``SKY`` fiber stack.

    Parameters
    ----------
    direction : {"emission", "absorption", "either"} or Mapping[str, str]
        Feature polarity to test (default ``"emission"``). Pass ``"absorption"``
        for absorption troughs (BALs, DLAs, metal absorbers), ``"either"`` for
        unsigned confirmation, or a dict mapping feature labels to directions.
    check_petal_sky : bool
        When ``True`` (default), evaluates the same-petal ``SKY`` fiber stack
        at each wavelength and flags persistent sky-subtraction residuals.
    """
    if isinstance(obs_waves, Mapping):
        wave_items = [(str(k), float(v)) for k, v in obs_waves.items()]
    else:
        wave_items = [(f"{float(w):.2f}A", float(w)) for w in obs_waves]
    if not wave_items:
        raise ValueError("obs_waves must contain at least one observed wavelength.")

    valid_dirs = {"emission", "absorption", "either"}
    if isinstance(direction, str):
        dir_default = direction.strip().lower()
        if dir_default not in valid_dirs:
            raise ValueError(f"direction must be one of {sorted(valid_dirs)}, got '{direction}'")
        dir_map: dict[str, str] = {}
    elif isinstance(direction, Mapping):
        dir_default = "emission"
        dir_map = {}
        for k, v in direction.items():
            dv = str(v).strip().lower()
            if dv not in valid_dirs:
                raise ValueError(f"direction for '{k}' must be one of {sorted(valid_dirs)}, got '{v}'")
            dir_map[str(k)] = dv
    else:
        raise TypeError("direction must be a string or Mapping[str, str].")

    frames = fetch_desi_cframe_exposures(
        targetid, survey, program, healpix,
        obs_waves=[w for _, w in wave_items],
        timeout=timeout, use_cache=use_cache, force=force, cache_dir=cache_dir,
    )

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
                "petal_sky_snrs": {},
            },
        )
        rec["arms"][fr["arm"]] = fr

    exp_list = sorted(exp_map.values(), key=lambda x: (x["night"], x["expid"]))
    n_exp = len(exp_list)

    lines_summary: dict[str, dict[str, Any]] = {}
    cosmic_ray_flag = False
    sky_residual_flag = False
    flags: list[str] = []

    for label, obs_w in wave_items:
        arm = desi_arm_for_wavelength(obs_w)
        feat_dir = dir_map.get(label, dir_default)
        snrs: list[float | None] = []
        amps: list[float | None] = []
        sky_snrs: list[float | None] = []
        sky_amps: list[float | None] = []

        for exp in exp_list:
            fr = exp["arms"].get(arm)
            if fr is None:
                snr, amp = None, None
                s_snr, s_amp = None, None
            else:
                snr, amp = _matched_filter_line_stats(
                    fr["wavelength"], fr["flux"], fr["ivar"], fr["mask"], obs_w
                )
                if fr.get("n_sky_fibers", 0) >= 3 and "sky_flux" in fr:
                    s_snr, s_amp = _matched_filter_line_stats(
                        fr["wavelength"], fr["sky_flux"], fr["sky_ivar"], fr["sky_mask"], obs_w
                    )
                else:
                    s_snr, s_amp = None, None
            exp["line_snrs"][label] = round(snr, 2) if snr is not None else None
            exp["petal_sky_snrs"][label] = round(s_snr, 2) if s_snr is not None else None
            snrs.append(snr)
            amps.append(amp)
            sky_snrs.append(s_snr)
            sky_amps.append(s_amp)

        # Signed effective SNR aligned with requested feature direction
        valid_pairs = [(s, a, ss, sa) for s, a, ss, sa in zip(snrs, amps, sky_snrs, sky_amps) if s is not None]
        if feat_dir == "emission":
            eff_snrs = [s for s, _, _, _ in valid_pairs]
        elif feat_dir == "absorption":
            eff_snrs = [-s for s, _, _, _ in valid_pairs]
        else:
            # Align sign to strongest exposure for "either"
            dom_sign = 1.0
            if valid_pairs:
                strongest = max(valid_pairs, key=lambda item: abs(item[0]))[0]
                dom_sign = 1.0 if strongest >= 0.0 else -1.0
            eff_snrs = [dom_sign * s for s, _, _, _ in valid_pairs]

        n_valid = len(eff_snrs)
        n_conf = sum(1 for s in eff_snrs if s >= min_snr)
        frac = (n_conf / n_valid) if n_valid > 0 else 0.0
        max_eff = max(eff_snrs) if eff_snrs else 0.0
        min_eff = min(eff_snrs) if eff_snrs else 0.0

        # Single-exposure artifact signature: strong in 1 exposure, absent in others
        is_cr = n_valid >= 2 and n_conf == 1 and max_eff >= 5.0 and min_eff < 1.5

        # Same-petal SKY fiber residual veto: significant sky-fiber residual with same
        # polarity AND amplitude >= 30% of the target fiber's residual in >= 2 exposures
        # (or >= 1 exposure when only 1 valid sky measurement exists).
        n_sky_contaminated = 0
        for s, a, ss, sa in valid_pairs:
            if ss is None or sa is None or a is None or abs(a) <= 1e-12:
                continue
            same_sign = (s * ss) > 0.0
            if same_sign and abs(ss) >= sky_veto_snr and (abs(sa) / abs(a)) >= 0.30:
                n_sky_contaminated += 1
        is_sky_resid = bool(check_petal_sky and n_sky_contaminated >= max(1, min(2, n_valid)))

        if is_cr:
            cosmic_ray_flag = True
            flags.append(f"{label}: single-exposure spike (max={max_eff:.1f}sigma, n_conf=1/{n_valid})")
        elif n_valid == 0:
            flags.append(f"{label}: no valid cframe coverage")
        elif frac < min_confirmed_frac or (n_valid >= 2 and n_conf < 2):
            flags.append(f"{label}: confirmed in {n_conf}/{n_valid} exposures (< required)")

        if is_sky_resid:
            sky_residual_flag = True
            flags.append(
                f"{label}: same-petal SKY fiber residual detected in {n_sky_contaminated}/{n_valid} exposures"
            )

        lines_summary[label] = {
            "obs_wave": obs_w,
            "arm": arm,
            "direction": feat_dir,
            "n_valid": n_valid,
            "n_confirmed": n_conf,
            "confirmed_frac": round(frac, 3),
            "snrs": [round(s, 2) if s is not None else None for s in snrs],
            "petal_sky_snrs": [round(s, 2) if s is not None else None for s in sky_snrs],
            "cosmic_ray_suspect": is_cr,
            "sky_residual_suspect": is_sky_resid,
        }

    clean_exps = [{k: v for k, v in exp.items() if k != "arms"} for exp in exp_list]
    if n_exp < 2:
        flags.append(f"single_exposure_target (n_exposures={n_exp})")

    passed = (n_exp >= 2) and (not cosmic_ray_flag) and (not sky_residual_flag) and (len(flags) == 0)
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
        sky_residual_flag=sky_residual_flag,
    )


# ---------------------------------------------------------------------------
# 4. Gaia DR4 NSS Two-Body Orbital Solution Audit
# ---------------------------------------------------------------------------


def _is_scalar_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (list, tuple, dict, np.ndarray)):
        return False
    try:
        res = pd.isna(val)
        return bool(res) if isinstance(res, (bool, np.bool_)) else False
    except Exception:
        return False


def _as_bool(val: Any) -> bool | None:
    if _is_scalar_missing(val):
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
    if _is_scalar_missing(val):
        return None
    try:
        f = float(val)
        return None if not math.isfinite(f) else f
    except (TypeError, ValueError):
        return None


def _as_int_or_none(val: Any) -> int | None:
    if _is_scalar_missing(val):
        return None
    if isinstance(val, bool):
        return None
    try:
        if isinstance(val, (int, np.integer)):
            return int(val)
        s = str(val).strip()
        if not s:
            return None
        f = float(s)
        if not math.isfinite(f):
            return None
        return int(f)
    except (TypeError, ValueError):
        return None


def _audit_single_nss_row(
    row: Mapping[str, Any],
    *,
    companion_orbit_row: Mapping[str, Any] | None = None,
    min_significance: float = 5.0,
    max_gof: float | None = None,
    min_gof: float = -3.0,
    max_phase_gap: float = 0.35,
    min_peaks_ratio: float = 1.2,
    max_period_rel_diff: float = 0.05,
) -> NssOrbitAudit:
    source_id = _as_int_or_none(row.get("source_id"))
    raw_st = row.get("solution_type")
    if _is_scalar_missing(raw_st):
        raw_st = row.get("nss_solution_type")
    sol_type = "UNKNOWN" if _is_scalar_missing(raw_st) or not str(raw_st).strip() else str(raw_st).strip()
    sol_low = sol_type.lower()

    is_eb = "eclipsingbinary" in sol_low
    is_sb2_class = ("sb2" in sol_low) or ("eclipsingspectro" in sol_low)
    is_sb2_solution = ("sb2" in sol_low) or (
        ("eclipsingspectro" in sol_low) and (_as_float(row.get("semi_amplitude_secondary")) is not None)
    )
    eff_max_gof = float(max_gof) if max_gof is not None else (15.0 if is_sb2_class else 5.0)

    flags: list[str] = []
    warnings_list: list[str] = []
    metrics: dict[str, Any] = {}
    n_checks = 0

    # 1. Hidden SB2 flag (expected on explicit SB2 solutions; contaminant on SB1/astrometric fits)
    sb2 = _as_bool(row.get("rv_assumed_sb2"))
    metrics["rv_assumed_sb2"] = sb2
    if sb2 is not None:
        n_checks += 1
        if sb2 is True:
            if is_sb2_solution:
                metrics["rv_assumed_sb2_expected"] = True
            else:
                flags.append("rv_assumed_sb2=True (double-lined spectroscopic binary contamination)")
    elif any(tok in sol_low for tok in ("sb1", "orbitalalternative")):
        warnings_list.append("rv_assumed_sb2_absent (join gaiadr4.gaia_source to verify SB2 status)")

    if sol_low == "orbitalalternative":
        warnings_list.append("solution_type=OrbitalAlternative (secondary/non-primary astrometric fit)")

    # 2. highest_peaks_ratio (Gaia DR4 array literal like '(1.956746, NaN)')
    hpr_raw = row.get("highest_peaks_ratio")
    hpr_vals = [] if _is_scalar_missing(hpr_raw) else parse_gaia_array(hpr_raw)
    finite_hpr = [v for v in hpr_vals if math.isfinite(v)]
    primary_hpr = finite_hpr[0] if finite_hpr else None
    metrics["highest_peaks_ratio_parsed"] = finite_hpr
    metrics["highest_peaks_ratio_primary"] = primary_hpr
    if primary_hpr is not None:
        n_checks += 1
        if primary_hpr < min_peaks_ratio:
            flags.append(f"low_highest_peaks_ratio={primary_hpr:.3f} < {min_peaks_ratio}")

    # 3. largest_gap_in_phase
    gap = _as_float(row.get("largest_gap_in_phase"))
    metrics["largest_gap_in_phase"] = gap
    if gap is not None:
        n_checks += 1
        if gap > max_phase_gap:
            flags.append(f"large_phase_gap={gap:.3f} > {max_phase_gap}")

    # 4. Goodness of fit (gof)
    gof = _as_float(row.get("gof"))
    metrics["gof"] = gof
    metrics["max_gof_applied"] = eff_max_gof
    if gof is not None:
        n_checks += 1
        if gof > eff_max_gof:
            flags.append(f"high_gof={gof:.2f} > {eff_max_gof:.1f}")
        elif gof < min_gof:
            warnings_list.append(f"overfit_or_inflated_err_gof={gof:.2f} < {min_gof}")

    # 5. Orbital significance (respect Gaia DR4 EclipsingBinary significance=0.0 placeholder)
    sig = _as_float(row.get("significance"))
    metrics["significance"] = sig
    if sig is not None:
        if is_eb and sig == 0.0:
            metrics["significance_placeholder"] = True
            g_rank = _as_float(row.get("g_rank"))
            metrics["g_rank"] = g_rank
            if g_rank is not None:
                n_checks += 1
                if g_rank < 0.5:
                    warnings_list.append(f"low_eb_g_rank={g_rank:.3f} < 0.5")
            else:
                n_checks += 1
                warnings_list.append("eclipsing_binary_placeholder_significance=0.0")
        else:
            n_checks += 1
            if sig < min_significance:
                flags.append(f"low_significance={sig:.2f} < {min_significance}")

    # 6. Dual-orbit period agreement
    p1 = _as_float(row.get("period"))
    p2 = (
        _as_float(companion_orbit_row.get("period"))
        if companion_orbit_row is not None
        else _as_float(row.get("period_alt") if not _is_scalar_missing(row.get("period_alt")) else row.get("period_secondary"))
    )
    metrics["period"] = p1
    if p1 is not None and p2 is not None and p1 > 0.0 and p2 > 0.0:
        n_checks += 1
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

    if n_checks == 0:
        flags.append("insufficient_data (no auditable NSS quality fields present)")

    return NssOrbitAudit(
        passed=len(flags) == 0,
        source_id=source_id,
        solution_type=sol_type,
        flags=flags,
        warnings=warnings_list,
        metrics=metrics,
        n_checks_evaluated=n_checks,
    )


def audit_gaia_nss_orbit(
    row: Mapping[str, Any] | pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    companion_orbit_row: Mapping[str, Any] | None = None,
    min_significance: float = 5.0,
    max_gof: float | None = None,
    min_gof: float = -3.0,
    max_phase_gap: float = 0.35,
    min_peaks_ratio: float = 1.2,
    max_period_rel_diff: float = 0.05,
) -> NssOrbitAudit | pd.DataFrame:
    """Audit one Gaia DR4 ``nss_two_body_orbit`` row or a full DataFrame of solutions.

    When passed a ``pd.DataFrame`` (or sequence of row dicts), automatically pairs
    rows sharing the same ``source_id`` to check dual-orbit period concordance and
    returns a tidy ``pd.DataFrame`` with one audit record per input row.
    """
    if isinstance(row, pd.DataFrame):
        rows_list = [r for _, r in row.iterrows()]
        is_batch = True
    elif isinstance(row, (list, tuple)):
        rows_list = list(row)
        is_batch = True
    elif isinstance(row, (Mapping, pd.Series)):
        return _audit_single_nss_row(
            row,
            companion_orbit_row=companion_orbit_row,
            min_significance=min_significance,
            max_gof=max_gof,
            min_gof=min_gof,
            max_phase_gap=max_phase_gap,
            min_peaks_ratio=min_peaks_ratio,
            max_period_rel_diff=max_period_rel_diff,
        )
    else:
        raise TypeError(f"Expected Mapping, Series, DataFrame, or Sequence[Mapping], got {type(row).__name__}")

    if not is_batch:
        raise AssertionError("Unreachable")

    # Group companion rows by source_id for automatic dual-orbit concordance checking
    by_sid: dict[int, list[int]] = {}
    for i, r in enumerate(rows_list):
        sid = _as_int_or_none(r.get("source_id"))
        if sid is not None:
            by_sid.setdefault(sid, []).append(i)

    records: list[dict[str, Any]] = []
    for i, r in enumerate(rows_list):
        sid = _as_int_or_none(r.get("source_id"))
        comp = companion_orbit_row
        if comp is None and sid is not None and len(by_sid.get(sid, [])) > 1:
            for j in by_sid[sid]:
                if j != i and _as_float(rows_list[j].get("period")) is not None:
                    comp = rows_list[j]
                    break
        aud = _audit_single_nss_row(
            r,
            companion_orbit_row=comp,
            min_significance=min_significance,
            max_gof=max_gof,
            min_gof=min_gof,
            max_phase_gap=max_phase_gap,
            min_peaks_ratio=min_peaks_ratio,
            max_period_rel_diff=max_period_rel_diff,
        )
        records.append(
            {
                "source_id": aud.source_id,
                "solution_type": aud.solution_type,
                "passed": aud.passed,
                "n_checks_evaluated": aud.n_checks_evaluated,
                "n_flags": len(aud.flags),
                "flags": "; ".join(aud.flags),
                "warnings": "; ".join(aud.warnings),
                "period": aud.metrics.get("period"),
                "significance": aud.metrics.get("significance"),
                "gof": aud.metrics.get("gof"),
            }
        )
    return pd.DataFrame(records)


__all__ = [
    "CatalogHit",
    "CentroidAudit",
    "EXOFOP_CTOI_CSV_URL",
    "ExposureAudit",
    "NssOrbitAudit",
    "VetReport",
    "angular_separation_arcsec",
    "audit_gaia_nss_orbit",
    "check_known_catalogs",
    "format_jname",
    "parse_sky_coords",
    "resolve_object_name",
    "verify_desi_exposures",
    "verify_tess_centroid",
]
