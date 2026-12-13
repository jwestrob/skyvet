"""Resilient, disk-cached public astronomical archive clients.

All network fetchers cache responses under ``SKYVET_CACHE_DIR`` (default
``~/.cache/skyvet``) using deterministic content keys, enforce exponential
backoff on transient HTTP/XML errors, and avoid downloading monolithic files
when HTTP Range or unsigned S3 prefix access is available.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import threading
import time
from typing import Any, Sequence
import urllib.parse
import warnings
import xml.etree.ElementTree as ET

from astropy.io import fits
from astropy.io.votable import parse_single_table
import numpy as np
import pandas as pd
import requests

from .schemas import (
    CDS_HIPS2FITS_URL,
    GAIA_TAP_ASYNC,
    GAIA_TAP_SYNC,
    HEASARC_TAP_SYNC,
    IRSA_TAP_SYNC,
    LEGACY_CUTOUT_URL,
    SNAD_ZTF_V3_CIRCLE,
    STSCI_S3_BUCKET,
    STSCI_S3_HTTP_BASE,
    desi_arm_for_wavelength,
    desi_cframe_url,
    desi_coadd_url,
    stpubdata_kepler_prefix,
    stpubdata_tess_prefix,
)

USER_AGENT = "skyvet/0.1.0 (https://github.com/jwestrob/skyvet; scientific research)"
_RATE_LOCK = threading.Lock()
_LAST_CALL_TS: dict[str, float] = {}
_DESI_HDU_CACHE: dict[str, dict[str, Any]] = {}


def get_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Return the active disk cache directory (creating it if needed)."""
    if cache_dir is not None:
        base = Path(cache_dir).expanduser()
    elif os.environ.get("SKYVET_CACHE_DIR"):
        base = Path(os.environ["SKYVET_CACHE_DIR"]).expanduser()
    else:
        base = Path.home() / ".cache" / "skyvet"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _cache_key(namespace: str, payload: str, ext: str, cache_dir: str | Path | None = None) -> Path:
    root = get_cache_dir(cache_dir) / namespace
    root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return root / f"{digest}.{ext}"


def _make_session() -> requests.Session:
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})
    return sess


def _polite_wait(key: str, min_spacing: float) -> None:
    if min_spacing <= 0:
        return
    with _RATE_LOCK:
        now = time.monotonic()
        last = _LAST_CALL_TS.get(key, 0.0)
        wait = min_spacing - (now - last)
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL_TS[key] = time.monotonic()


def _is_xml_error_payload(text: str) -> bool:
    head = text[:600].lstrip()
    return (
        head.startswith("<?xml")
        or head.startswith("<VOTABLE")
        or head.startswith("<html")
        or head.startswith("<!DOCTYPE")
        or 'name="QUERY_STATUS" value="ERROR"' in text[:2500]
        or "name='QUERY_STATUS' value='ERROR'" in text[:2500]
    )


def _is_permanent_adql_error(snippet: str) -> bool:
    low = snippet.lower()
    return any(
        tok in low
        for tok in (
            "parseexception",
            "cannot parse",
            "unresolved",
            "unknown column",
            "unknown table",
            "does not exist",
            "syntax error",
            "unsupported format",
        )
    )


def _backoff_sleep(attempt: int, base: float = 2.0, cap: float = 22.0) -> None:
    delay = min(cap, base * (1.6 ** (attempt - 1))) + random.uniform(0.25, 1.25)
    time.sleep(delay)


def _decode_votable_to_dataframe(raw_xml: bytes) -> pd.DataFrame:
    """Parse an IVOA VOTable byte payload into a clean pandas DataFrame."""
    text_head = raw_xml[:4000].decode("utf-8", errors="ignore")
    if 'value="ERROR"' in text_head or "value='ERROR'" in text_head:
        raise RuntimeError(f"TAP VOTable error: {text_head[:1000]}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = parse_single_table(io.BytesIO(raw_xml)).to_table()
    df = table.to_pandas()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].apply(
                lambda x: x.decode("utf-8", errors="replace").strip()
                if isinstance(x, (bytes, bytearray))
                else (x.strip() if isinstance(x, str) else x)
            )
    return df


# ---------------------------------------------------------------------------
# 1. ESA Gaia TAP (Sync + IVOA UWS Async)
# ---------------------------------------------------------------------------


def gaia_tap_query(
    adql: str,
    *,
    async_mode: bool = False,
    timeout: int = 180,
    max_attempts: int = 6,
    min_spacing: float = 1.0,
    poll_interval: float = 4.0,
    max_wait_s: float = 600.0,
    use_cache: bool = True,
    force: bool = False,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Execute a synchronous or asynchronous ADQL query on ESA Gaia TAP.

    Includes disk caching, exponential backoff on transient HTTP 429/5xx or
    XML busy responses, and automatic UWS async job cleanup.
    """
    norm_sql = " ".join(adql.strip().split())
    cache_path = _cache_key("gaia_tap", f"{int(async_mode)}:{norm_sql}", "csv", cache_dir)
    if use_cache and not force and cache_path.exists():
        if cache_path.stat().st_size == 0:
            return pd.DataFrame()
        return pd.read_csv(cache_path, low_memory=False)

    sess = _make_session()
    if async_mode:
        df = _gaia_tap_async(
            sess,
            adql.strip(),
            max_attempts=max_attempts,
            poll_interval=poll_interval,
            max_wait_s=max_wait_s,
            timeout=timeout,
        )
    else:
        df = _gaia_tap_sync(
            sess,
            adql.strip(),
            max_attempts=max_attempts,
            min_spacing=min_spacing,
            timeout=timeout,
        )

    if use_cache:
        tmp = cache_path.with_suffix(".tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(cache_path)
    return df


def _gaia_tap_sync(
    sess: requests.Session,
    adql: str,
    *,
    max_attempts: int,
    min_spacing: float,
    timeout: int,
) -> pd.DataFrame:
    payload = {
        "REQUEST": "doQuery",
        "LANG": "ADQL",
        "FORMAT": "csv",
        "QUERY": adql,
    }
    last_err: Exception | str | None = None
    for attempt in range(1, max_attempts + 1):
        _polite_wait("gaia_sync", min_spacing)
        try:
            resp = sess.post(GAIA_TAP_SYNC, data=payload, timeout=timeout)
            text = resp.text
            if resp.status_code == 200 and not _is_xml_error_payload(text):
                stripped = text.strip()
                if not stripped:
                    return pd.DataFrame()
                return pd.read_csv(io.StringIO(stripped), low_memory=False)

            snippet = text[:800].replace("\n", " ")
            if resp.status_code == 400 or _is_permanent_adql_error(snippet):
                raise RuntimeError(f"Gaia TAP ADQL error (HTTP {resp.status_code}): {snippet}")
            last_err = RuntimeError(f"Gaia TAP sync HTTP {resp.status_code}: {snippet}")
        except requests.RequestException as exc:
            last_err = exc
        if attempt < max_attempts:
            _backoff_sleep(attempt)
    raise RuntimeError(f"Gaia TAP sync failed after {max_attempts} attempts: {last_err}")


def _gaia_tap_async(
    sess: requests.Session,
    adql: str,
    *,
    max_attempts: int,
    poll_interval: float,
    max_wait_s: float,
    timeout: int,
) -> pd.DataFrame:
    payload = {
        "REQUEST": "doQuery",
        "LANG": "ADQL",
        "FORMAT": "csv",
        "PHASE": "RUN",
        "QUERY": adql,
    }
    last_err: Exception | str | None = None
    for attempt in range(1, max_attempts + 1):
        job_url: str | None = None
        try:
            resp = sess.post(GAIA_TAP_ASYNC, data=payload, allow_redirects=False, timeout=60)
            if resp.status_code not in (200, 201, 303):
                snippet = resp.text[:600].replace("\n", " ")
                if resp.status_code == 400 or _is_permanent_adql_error(snippet):
                    raise RuntimeError(f"Gaia TAP async ADQL error: {snippet}")
                last_err = RuntimeError(f"Async submit HTTP {resp.status_code}: {snippet}")
                if attempt < max_attempts:
                    _backoff_sleep(attempt)
                continue

            job_url = resp.headers.get("Location")
            if not job_url:
                m = re.search(r"<uws:jobId>([^<]+)</uws:jobId>", resp.text)
                if not m:
                    raise RuntimeError(f"Gaia async missing job Location/jobId: {resp.text[:400]}")
                job_url = f"{GAIA_TAP_ASYNC}/{m.group(1)}"

            t0 = time.monotonic()
            phase = "QUEUED"
            while time.monotonic() - t0 < max_wait_s:
                time.sleep(poll_interval)
                pr = sess.get(f"{job_url}/phase", timeout=30)
                if pr.status_code == 200:
                    phase = pr.text.strip().upper()
                    if phase in {"COMPLETED", "ERROR", "ABORTED"}:
                        break
                elif pr.status_code in (500, 502, 503, 504):
                    time.sleep(3.0)

            if phase == "COMPLETED":
                res = sess.get(f"{job_url}/results/result", timeout=timeout)
                if res.status_code == 200 and not _is_xml_error_payload(res.text):
                    try:
                        sess.delete(job_url, timeout=10)
                    except Exception:
                        pass
                    stripped = res.text.strip()
                    if not stripped:
                        return pd.DataFrame()
                    return pd.read_csv(io.StringIO(stripped), low_memory=False)
                last_err = RuntimeError(f"Async download HTTP {res.status_code}: {res.text[:400]}")
            elif phase in {"ERROR", "ABORTED"}:
                er = sess.get(f"{job_url}/error", timeout=30)
                err_txt = er.text[:800].replace("\n", " ")
                if _is_permanent_adql_error(err_txt):
                    raise RuntimeError(f"Gaia TAP async job {phase}: {err_txt}")
                last_err = RuntimeError(f"Gaia TAP async job {phase}: {err_txt}")
            else:
                last_err = RuntimeError(f"Gaia TAP async timed out after {max_wait_s}s ({job_url})")
        except requests.RequestException as exc:
            last_err = exc

        if attempt < max_attempts:
            _backoff_sleep(attempt)
    raise RuntimeError(f"Gaia TAP async failed after {max_attempts} attempts: {last_err}")


# ---------------------------------------------------------------------------
# 2. HEASARC Xamin TAP (VOTable)
# ---------------------------------------------------------------------------


def heasarc_tap_query(
    adql: str,
    *,
    timeout: int = 90,
    max_attempts: int = 5,
    min_spacing: float = 0.5,
    use_cache: bool = True,
    force: bool = False,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Execute an ADQL query against HEASARC Xamin TAP (VOTable transport).

    HEASARC rejects ``FORMAT=csv`` with ``Unsupported format: csv``; this client
    requests VOTable and parses the response cleanly into a pandas DataFrame.
    """
    norm_sql = " ".join(adql.strip().split())
    cache_path = _cache_key("heasarc_tap", norm_sql, "csv", cache_dir)
    if use_cache and not force and cache_path.exists():
        if cache_path.stat().st_size == 0:
            return pd.DataFrame()
        return pd.read_csv(cache_path, low_memory=False)

    sess = _make_session()
    payload = {
        "REQUEST": "doQuery",
        "LANG": "ADQL",
        "FORMAT": "votable",
        "QUERY": adql.strip(),
    }
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        _polite_wait("heasarc", min_spacing)
        try:
            resp = sess.post(HEASARC_TAP_SYNC, data=payload, timeout=timeout)
            if resp.status_code == 200:
                text_head = resp.text[:3000]
                if 'value="ERROR"' in text_head or "value='ERROR'" in text_head:
                    if _is_permanent_adql_error(text_head):
                        raise RuntimeError(f"HEASARC ADQL error: {text_head[:1000]}")
                    last_err = RuntimeError(f"HEASARC transient error: {text_head[:600]}")
                else:
                    df = _decode_votable_to_dataframe(resp.content)
                    if use_cache:
                        tmp = cache_path.with_suffix(".tmp")
                        df.to_csv(tmp, index=False)
                        tmp.replace(cache_path)
                    return df
            elif resp.status_code == 400:
                raise RuntimeError(f"HEASARC HTTP 400: {resp.text[:800]}")
            else:
                last_err = RuntimeError(f"HEASARC HTTP {resp.status_code}: {resp.text[:400]}")
        except requests.RequestException as exc:
            last_err = exc
        if attempt < max_attempts:
            _backoff_sleep(attempt)
    raise RuntimeError(f"HEASARC TAP query failed after {max_attempts} attempts: {last_err}")


# ---------------------------------------------------------------------------
# 3. SNAD ZTF v3, IRSA NEOWISE, and IRSA AllWISE
# ---------------------------------------------------------------------------


def fetch_snad_ztf(
    ra: float,
    dec: float,
    radius_arcsec: float = 2.5,
    *,
    catflags_zero_only: bool = True,
    timeout: int = 25,
    max_attempts: int = 4,
    use_cache: bool = True,
    force: bool = False,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Fetch ZTF light-curve detections from the SNAD ZTF v3 API.

    Filters ``catflags == 0`` by default and returns a tidy DataFrame with
    columns ``oid, filter, mjd, mag, magerr, catflags, ra, dec``.
    """
    key_str = f"{ra:.6f}:{dec:.6f}:{radius_arcsec:.2f}"
    cache_path = _cache_key("snad_ztf", key_str, "json", cache_dir)
    raw: dict[str, Any] | None = None
    if use_cache and not force and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))

    if raw is None:
        sess = _make_session()
        params = {
            "ra": f"{ra:.6f}",
            "dec": f"{dec:.6f}",
            "radius_arcsec": f"{radius_arcsec:.2f}",
        }
        last_err: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                resp = sess.get(SNAD_ZTF_V3_CIRCLE, params=params, timeout=timeout)
                if resp.status_code == 200:
                    raw = resp.json()
                    if not isinstance(raw, dict):
                        raw = {}
                    if use_cache:
                        tmp = cache_path.with_suffix(".tmp")
                        tmp.write_text(json.dumps(raw), encoding="utf-8")
                        tmp.replace(cache_path)
                    break
                last_err = RuntimeError(f"SNAD ZTF HTTP {resp.status_code}: {resp.text[:300]}")
            except requests.RequestException as exc:
                last_err = exc
            if attempt < max_attempts:
                _backoff_sleep(attempt, base=1.0)
        if raw is None:
            raise RuntimeError(f"SNAD ZTF v3 request failed: {last_err}")

    rows: list[dict[str, Any]] = []
    for oid, rec in raw.items():
        if not isinstance(rec, dict):
            continue
        meta = rec.get("meta") or {}
        coord = meta.get("coord") or {}
        filt = str(meta.get("filter") or "?")
        o_ra = coord.get("ra", np.nan)
        o_dec = coord.get("dec", np.nan)
        for pt in rec.get("lc") or []:
            cf = int(pt.get("catflags", 0) or 0)
            if catflags_zero_only and cf != 0:
                continue
            if pt.get("mjd") is None or pt.get("mag") is None:
                continue
            rows.append(
                {
                    "oid": str(oid),
                    "filter": filt,
                    "mjd": float(pt["mjd"]),
                    "mag": float(pt["mag"]),
                    "magerr": float(pt.get("magerr", np.nan)),
                    "catflags": cf,
                    "ra": float(o_ra) if o_ra is not None else np.nan,
                    "dec": float(o_dec) if o_dec is not None else np.nan,
                }
            )
    cols = ["oid", "filter", "mjd", "mag", "magerr", "catflags", "ra", "dec"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows, columns=cols).sort_values("mjd").reset_index(drop=True)


def _irsa_tap_csv(
    adql: str,
    *,
    namespace: str,
    timeout: int,
    max_attempts: int,
    use_cache: bool,
    force: bool,
    cache_dir: str | Path | None,
) -> pd.DataFrame:
    norm_sql = " ".join(adql.strip().split())
    cache_path = _cache_key(namespace, norm_sql, "csv", cache_dir)
    if use_cache and not force and cache_path.exists():
        if cache_path.stat().st_size == 0:
            return pd.DataFrame()
        return pd.read_csv(cache_path, low_memory=False)

    sess = _make_session()
    payload = {
        "REQUEST": "doQuery",
        "LANG": "ADQL",
        "FORMAT": "CSV",
        "QUERY": adql.strip(),
    }
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = sess.post(IRSA_TAP_SYNC, data=payload, timeout=timeout)
            if resp.status_code == 200 and not _is_xml_error_payload(resp.text):
                stripped = resp.text.strip()
                df = pd.read_csv(io.StringIO(stripped), low_memory=False) if stripped else pd.DataFrame()
                if use_cache:
                    tmp = cache_path.with_suffix(".tmp")
                    df.to_csv(tmp, index=False)
                    tmp.replace(cache_path)
                return df
            snippet = resp.text[:600].replace("\n", " ")
            if resp.status_code == 400 or _is_permanent_adql_error(snippet):
                raise RuntimeError(f"IRSA TAP ADQL error: {snippet}")
            last_err = RuntimeError(f"IRSA TAP HTTP {resp.status_code}: {snippet}")
        except requests.RequestException as exc:
            last_err = exc
        if attempt < max_attempts:
            _backoff_sleep(attempt)
    raise RuntimeError(f"IRSA TAP query failed after {max_attempts} attempts: {last_err}")


def fetch_neowise(
    ra: float,
    dec: float,
    radius_arcsec: float = 3.5,
    *,
    quality_filter: bool = True,
    columns: Sequence[str] | None = None,
    timeout: int = 90,
    max_attempts: int = 4,
    use_cache: bool = True,
    force: bool = False,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Fetch single-exposure NEOWISE-R photometry from IRSA TAP.

    Enforces ``qual_frame > 0 AND qi_fact > 0 AND saa_sep > 0`` by default.
    """
    cols = list(columns) if columns is not None else [
        "mjd", "ra", "dec", "w1mpro", "w1sigmpro", "w2mpro", "w2sigmpro",
        "qual_frame", "qi_fact", "saa_sep", "moon_masked",
    ]
    rad_deg = radius_arcsec / 3600.0
    adql = (
        f"SELECT {', '.join(cols)} FROM neowiser_p1bs_psd "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {rad_deg:.6f})) = 1"
    )
    if quality_filter:
        adql += " AND qual_frame > 0 AND qi_fact > 0 AND saa_sep > 0"
    df = _irsa_tap_csv(
        adql,
        namespace="irsa_neowise",
        timeout=timeout,
        max_attempts=max_attempts,
        use_cache=use_cache,
        force=force,
        cache_dir=cache_dir,
    )
    if "mjd" in df.columns and len(df) > 0:
        df = df.sort_values("mjd").reset_index(drop=True)
    return df


def fetch_allwise(
    ra: float,
    dec: float,
    radius_arcsec: float = 5.0,
    *,
    top: int = 20,
    columns: Sequence[str] | None = None,
    timeout: int = 45,
    max_attempts: int = 4,
    use_cache: bool = True,
    force: bool = False,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Fetch AllWISE catalog photometry from IRSA TAP."""
    cols = list(columns) if columns is not None else [
        "designation", "ra", "dec", "w1mpro", "w1sigmpro",
        "w2mpro", "w2sigmpro", "w3mpro", "w3sigmpro", "w4mpro", "w4sigmpro",
        "cc_flags", "ext_flg", "ph_qual",
    ]
    rad_deg = radius_arcsec / 3600.0
    adql = (
        f"SELECT TOP {int(top)} {', '.join(cols)} FROM allwise_p3as_psd "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {rad_deg:.6f})) = 1"
    )
    return _irsa_tap_csv(
        adql,
        namespace="irsa_allwise",
        timeout=timeout,
        max_attempts=max_attempts,
        use_cache=use_cache,
        force=force,
        cache_dir=cache_dir,
    )


# ---------------------------------------------------------------------------
# 4. DESI DR1 (iron) HTTP-Range Coadd & Individual-Exposure cframe Client
# ---------------------------------------------------------------------------

_FITS_BINTABLE_SIZES = {"A": 1, "L": 1, "B": 1, "I": 2, "J": 4, "K": 8, "E": 4, "D": 8}
_FITS_BINTABLE_DTYPES = {"A": "S", "L": "?", "B": "u1", "I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4", "D": ">f8"}
_FITS_IMAGE_DTYPES = {8: "u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}


def _range_get(
    sess: requests.Session,
    url: str,
    b0: int,
    b1: int,
    *,
    timeout: int = 30,
    max_attempts: int = 5,
) -> bytes | None:
    for attempt in range(1, max_attempts + 1):
        try:
            resp = sess.get(url, headers={"Range": f"bytes={b0}-{b1}"}, timeout=timeout)
            if resp.status_code in (200, 206) and resp.content:
                return resp.content
            if resp.status_code == 404:
                return None
        except requests.RequestException:
            pass
        if attempt < max_attempts:
            time.sleep(0.7 * attempt)
    raise RuntimeError(f"HTTP Range GET failed for {url} bytes={b0}-{b1}")


def _parse_bintable_cols(
    header: fits.Header,
    wanted: set[str],
) -> tuple[int, int, dict[str, tuple[int, str, int]]]:
    naxis1 = int(header["NAXIS1"])
    naxis2 = int(header["NAXIS2"])
    tfields = int(header["TFIELDS"])
    off = 0
    cols: dict[str, tuple[int, str, int]] = {}
    for i in range(1, tfields + 1):
        name = header[f"TTYPE{i}"].strip()
        fmt = header[f"TFORM{i}"].strip()
        m = re.match(r"^(\d*)([A-Z])$", fmt)
        if not m:
            raise RuntimeError(f"Unsupported FITS TFORM '{fmt}' on column '{name}'")
        cnt = int(m.group(1)) if m.group(1) else 1
        code = m.group(2)
        bsize = _FITS_BINTABLE_SIZES[code] * cnt
        if name in wanted:
            dtype = f"S{cnt}" if code == "A" else _FITS_BINTABLE_DTYPES[code]
            cols[name] = (off, dtype, bsize)
        off += bsize
    return naxis1, naxis2, cols


def _map_desi_coadd_hdus(
    sess: requests.Session,
    url: str,
    *,
    timeout: int = 30,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Scan FITS HDU headers via minimal HTTP Range chunks."""
    if url in _DESI_HDU_CACHE:
        return _DESI_HDU_CACHE[url], 0

    pos = 0
    hmap: dict[str, dict[str, Any]] = {}
    transferred = 0
    for _ in range(30):
        buf = _range_get(sess, url, pos, pos + 28799, timeout=timeout)
        if buf is None or len(buf) < 80:
            break
        transferred += len(buf)
        hdr_end: int | None = None
        for p in range(0, len(buf), 80):
            if buf[p : p + 8] == b"END     ":
                hdr_end = ((p + 80 + 2879) // 2880) * 2880
                break
        if hdr_end is None:
            buf = _range_get(sess, url, pos, pos + 131071, timeout=timeout)
            if buf is None:
                break
            transferred += len(buf)
            for p in range(0, len(buf), 80):
                if buf[p : p + 8] == b"END     ":
                    hdr_end = ((p + 80 + 2879) // 2880) * 2880
                    break
        if hdr_end is None:
            raise RuntimeError(f"Could not locate FITS END card at byte offset {pos} in {url}")

        header = fits.Header.fromstring(buf[:hdr_end].decode("ascii", "ignore"))
        name = str(header.get("EXTNAME", "PRIMARY")).strip()
        naxis = int(header.get("NAXIS", 0))
        bitpix = int(header.get("BITPIX", 8))
        dims = [int(header[f"NAXIS{k}"]) for k in range(1, naxis + 1)] if naxis > 0 else []
        dsize = (abs(bitpix) // 8) * int(np.prod(dims)) + int(header.get("PCOUNT", 0)) if naxis > 0 else 0
        data_off = pos + hdr_end
        hmap[name] = {
            "off": data_off,
            "size": dsize,
            "bitpix": bitpix,
            "dims": dims,
            "header": header,
        }
        pos = data_off + ((dsize + 2879) // 2880) * 2880
        if "FIBERMAP" in hmap and "EXP_FIBERMAP" in hmap and "Z_MASK" in hmap:
            break

    if "FIBERMAP" not in hmap or "Z_MASK" not in hmap:
        raise RuntimeError(f"Incomplete DESI coadd HDU layout for {url}: {sorted(hmap)}")
    _DESI_HDU_CACHE[url] = hmap
    return hmap, transferred


def fetch_desi_coadd(
    targetid: int,
    survey: str,
    program: str,
    healpix: int,
    *,
    timeout: int = 35,
    use_cache: bool = True,
    force: bool = False,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Stream a single DESI DR1 (iron) B/R/Z coadd spectrum via HTTP Range.

    Reads ~0.5-1.5 MB of byte ranges from the ~750 MB healpix coadd file,
    extracting per-arm spectra, an inverse-variance-weighted combined 0.8 A
    spectrum (3600-9824 A), and the target's individual exposure metadata from
    ``EXP_FIBERMAP``.
    """
    tid = int(targetid)
    hp = int(healpix)
    sv = survey.strip()
    pr = program.strip()
    cache_npz = _cache_key("desi_coadd", f"{sv}:{pr}:{hp}:{tid}", "npz", cache_dir)
    cache_meta = cache_npz.with_suffix(".json")

    if use_cache and not force and cache_npz.exists() and cache_meta.exists():
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        with np.load(cache_npz) as arrs:
            out: dict[str, Any] = {k: arrs[k] for k in arrs.files}
        out.update(meta)
        return out

    url = desi_coadd_url(sv, pr, hp)
    sess = _make_session()
    hmap, transferred = _map_desi_coadd_hdus(sess, url, timeout=timeout)

    fm = hmap["FIBERMAP"]
    n1, n2, fcols = _parse_bintable_cols(fm["header"], {"TARGETID"})
    fbuf = _range_get(sess, url, fm["off"], fm["off"] + fm["size"] - 1, timeout=timeout)
    if fbuf is None or len(fbuf) != fm["size"]:
        raise RuntimeError(f"Incomplete FIBERMAP read for {url}")
    transferred += len(fbuf)

    fmat = np.frombuffer(fbuf, dtype=np.uint8).reshape(n2, n1)
    off_t, dt_t, sz_t = fcols["TARGETID"]
    tids = np.frombuffer(fmat[:, off_t : off_t + sz_t].tobytes(), dtype=dt_t)
    matches = np.where(tids == tid)[0]
    if len(matches) == 0:
        raise KeyError(f"TARGETID {tid} not found in {url}")
    row_idx = int(matches[0])

    exposures: list[dict[str, int]] = []
    if "EXP_FIBERMAP" in hmap:
        efm = hmap["EXP_FIBERMAP"]
        en1, en2, ecols = _parse_bintable_cols(efm["header"], {"TARGETID", "NIGHT", "EXPID", "FIBER"})
        ebuf = _range_get(sess, url, efm["off"], efm["off"] + efm["size"] - 1, timeout=timeout)
        if ebuf is not None and len(ebuf) == efm["size"]:
            transferred += len(ebuf)
            emat = np.frombuffer(ebuf, dtype=np.uint8).reshape(en2, en1)
            ot, dt, st = ecols["TARGETID"]
            etids = np.frombuffer(emat[:, ot : ot + st].tobytes(), dtype=dt)
            em = np.where(etids == tid)[0]
            if len(em) > 0:
                on, dn, sn = ecols["NIGHT"]
                oe, de, se = ecols["EXPID"]
                of, df, sf = ecols["FIBER"]
                nights = np.frombuffer(emat[em, on : on + sn].tobytes(), dtype=dn)
                expids = np.frombuffer(emat[em, oe : oe + se].tobytes(), dtype=de)
                fibers = np.frombuffer(emat[em, of : of + sf].tobytes(), dtype=df)
                for ni, ei, fi in zip(nights, expids, fibers):
                    fib_i = int(fi)
                    exposures.append(
                        {
                            "night": int(ni),
                            "expid": int(ei),
                            "fiber": fib_i,
                            "petal": fib_i // 500,
                            "fib_in_petal": fib_i % 500,
                        }
                    )

    arrays: dict[str, np.ndarray] = {}
    w_grid = np.arange(3600.0, 9824.1, 0.8)
    f_num = np.zeros_like(w_grid)
    iv_den = np.zeros_like(w_grid)

    for arm in ("B", "R", "Z"):
        hw = hmap[f"{arm}_WAVELENGTH"]
        nw = hw["dims"][0]
        bw = abs(hw["bitpix"]) // 8
        wbuf = _range_get(sess, url, hw["off"], hw["off"] + nw * bw - 1, timeout=timeout)
        if wbuf is None:
            raise RuntimeError(f"Missing {arm}_WAVELENGTH range in {url}")
        transferred += len(wbuf)
        wave = np.frombuffer(wbuf, dtype=_FITS_IMAGE_DTYPES[hw["bitpix"]]).astype(np.float64)
        arrays[f"{arm}_wave"] = wave

        arm_data: dict[str, np.ndarray] = {}
        for arr_name in ("FLUX", "IVAR", "MASK"):
            ha = hmap[f"{arm}_{arr_name}"]
            ba = abs(ha["bitpix"]) // 8
            b0 = ha["off"] + row_idx * nw * ba
            abuf = _range_get(sess, url, b0, b0 + nw * ba - 1, timeout=timeout)
            if abuf is None:
                raise RuntimeError(f"Missing {arm}_{arr_name} range in {url}")
            transferred += len(abuf)
            arr = np.frombuffer(abuf, dtype=_FITS_IMAGE_DTYPES[ha["bitpix"]])
            typed = arr.astype(np.int32 if arr_name == "MASK" else np.float64)
            arrays[f"{arm}_{arr_name.lower()}"] = typed
            arm_data[arr_name] = typed

        idx = np.round((wave - 3600.0) / 0.8).astype(int)
        valid = (
            (idx >= 0)
            & (idx < len(w_grid))
            & (arm_data["IVAR"] > 0)
            & (arm_data["MASK"] == 0)
            & np.isfinite(arm_data["FLUX"])
        )
        np.add.at(f_num, idx[valid], arm_data["FLUX"][valid] * arm_data["IVAR"][valid])
        np.add.at(iv_den, idx[valid], arm_data["IVAR"][valid])

    arrays["wavelength"] = w_grid
    arrays["flux"] = np.where(iv_den > 0, f_num / np.maximum(iv_den, 1e-30), 0.0)
    arrays["ivar"] = iv_den
    arrays["mask"] = np.where(iv_den > 0, 0, 1).astype(np.int32)

    meta = {
        "targetid": tid,
        "survey": sv,
        "program": pr,
        "healpix": hp,
        "row_idx": row_idx,
        "url": url,
        "exposures": exposures,
        "bytes_transferred": transferred,
    }
    if use_cache:
        np.savez_compressed(cache_npz, **arrays)
        cache_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    result: dict[str, Any] = dict(arrays)
    result.update(meta)
    return result


def fetch_desi_cframe_exposures(
    targetid: int,
    survey: str,
    program: str,
    healpix: int,
    *,
    arms: Sequence[str] | None = None,
    obs_waves: Sequence[float] | None = None,
    exposures: Sequence[dict[str, int]] | None = None,
    timeout: int = 45,
    use_cache: bool = True,
    force: bool = False,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch individual DESI DR1 ``cframe`` spectra for every exposure of a target.

    If ``obs_waves`` is provided and ``arms`` is omitted, only the spectrograph
    arms covering those wavelengths are downloaded.
    """
    if exposures is None:
        coadd = fetch_desi_coadd(
            targetid, survey, program, healpix,
            timeout=timeout, use_cache=use_cache, force=force, cache_dir=cache_dir,
        )
        exp_list = list(coadd["exposures"])
    else:
        exp_list = list(exposures)

    if arms is not None:
        arm_list = sorted({a.strip().lower() for a in arms})
    elif obs_waves is not None:
        arm_list = sorted({desi_arm_for_wavelength(float(w)) for w in obs_waves})
    else:
        arm_list = ["b", "r", "z"]

    sess = _make_session()
    results: list[dict[str, Any]] = []
    for exp in exp_list:
        night = int(exp["night"])
        expid = int(exp["expid"])
        petal = int(exp["petal"])
        fib_in_petal = int(exp["fib_in_petal"])
        for arm in arm_list:
            url = desi_cframe_url(night, expid, arm, petal)
            cache_npz = _cache_key(
                "desi_cframe",
                f"{night}:{expid}:{arm}:{petal}:{fib_in_petal}",
                "npz",
                cache_dir,
            )
            if use_cache and not force and cache_npz.exists():
                with np.load(cache_npz) as arrs:
                    w = arrs["wavelength"]
                    f = arrs["flux"]
                    iv = arrs["ivar"]
                    mk = arrs["mask"]
            else:
                raw_fits: bytes | None = None
                last_err: Exception | None = None
                for attempt in range(1, 4):
                    try:
                        resp = sess.get(url, timeout=timeout)
                        if resp.status_code == 200 and resp.content:
                            raw_fits = gzip.decompress(resp.content)
                            break
                        last_err = RuntimeError(f"cframe HTTP {resp.status_code} for {url}")
                    except Exception as exc:
                        last_err = exc
                    if attempt < 3:
                        time.sleep(1.0 * attempt)
                if raw_fits is None:
                    raise RuntimeError(f"Failed downloading DESI cframe {url}: {last_err}")

                with fits.open(io.BytesIO(raw_fits), memmap=False) as hdul:
                    w = np.asarray(hdul["WAVELENGTH"].data, dtype=np.float64)
                    f = np.asarray(hdul["FLUX"].data[fib_in_petal], dtype=np.float64)
                    iv = np.asarray(hdul["IVAR"].data[fib_in_petal], dtype=np.float64)
                    mk = np.asarray(hdul["MASK"].data[fib_in_petal], dtype=np.int32)
                if use_cache:
                    np.savez_compressed(cache_npz, wavelength=w, flux=f, ivar=iv, mask=mk)

            results.append(
                {
                    "targetid": int(targetid),
                    "night": night,
                    "expid": expid,
                    "fiber": int(exp["fiber"]),
                    "petal": petal,
                    "fib_in_petal": fib_in_petal,
                    "arm": arm,
                    "url": url,
                    "wavelength": w,
                    "flux": f,
                    "ivar": iv,
                    "mask": mk,
                }
            )
    return results


# ---------------------------------------------------------------------------
# 5. STScI Unsigned AWS S3 (s3://stpubdata) TESS & Kepler Fetchers
# ---------------------------------------------------------------------------


def _s3_list_unsigned(prefix: str, timeout: int = 20) -> list[str]:
    """List keys under ``s3://stpubdata/<prefix>`` without AWS credentials."""
    try:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config

        s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
        resp = s3.list_objects_v2(Bucket=STSCI_S3_BUCKET, Prefix=prefix, MaxKeys=100)
        return [obj["Key"] for obj in resp.get("Contents", [])]
    except ImportError:
        pass

    # Pure-HTTPS unsigned S3 REST XML fallback
    url = f"{STSCI_S3_HTTP_BASE}/?list-type=2&prefix={urllib.parse.quote(prefix)}&max-keys=100"
    resp = _make_session().get(url, timeout=timeout)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    keys: list[str] = []
    for elem in root.iter():
        if elem.tag.endswith("Key") and elem.text:
            keys.append(elem.text)
    return keys


def _s3_download_unsigned(key: str, dest: Path, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{STSCI_S3_HTTP_BASE}/{key.lstrip('/')}"
    sess = _make_session()
    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            with sess.get(url, stream=True, timeout=timeout) as resp:
                if resp.status_code == 200:
                    tmp = dest.with_suffix(".tmp")
                    with tmp.open("wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1 << 16):
                            if chunk:
                                fh.write(chunk)
                    tmp.replace(dest)
                    return dest
                last_err = RuntimeError(f"S3 HTTP {resp.status_code} for {url}")
        except requests.RequestException as exc:
            last_err = exc
        if attempt < 3:
            _backoff_sleep(attempt, base=1.0)
    raise RuntimeError(f"Failed downloading s3://{STSCI_S3_BUCKET}/{key}: {last_err}")


def fetch_tess_s3(
    tic_id: int,
    sector: int,
    *,
    product: str = "lc",
    pipeline: str = "spoc",
    timeout: int = 60,
    use_cache: bool = True,
    force: bool = False,
    cache_dir: str | Path | None = None,
) -> Path:
    """Download a TESS FITS product directly from unsigned ``s3://stpubdata``.

    Parameters
    ----------
    tic_id : int
        TESS Input Catalog identifier.
    sector : int
        TESS observing sector number.
    product : {"lc", "tp", "llc"}
        ``"lc"`` for SPOC ``_lc.fits`` (or QLP ``_llc.fits``), ``"tp"`` for SPOC
        Target Pixel File ``_tp.fits``.
    pipeline : {"spoc", "qlp"}
        Data product pipeline.
    """
    prefix = stpubdata_tess_prefix(tic_id, sector, pipeline=pipeline)
    keys = _s3_list_unsigned(prefix, timeout=min(timeout, 25))
    prod = product.strip().lower()
    if pipeline.strip().lower() == "qlp":
        suffix = "_llc.fits"
    elif prod in {"tp", "tpf"}:
        suffix = "_tp.fits"
    elif prod in {"lc", "lightcurve"}:
        suffix = "_lc.fits"
    else:
        raise ValueError(f"Unsupported TESS product '{product}'; expected 'lc' or 'tp'.")

    matches = [k for k in keys if k.endswith(suffix)]
    if not matches:
        raise FileNotFoundError(
            f"No TESS {pipeline.upper()} '{suffix}' file found at s3://{STSCI_S3_BUCKET}/{prefix}"
        )
    key = matches[0]
    fname = Path(key).name
    dest = get_cache_dir(cache_dir) / "tess_s3" / fname
    if use_cache and not force and dest.exists() and dest.stat().st_size > 2880:
        return dest
    return _s3_download_unsigned(key, dest, timeout=timeout)


def fetch_kepler_s3(
    kic_id: int,
    *,
    product: str = "lightcurves",
    quarter_index: int = 0,
    timeout: int = 60,
    use_cache: bool = True,
    force: bool = False,
    cache_dir: str | Path | None = None,
) -> Path:
    """Download a Kepler FITS light curve or TPF directly from unsigned ``s3://stpubdata``."""
    prefix = stpubdata_kepler_prefix(kic_id, product=product)
    keys = sorted(k for k in _s3_list_unsigned(prefix, timeout=min(timeout, 25)) if k.endswith(".fits"))
    if not keys:
        raise FileNotFoundError(f"No Kepler FITS files found at s3://{STSCI_S3_BUCKET}/{prefix}")
    key = keys[min(max(0, int(quarter_index)), len(keys) - 1)]
    dest = get_cache_dir(cache_dir) / "kepler_s3" / Path(key).name
    if use_cache and not force and dest.exists() and dest.stat().st_size > 2880:
        return dest
    return _s3_download_unsigned(key, dest, timeout=timeout)


# ---------------------------------------------------------------------------
# 6. Multi-Survey Optical Cutouts (Legacy DR10, Subaru HSC DR3, DSS2)
# ---------------------------------------------------------------------------


def fetch_cutout(
    ra: float,
    dec: float,
    *,
    survey: str = "ls-dr10",
    size_px: int = 128,
    pixscale_arcsec: float = 0.15,
    timeout: int = 30,
    use_cache: bool = True,
    force: bool = False,
    cache_dir: str | Path | None = None,
) -> bytes:
    """Fetch a JPEG sky cutout from Legacy Survey DR10, Subaru HSC DR3, or DSS2."""
    sv = survey.strip().lower()
    alias_map = {
        "legacy": "ls-dr10",
        "ls-dr10": "ls-dr10",
        "dr10": "ls-dr10",
        "hsc": "hsc-dr3",
        "hsc-dr3": "hsc-dr3",
        "unwise": "unwise-neo7",
        "dss2": "dss2",
    }
    if sv not in alias_map:
        raise ValueError(
            f"Unsupported cutout survey '{survey}'. Supported: ls-dr10, hsc-dr3, dss2, unwise."
        )
    layer = alias_map[sv]
    key_str = f"{layer}:{ra:.6f}:{dec:.6f}:{int(size_px)}:{pixscale_arcsec:.4f}"
    cache_path = _cache_key("cutouts", key_str, "jpg", cache_dir)
    if use_cache and not force and cache_path.exists() and cache_path.stat().st_size > 500:
        return cache_path.read_bytes()

    if layer == "dss2":
        fov_deg = (int(size_px) * float(pixscale_arcsec)) / 3600.0
        fov_deg = max(fov_deg, 0.015)  # DSS2 pixels are ~1"/px
        params = {
            "hips": "CDS/P/DSS2/color",
            "width": str(int(size_px)),
            "height": str(int(size_px)),
            "fov": f"{fov_deg:.6f}",
            "projection": "TAN",
            "coordsys": "icrs",
            "ra": f"{ra:.6f}",
            "dec": f"{dec:.6f}",
            "format": "jpg",
        }
        url = f"{CDS_HIPS2FITS_URL}?{urllib.parse.urlencode(params)}"
    else:
        params = {
            "ra": f"{ra:.6f}",
            "dec": f"{dec:.6f}",
            "layer": layer,
            "pixscale": f"{pixscale_arcsec:.4f}",
            "size": str(int(size_px)),
        }
        url = f"{LEGACY_CUTOUT_URL}?{urllib.parse.urlencode(params)}"

    sess = _make_session()
    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            resp = sess.get(url, timeout=timeout)
            if resp.status_code == 200 and len(resp.content) > 500:
                if use_cache:
                    tmp = cache_path.with_suffix(".tmp")
                    tmp.write_bytes(resp.content)
                    tmp.replace(cache_path)
                return resp.content
            last_err = RuntimeError(f"Cutout HTTP {resp.status_code} ({len(resp.content)} bytes)")
        except requests.RequestException as exc:
            last_err = exc
        if attempt < 3:
            _backoff_sleep(attempt, base=1.0)
    raise RuntimeError(f"Failed fetching {layer} cutout at ({ra:.5f}, {dec:.5f}): {last_err}")
