"""Resilient, disk-cached public astronomical archive clients.

All network fetchers cache responses under ``SKYVET_CACHE_DIR`` (default
``~/.cache/skyvet``) using deterministic content keys, enforce exponential
backoff on transient HTTP/XML errors, and avoid downloading monolithic files
when HTTP Range or unsigned S3 prefix access is available.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import threading
import time
from typing import Any, Sequence
import urllib.parse
import warnings
import xml.etree.ElementTree as ET
import zipfile

from astropy.io import ascii as astropy_ascii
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
    parse_tic_id,
    stpubdata_kepler_prefix,
    stpubdata_tess_prefix,
    validate_columns,
    validate_coordinates,
)

USER_AGENT = "skyvet/0.2.1 (https://github.com/jwestrob/skyvet; scientific research)"
MAST_INVOKE_URL = "https://mast.stsci.edu/api/v0/invoke"
MAST_CAOM_TAP_SYNC = "https://mast.stsci.edu/vo-tap/api/v0.1/caom/sync"
IRSA_GATOR_URL = "https://irsa.ipac.caltech.edu/cgi-bin/Gator/nph-query"
SKYVIEW_CUTOUT_URL = "https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl"
_EMPTY_CSV_SENTINEL = "# skyvet-empty-table\n"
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


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes to ``path`` via unique temp file and rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    if len(df.columns) == 0:
        _atomic_write_text(path, _EMPTY_CSV_SENTINEL)
    else:
        _atomic_write_text(path, df.to_csv(index=False))


def _atomic_write_npz(path: Path, **arrays: np.ndarray) -> None:
    """Atomically write a compressed NumPy archive to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(tmp_path, **arrays)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _read_cached_csv(cache_path: Path) -> pd.DataFrame | None:
    """Read and validate a cached CSV file; unlink and return ``None`` if corrupt."""
    if not cache_path.exists():
        return None
    try:
        raw = cache_path.read_bytes()
        if not raw:
            cache_path.unlink(missing_ok=True)
            return None
        text = raw.decode("utf-8")
        if text == _EMPTY_CSV_SENTINEL or text.strip() == _EMPTY_CSV_SENTINEL.strip():
            return pd.DataFrame()
        if not text.strip():
            cache_path.unlink(missing_ok=True)
            return None
        # Reject truncated quoted strings before pandas silently recovers or errors
        if text.count('"') % 2 != 0:
            cache_path.unlink(missing_ok=True)
            return None
        # Validate balanced CSV structure and parse cleanly
        rows_iter = csv.reader(io.StringIO(text))
        header = next(rows_iter, None)
        if not header or all(not h.strip() for h in header):
            cache_path.unlink(missing_ok=True)
            return None
        return pd.read_csv(io.StringIO(text), low_memory=False)
    except Exception:
        cache_path.unlink(missing_ok=True)
        return None


def _read_cached_json(cache_path: Path) -> Any | None:
    """Read and validate a cached JSON file; unlink and return ``None`` if corrupt."""
    if not cache_path.exists():
        return None
    try:
        raw = cache_path.read_bytes()
        if not raw:
            cache_path.unlink(missing_ok=True)
            return None
        return json.loads(raw.decode("utf-8"))
    except Exception:
        cache_path.unlink(missing_ok=True)
        return None


def _read_cached_npz(
    cache_path: Path,
    required_keys: Sequence[str] | None = None,
) -> dict[str, np.ndarray] | None:
    """Read and validate a cached NPZ archive; unlink and return ``None`` if corrupt."""
    if not cache_path.exists():
        return None
    try:
        if cache_path.stat().st_size == 0:
            cache_path.unlink(missing_ok=True)
            return None
        with np.load(cache_path, allow_pickle=False) as arrs:
            files = list(arrs.files)
            if not files:
                cache_path.unlink(missing_ok=True)
                return None
            if required_keys and not set(required_keys).issubset(set(files)):
                cache_path.unlink(missing_ok=True)
                return None
            return {k: np.array(arrs[k]) for k in files}
    except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
        cache_path.unlink(missing_ok=True)
        return None


def _validate_fits_file(path: Path) -> bool:
    """Verify FITS magic header and structural integrity."""
    try:
        if not path.exists() or path.stat().st_size < 2880:
            return False
        with path.open("rb") as fh:
            head = fh.read(9)
        if head != b"SIMPLE  =":
            return False
        with fits.open(path, memmap=False) as hdul:
            hdul.verify("exception")
            if len(hdul) < 1:
                return False
            _ = hdul[-1].header
        return True
    except Exception:
        return False


def _validate_jpeg_bytes(data: bytes) -> bool:
    return len(data) > 500 and data[:2] == b"\xff\xd8"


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
    if use_cache and not force:
        cached = _read_cached_csv(cache_path)
        if cached is not None:
            return cached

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
        _atomic_write_csv(cache_path, df)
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
    if use_cache and not force:
        cached = _read_cached_csv(cache_path)
        if cached is not None:
            return cached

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
                        _atomic_write_csv(cache_path, df)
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

    SNAD ZTF v3 pre-filters ``catflags == 0`` server-side and may omit the
    ``catflags`` key from individual JSON records. When omitted by SNAD, the
    ``catflags`` column contains ``<NA>`` (nullable ``Int64``) rather than a
    fabricated zero, and ``df.attrs["snad_catflags_server_filtered"]`` is set
    to ``True``. Group returned rows by ``oid`` / ``filter`` for per-band
    light curves.
    """
    ra_f, dec_f = validate_coordinates(ra, dec, radius_arcsec)
    rad_f = float(radius_arcsec)
    if not catflags_zero_only:
        warnings.warn(
            "SNAD ZTF v3 pre-filters catflags == 0 server-side; detections with "
            "non-zero catflags are not returned by this API.",
            UserWarning,
            stacklevel=2,
        )

    key_str = f"{ra_f:.6f}:{dec_f:.6f}:{rad_f:.2f}"
    cache_path = _cache_key("snad_ztf", key_str, "json", cache_dir)
    raw: dict[str, Any] | None = None
    if use_cache and not force:
        loaded = _read_cached_json(cache_path)
        if isinstance(loaded, dict):
            raw = loaded
        elif loaded is not None:
            cache_path.unlink(missing_ok=True)

    if raw is None:
        sess = _make_session()
        params = {
            "ra": f"{ra_f:.6f}",
            "dec": f"{dec_f:.6f}",
            "radius_arcsec": f"{rad_f:.2f}",
        }
        last_err: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                resp = sess.get(SNAD_ZTF_V3_CIRCLE, params=params, timeout=timeout)
                if resp.status_code == 200:
                    parsed = resp.json()
                    raw = parsed if isinstance(parsed, dict) else {}
                    if use_cache:
                        _atomic_write_text(cache_path, json.dumps(raw))
                    break
                last_err = RuntimeError(f"SNAD ZTF HTTP {resp.status_code}: {resp.text[:300]}")
            except (requests.RequestException, ValueError) as exc:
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
            cf_raw = pt.get("catflags")
            if cf_raw is not None:
                cf: Any = int(cf_raw)
                if catflags_zero_only and cf != 0:
                    continue
            else:
                cf = pd.NA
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
        df = pd.DataFrame(columns=cols)
        df["catflags"] = pd.Series(dtype="Int64")
    else:
        df = pd.DataFrame(rows, columns=cols).sort_values("mjd").reset_index(drop=True)
        df["catflags"] = pd.array(df["catflags"].tolist(), dtype="Int64")
    df.attrs["snad_catflags_server_filtered"] = True
    return df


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
    if use_cache and not force:
        cached = _read_cached_csv(cache_path)
        if cached is not None:
            return cached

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
                    _atomic_write_csv(cache_path, df)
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


def _parse_ipac_table(text: str, columns: Sequence[str]) -> pd.DataFrame:
    """Parse an IRSA Gator IPAC ASCII table into a pandas DataFrame."""
    if not text.strip():
        return pd.DataFrame(columns=list(columns))
    if "ERROR" in text[:800] and "|" not in text[:2500]:
        raise RuntimeError(f"IRSA Gator error: {text[:600].strip()}")
    if re.search(r"\\RowsRetrieved\s*=\s*0\b", text):
        return pd.DataFrame(columns=list(columns))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tbl = astropy_ascii.read(text, format="ipac")
    df = tbl.to_pandas()
    # Select requested columns (case-insensitive match) preserving requested order
    lower_map = {c.lower(): c for c in df.columns}
    keep: list[str] = []
    rename: dict[str, str] = {}
    for col in columns:
        if col in df.columns:
            keep.append(col)
        elif col.lower() in lower_map:
            src = lower_map[col.lower()]
            keep.append(src)
            rename[src] = col
    if keep:
        df = df[keep].rename(columns=rename)
    return df


def _irsa_gator_cone(
    catalog: str,
    ra: float,
    dec: float,
    radius_arcsec: float,
    columns: Sequence[str],
    *,
    cache_path: Path,
    timeout: int,
    max_attempts: int,
    use_cache: bool,
    force: bool,
) -> pd.DataFrame:
    """Fast IRSA Gator spatial cone query (typically 1-3 s vs 60-90 s on IRSA TAP)."""
    if use_cache and not force:
        cached = _read_cached_csv(cache_path)
        if cached is not None:
            return cached

    sess = _make_session()
    params = {
        "catalog": catalog,
        "spatial": "cone",
        "objstr": f"{ra:.6f} {dec:+.6f}",
        "radius": f"{radius_arcsec:.2f}",
        "radunits": "arcsec",
        "outfmt": "1",
        "selcols": ",".join(columns),
    }
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = sess.get(IRSA_GATOR_URL, params=params, timeout=timeout)
            if resp.status_code == 200 and not resp.text.lstrip().lower().startswith(("<html", "<!doctype")):
                df = _parse_ipac_table(resp.text, columns)
                if use_cache:
                    _atomic_write_csv(cache_path, df)
                return df
            last_err = RuntimeError(f"IRSA Gator HTTP {resp.status_code}: {resp.text[:400]}")
        except Exception as exc:
            last_err = exc
        if attempt < max_attempts:
            _backoff_sleep(attempt, base=1.0)
    raise RuntimeError(f"IRSA Gator query failed after {max_attempts} attempts: {last_err}")


def fetch_neowise(
    ra: float,
    dec: float,
    radius_arcsec: float = 3.5,
    *,
    quality_filter: bool = True,
    exclude_moon_masked: bool = True,
    require_w1_detection: bool = True,
    columns: Sequence[str] | None = None,
    timeout: int = 30,
    max_attempts: int = 3,
    use_cache: bool = True,
    force: bool = False,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Fetch single-exposure NEOWISE-R photometry via fast IRSA Gator cone search.

    Uses IRSA Gator (typically 1.5-3 s vs >60 s on IRSA TAP) with automatic
    IRSA TAP fallback. When ``quality_filter=True`` (default), enforces
    ``qual_frame > 0``, ``qi_fact > 0``, ``saa_sep > 0``, ``moon_masked == '00'``,
    and non-null ``w1sigmpro``.
    """
    ra_f, dec_f = validate_coordinates(ra, dec, radius_arcsec)
    rad_f = float(radius_arcsec)
    cols = list(columns) if columns is not None else [
        "mjd", "ra", "dec", "w1mpro", "w1sigmpro", "w2mpro", "w2sigmpro",
        "qual_frame", "qi_fact", "saa_sep", "moon_masked",
    ]
    validate_columns("neowiser_p1bs_psd", cols)
    rad_deg = rad_f / 3600.0
    adql = (
        f"SELECT {', '.join(cols)} FROM neowiser_p1bs_psd "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_f:.6f}, {dec_f:.6f}, {rad_deg:.6f})) = 1"
    )
    if quality_filter:
        adql += " AND qual_frame > 0 AND qi_fact > 0 AND saa_sep > 0"
    norm_sql = " ".join(adql.strip().split())
    cache_path = _cache_key("irsa_neowise", norm_sql, "csv", cache_dir)

    # Ensure quality-gate columns are requested from Gator when filtering is enabled
    fetch_cols = list(cols)
    if quality_filter:
        for req_col in ("qual_frame", "qi_fact", "saa_sep", "moon_masked", "w1sigmpro"):
            if req_col not in fetch_cols:
                fetch_cols.append(req_col)

    try:
        df = _irsa_gator_cone(
            "neowiser_p1bs_psd",
            ra_f,
            dec_f,
            rad_f,
            fetch_cols,
            cache_path=cache_path,
            timeout=timeout,
            max_attempts=max_attempts,
            use_cache=use_cache,
            force=force,
        )
    except Exception:
        # Fallback to IRSA TAP if Gator is unreachable
        df = _irsa_tap_csv(
            adql,
            namespace="irsa_neowise",
            timeout=timeout,
            max_attempts=max_attempts,
            use_cache=use_cache,
            force=force,
            cache_dir=cache_dir,
        )

    if quality_filter and len(df) > 0:
        if "qual_frame" in df.columns:
            df = df[pd.to_numeric(df["qual_frame"], errors="coerce") > 0]
        if "qi_fact" in df.columns:
            df = df[pd.to_numeric(df["qi_fact"], errors="coerce") > 0]
        if "saa_sep" in df.columns:
            df = df[pd.to_numeric(df["saa_sep"], errors="coerce") > 0]
        if exclude_moon_masked and "moon_masked" in df.columns:
            mm_norm = (
                df["moon_masked"]
                .astype(str)
                .str.strip()
                .str.replace(r"\.0$", "", regex=True)
                .str.zfill(2)
            )
            df = df[mm_norm == "00"]
        if require_w1_detection and "w1sigmpro" in df.columns:
            df = df[pd.to_numeric(df["w1sigmpro"], errors="coerce").notna()]

    # Return only the caller's requested columns
    present = [c for c in cols if c in df.columns]
    if present:
        df = df[present]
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
    timeout: int = 30,
    max_attempts: int = 3,
    use_cache: bool = True,
    force: bool = False,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Fetch AllWISE catalog photometry via fast IRSA Gator cone search (with TAP fallback)."""
    ra_f, dec_f = validate_coordinates(ra, dec, radius_arcsec)
    rad_f = float(radius_arcsec)
    if int(top) < 1:
        raise ValueError(f"top must be >= 1, got {top}")
    cols = list(columns) if columns is not None else [
        "designation", "ra", "dec", "w1mpro", "w1sigmpro",
        "w2mpro", "w2sigmpro", "w3mpro", "w3sigmpro", "w4mpro", "w4sigmpro",
        "cc_flags", "ext_flg", "ph_qual",
    ]
    validate_columns("allwise_p3as_psd", cols)
    rad_deg = rad_f / 3600.0
    adql = (
        f"SELECT TOP {int(top)} {', '.join(cols)} FROM allwise_p3as_psd "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_f:.6f}, {dec_f:.6f}, {rad_deg:.6f})) = 1"
    )
    norm_sql = " ".join(adql.strip().split())
    cache_path = _cache_key("irsa_allwise", norm_sql, "csv", cache_dir)
    try:
        df = _irsa_gator_cone(
            "allwise_p3as_psd",
            ra_f,
            dec_f,
            rad_f,
            cols,
            cache_path=cache_path,
            timeout=timeout,
            max_attempts=max_attempts,
            use_cache=use_cache,
            force=force,
        )
        return df.head(int(top)).reset_index(drop=True)
    except Exception:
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


def desi_healpix_from_radec(ra: float, dec: float, nside: int = 64) -> int:
    """Return the DESI nested HEALPix pixel index (default ``nside=64``) for ``(ra, dec)``."""
    ra_f, dec_f = validate_coordinates(ra, dec, allow_wrap_ra=True)
    ns = int(nside)
    if ns <= 0 or (ns & (ns - 1)) != 0:
        raise ValueError(f"nside must be a positive power of two, got {nside}")

    theta = math.radians(90.0 - dec_f)
    phi = math.radians(ra_f % 360.0)
    z = math.cos(theta)
    za = abs(z)
    tt = (phi % (2.0 * math.pi)) / (0.5 * math.pi)

    if za <= 2.0 / 3.0:
        temp1 = ns * (0.5 + tt)
        temp2 = ns * (z * 0.75)
        jp = int(temp1 - temp2)
        jm = int(temp1 + temp2)
        ifp = jp // ns
        ifm = jm // ns
        if ifp == ifm:
            face_num = ifp | 4
        elif ifp < ifm:
            face_num = ifp
        else:
            face_num = ifm + 8
        ix = jm & (ns - 1)
        iy = ns - (jp & (ns - 1)) - 1
    else:
        ntt = min(3, int(tt))
        tp = tt - ntt
        tmp = ns * math.sqrt(max(0.0, 3.0 * (1.0 - za)))
        jp = min(int(tp * tmp), ns - 1)
        jm = min(int((1.0 - tp) * tmp), ns - 1)
        if z >= 0.0:
            face_num = ntt
            ix = ns - jm - 1
            iy = ns - jp - 1
        else:
            face_num = ntt + 8
            ix = jp
            iy = jm

    ipf = 0
    bit = 0
    while (1 << bit) < ns:
        ipf |= ((ix >> bit) & 1) << (2 * bit)
        ipf |= ((iy >> bit) & 1) << (2 * bit + 1)
        bit += 1
    return (face_num * ns * ns) + ipf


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
    for step in range(30):
        buf = _range_get(sess, url, pos, pos + 28799, timeout=timeout)
        if buf is None:
            if step == 0:
                raise FileNotFoundError(f"DESI coadd FITS not found (HTTP 404): {url}")
            break
        if len(buf) < 80:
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


def resolve_desi_target(
    ra: float,
    dec: float,
    *,
    survey: str = "main",
    program: str = "dark",
    radius_arcsec: float = 5.0,
    timeout: int = 35,
) -> list[dict[str, Any]]:
    """Resolve DESI DR1 ``TARGETID`` entries near ``(ra, dec)`` via HTTP-Range FIBERMAP scan.

    Computes the ``nside=64`` nested HEALPix index automatically and streams
    only the ``FIBERMAP`` binary table from the corresponding DESI coadd file.
    """
    ra_f, dec_f = validate_coordinates(ra, dec, radius_arcsec)
    hp = desi_healpix_from_radec(ra_f, dec_f, nside=64)
    sv = survey.strip()
    pr = program.strip()
    url = desi_coadd_url(sv, pr, hp)
    sess = _make_session()
    hmap, _ = _map_desi_coadd_hdus(sess, url, timeout=timeout)

    fm = hmap["FIBERMAP"]
    n1, n2, fcols = _parse_bintable_cols(fm["header"], {"TARGETID", "TARGET_RA", "TARGET_DEC"})
    fbuf = _range_get(sess, url, fm["off"], fm["off"] + fm["size"] - 1, timeout=timeout)
    if fbuf is None or len(fbuf) != fm["size"]:
        raise RuntimeError(f"Incomplete FIBERMAP read for {url}")
    fmat = np.frombuffer(fbuf, dtype=np.uint8).reshape(n2, n1)

    ot, dt, st = fcols["TARGETID"]
    ora, dra, sra = fcols["TARGET_RA"]
    odec, ddec, sdec = fcols["TARGET_DEC"]
    tids = np.frombuffer(fmat[:, ot : ot + st].tobytes(), dtype=dt)
    tras = np.frombuffer(fmat[:, ora : ora + sra].tobytes(), dtype=dra).astype(np.float64)
    tdecs = np.frombuffer(fmat[:, odec : odec + sdec].tobytes(), dtype=ddec).astype(np.float64)

    # Exact Haversine separation
    r1 = math.radians(ra_f)
    d1 = math.radians(dec_f)
    r2 = np.radians(tras)
    d2 = np.radians(tdecs)
    sd = np.sin(0.5 * (d2 - d1))
    sr = np.sin(0.5 * (r2 - r1))
    a = np.clip(sd * sd + math.cos(d1) * np.cos(d2) * sr * sr, 0.0, 1.0)
    seps = np.degrees(2.0 * np.arcsin(np.sqrt(a))) * 3600.0

    hit_idx = np.where(np.isfinite(seps) & (seps <= float(radius_arcsec)))[0]
    hit_idx = hit_idx[np.argsort(seps[hit_idx])]
    out: list[dict[str, Any]] = []
    for idx in hit_idx:
        out.append(
            {
                "targetid": int(tids[idx]),
                "survey": sv,
                "program": pr,
                "healpix": hp,
                "target_ra": float(tras[idx]),
                "target_dec": float(tdecs[idx]),
                "sep_arcsec": round(float(seps[idx]), 4),
            }
        )
    return out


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
    spectrum (3600-9824 A; flux in ``1e-17 erg / (s cm^2 Angstrom)``),
    ``target_ra`` / ``target_dec``, and individual exposure metadata from
    ``EXP_FIBERMAP``.
    """
    tid = int(targetid)
    hp = int(healpix)
    sv = survey.strip()
    pr = program.strip()
    cache_npz = _cache_key("desi_coadd", f"{sv}:{pr}:{hp}:{tid}", "npz", cache_dir)
    cache_meta = cache_npz.with_suffix(".json")

    if use_cache and not force and cache_npz.exists() and cache_meta.exists():
        meta = _read_cached_json(cache_meta)
        arrs = _read_cached_npz(cache_npz, required_keys=("wavelength", "flux", "ivar", "mask"))
        if isinstance(meta, dict) and arrs is not None:
            out: dict[str, Any] = dict(arrs)
            out.update(meta)
            return out
        cache_npz.unlink(missing_ok=True)
        cache_meta.unlink(missing_ok=True)

    url = desi_coadd_url(sv, pr, hp)
    sess = _make_session()
    hmap, transferred = _map_desi_coadd_hdus(sess, url, timeout=timeout)

    fm = hmap["FIBERMAP"]
    n1, n2, fcols = _parse_bintable_cols(fm["header"], {"TARGETID", "TARGET_RA", "TARGET_DEC"})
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

    target_ra: float | None = None
    target_dec: float | None = None
    if "TARGET_RA" in fcols and "TARGET_DEC" in fcols:
        ora, dra, sra = fcols["TARGET_RA"]
        odec, ddec, sdec = fcols["TARGET_DEC"]
        target_ra = float(np.frombuffer(fmat[row_idx, ora : ora + sra].tobytes(), dtype=dra)[0])
        target_dec = float(np.frombuffer(fmat[row_idx, odec : odec + sdec].tobytes(), dtype=ddec)[0])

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

    meta: dict[str, Any] = {
        "targetid": tid,
        "survey": sv,
        "program": pr,
        "healpix": hp,
        "row_idx": row_idx,
        "target_ra": target_ra,
        "target_dec": target_dec,
        "flux_unit": "1e-17 erg / (s cm^2 Angstrom)",
        "url": url,
        "exposures": exposures,
        "bytes_transferred": transferred,
    }
    if use_cache:
        _atomic_write_npz(cache_npz, **arrays)
        _atomic_write_text(cache_meta, json.dumps(meta, indent=2))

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
            cached = (
                _read_cached_npz(cache_npz, required_keys=("wavelength", "flux", "ivar", "mask"))
                if (use_cache and not force)
                else None
            )
            if cached is not None and "sky_flux" in cached:
                w = cached["wavelength"]
                f = cached["flux"]
                iv = cached["ivar"]
                mk = cached["mask"]
                sky_f = cached["sky_flux"]
                sky_iv = cached["sky_ivar"]
                sky_mk = cached["sky_mask"]
                n_sky = int(cached["n_sky_fibers"][0]) if "n_sky_fibers" in cached else 0
            else:
                raw_fits: bytes | None = None
                last_err: Exception | None = None
                for attempt in range(1, 4):
                    try:
                        resp = sess.get(url, timeout=timeout)
                        if resp.status_code == 200 and resp.content:
                            raw_fits = gzip.decompress(resp.content)
                            break
                        if resp.status_code == 404:
                            raise FileNotFoundError(f"DESI cframe not found (HTTP 404): {url}")
                        last_err = RuntimeError(f"cframe HTTP {resp.status_code} for {url}")
                    except FileNotFoundError:
                        raise
                    except Exception as exc:
                        last_err = exc
                    if attempt < 3:
                        time.sleep(1.0 * attempt)
                if raw_fits is None:
                    raise RuntimeError(f"Failed downloading DESI cframe {url}: {last_err}")

                with fits.open(io.BytesIO(raw_fits), memmap=False) as hdul:
                    w = np.asarray(hdul["WAVELENGTH"].data, dtype=np.float64)
                    all_flux = np.asarray(hdul["FLUX"].data, dtype=np.float64)
                    all_ivar = np.asarray(hdul["IVAR"].data, dtype=np.float64)
                    all_mask = np.asarray(hdul["MASK"].data, dtype=np.int32)
                    f = np.asarray(all_flux[fib_in_petal], dtype=np.float64)
                    iv = np.asarray(all_ivar[fib_in_petal], dtype=np.float64)
                    mk = np.asarray(all_mask[fib_in_petal], dtype=np.int32)

                    # Extract same-petal SKY fiber stack (zero extra network bytes)
                    sky_f = np.zeros_like(w)
                    sky_iv = np.zeros_like(w)
                    sky_mk = np.ones_like(mk)
                    n_sky = 0
                    if "FIBERMAP" in hdul and hdul["FIBERMAP"].data is not None:
                        fm_tab = hdul["FIBERMAP"].data
                        col_names = {c.upper() for c in fm_tab.columns.names}
                        if "OBJTYPE" in col_names:
                            raw_obj = fm_tab["OBJTYPE"]
                            obj_types = np.array(
                                [
                                    (x.decode("ascii", "ignore") if isinstance(x, (bytes, bytearray)) else str(x)).strip().upper()
                                    for x in raw_obj
                                ]
                            )
                            sky_idx = np.where(obj_types == "SKY")[0]
                            sky_idx = sky_idx[sky_idx != fib_in_petal]
                            if sky_idx.size >= 3:
                                n_sky = int(sky_idx.size)
                                sf = all_flux[sky_idx]
                                siv = all_ivar[sky_idx]
                                smk = all_mask[sky_idx]
                                good_s = (smk == 0) & (siv > 0.0) & np.isfinite(sf)
                                sw = np.where(good_s, siv, 0.0)
                                sky_iv = np.sum(sw, axis=0)
                                sky_f = np.where(
                                    sky_iv > 0.0,
                                    np.sum(np.where(good_s, sf * sw, 0.0), axis=0) / np.maximum(sky_iv, 1e-30),
                                    0.0,
                                )
                                sky_mk = np.where(sky_iv > 0.0, 0, 1).astype(np.int32)
                if use_cache:
                    _atomic_write_npz(
                        cache_npz,
                        wavelength=w,
                        flux=f,
                        ivar=iv,
                        mask=mk,
                        sky_flux=sky_f,
                        sky_ivar=sky_iv,
                        sky_mask=sky_mk,
                        n_sky_fibers=np.array([n_sky], dtype=np.int32),
                    )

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
                    "sky_flux": sky_f,
                    "sky_ivar": sky_iv,
                    "sky_mask": sky_mk,
                    "n_sky_fibers": n_sky,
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

        cfg = Config(
            signature_version=UNSIGNED,
            connect_timeout=min(int(timeout), 15),
            read_timeout=int(timeout),
            retries={"max_attempts": 2},
        )
        s3 = boto3.client("s3", config=cfg)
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
        tmp_path: Path | None = None
        try:
            with sess.get(url, stream=True, timeout=timeout) as resp:
                if resp.status_code == 200:
                    fd, tmp_name = tempfile.mkstemp(
                        prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent)
                    )
                    tmp_path = Path(tmp_name)
                    with os.fdopen(fd, "wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1 << 16):
                            if chunk:
                                fh.write(chunk)
                        fh.flush()
                    if not _validate_fits_file(tmp_path):
                        tmp_path.unlink(missing_ok=True)
                        last_err = RuntimeError(f"Downloaded FITS failed validation for {url}")
                    else:
                        os.replace(tmp_path, dest)
                        return dest
                else:
                    last_err = RuntimeError(f"S3 HTTP {resp.status_code} for {url}")
        except requests.RequestException as exc:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            last_err = exc
        if attempt < 3:
            _backoff_sleep(attempt, base=1.0)
    raise RuntimeError(f"Failed downloading s3://{STSCI_S3_BUCKET}/{key}: {last_err}")


def list_tess_sectors(
    tic_id: int | str,
    *,
    pipeline: str = "spoc",
    timeout: int = 20,
    use_cache: bool = True,
    force: bool = False,
    cache_dir: str | Path | None = None,
) -> list[int]:
    """List available TESS observing sectors for ``tic_id`` via public MAST CAOM API."""
    tic_num = parse_tic_id(tic_id)
    pipe = pipeline.strip().lower().replace("_", "-")
    prov_map = {"spoc": "SPOC", "tess-spoc": "TESS-SPOC", "qlp": "QLP"}
    if pipe not in prov_map:
        raise ValueError(
            f"Unsupported TESS pipeline '{pipeline}'; expected 'spoc', 'tess-spoc', or 'qlp'."
        )
    prov = prov_map[pipe]

    cache_path = _cache_key("tess_sectors", f"{pipe}:{tic_num}", "json", cache_dir)
    if use_cache and not force:
        cached = _read_cached_json(cache_path)
        if isinstance(cached, list):
            return [int(s) for s in cached]

    req_obj = {
        "service": "Mast.Caom.Filtered",
        "params": {
            "columns": "sequence_number,provenance_name",
            "filters": [
                {"paramName": "target_name", "values": [str(tic_num)]},
                {"paramName": "provenance_name", "values": [prov]},
            ],
        },
        "format": "json",
        "pagesize": 500,
        "page": 1,
    }
    sess = _make_session()
    resp = sess.post(MAST_INVOKE_URL, data={"request": json.dumps(req_obj)}, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"MAST sector lookup HTTP {resp.status_code}: {resp.text[:300]}")
    payload = resp.json()
    rows = payload.get("data") or []
    sectors = sorted(
        {
            int(row["sequence_number"])
            for row in rows
            if row.get("sequence_number") is not None and str(row["sequence_number"]).isdigit()
        }
    )
    if use_cache:
        _atomic_write_text(cache_path, json.dumps(sectors))
    return sectors


def fetch_tess_s3(
    tic_id: int | str,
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
    tic_id : int | str
        TESS Input Catalog identifier (integer or string such as ``'TIC 100100827'``).
    sector : int
        TESS observing sector number.
    product : {"lc", "tp", "llc"}
        ``"lc"`` for SPOC / TESS-SPOC ``_lc.fits`` (or QLP ``_llc.fits``),
        ``"tp"`` for SPOC or TESS-SPOC Target Pixel File ``_tp.fits``.
    pipeline : {"spoc", "tess-spoc", "qlp"}
        Data product pipeline.
    """
    tic_num = parse_tic_id(tic_id)
    sec_num = int(sector)
    if sec_num <= 0:
        raise ValueError(f"TESS sector must be positive, got {sector}")

    pipe = pipeline.strip().lower().replace("_", "-")
    prod = product.strip().lower()
    if pipe == "qlp":
        if prod in {"tp", "tpf"}:
            raise ValueError(
                "TESS Target Pixel Files ('tp') are available for pipeline='spoc' or 'tess-spoc' only; "
                "QLP provides FFI light curves ('lc'/'llc') only."
            )
        if prod not in {"lc", "lightcurve", "llc"}:
            raise ValueError(f"Unsupported TESS QLP product '{product}'; expected 'lc' or 'llc'.")
        suffix = "_llc.fits"
    elif pipe in {"spoc", "tess-spoc"}:
        if prod in {"tp", "tpf"}:
            suffix = "_tp.fits"
        elif prod in {"lc", "lightcurve"}:
            suffix = "_lc.fits"
        else:
            raise ValueError(
                f"Unsupported TESS {pipe.upper()} product '{product}'; expected 'lc' or 'tp'."
            )
    else:
        raise ValueError(
            f"Unsupported TESS S3 pipeline '{pipeline}'; expected 'spoc', 'tess-spoc', or 'qlp'."
        )

    # Offline-first cache check before contacting S3 (pipeline-scoped to prevent collisions)
    tess_dir = get_cache_dir(cache_dir) / "tess_s3"
    tess_dir.mkdir(parents=True, exist_ok=True)
    tic16 = f"{tic_num:016d}"
    sec_tag = f"s{sec_num:04d}"
    if use_cache and not force:
        if pipe == "tess-spoc":
            pattern = f"hlsp_tess-spoc*{tic16}*{sec_tag}*{suffix}"
        elif pipe == "qlp":
            pattern = f"hlsp_qlp*{sec_tag}*{tic16}*{suffix}"
        else:
            pattern = f"tess*{sec_tag}*{tic16}*{suffix}"
        for cand in sorted(tess_dir.glob(pattern)):
            if _validate_fits_file(cand):
                return cand
            cand.unlink(missing_ok=True)

    prefix = stpubdata_tess_prefix(tic_num, sec_num, pipeline=pipe)
    keys = _s3_list_unsigned(prefix, timeout=min(timeout, 25))
    matches = [k for k in keys if k.endswith(suffix)]
    if not matches:
        raise FileNotFoundError(
            f"No TESS {pipe.upper()} '{suffix}' file found at s3://{STSCI_S3_BUCKET}/{prefix}"
        )
    key = matches[0]
    fname = Path(key).name
    dest = tess_dir / fname
    if use_cache and not force and dest.exists():
        if _validate_fits_file(dest):
            return dest
        dest.unlink(missing_ok=True)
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
    if use_cache and not force and dest.exists():
        if _validate_fits_file(dest):
            return dest
        dest.unlink(missing_ok=True)
    return _s3_download_unsigned(key, dest, timeout=timeout)


# ---------------------------------------------------------------------------
# 6. Multi-Survey Optical Cutouts (Legacy DR10, Subaru HSC DR3, DSS2)
# ---------------------------------------------------------------------------


def _warn_if_blank_cutout(data: bytes, layer: str, ra: float, dec: float, size_px: int = 128) -> None:
    """Emit a warning when a returned JPEG cutout is completely uniform/blank."""
    is_blank = False
    checked = False
    try:
        from PIL import Image  # type: ignore[import-not-found]

        with Image.open(io.BytesIO(data)) as im:
            arr = np.asarray(im, dtype=np.float32)
        checked = True
        if arr.size > 0 and float(np.std(arr)) < 1.0:
            is_blank = True
    except Exception:
        pass
    if not checked and size_px >= 64 and len(data) < 1100:
        is_blank = True
    if is_blank:
        warnings.warn(
            f"{layer} cutout at ({ra:.5f}, {dec:.5f}) appears blank/uniform "
            "(coordinates may lie outside survey footprint).",
            UserWarning,
            stacklevel=3,
        )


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
    """Fetch a JPEG sky cutout from Legacy DR10, Legacy residuals, HSC DR3, PS1, DSS2, or DSS1."""
    ra_f, dec_f = validate_coordinates(ra, dec)
    sz = int(size_px)
    px = float(pixscale_arcsec)
    if sz <= 0:
        raise ValueError(f"size_px must be positive, got {size_px}")
    if not math.isfinite(px) or px <= 0.0:
        raise ValueError(f"pixscale_arcsec must be finite and positive, got {pixscale_arcsec}")

    sv = survey.strip().lower()
    alias_map = {
        "legacy": "ls-dr10",
        "ls-dr10": "ls-dr10",
        "dr10": "ls-dr10",
        "legacy-resid": "ls-dr10-resid",
        "ls-dr10-resid": "ls-dr10-resid",
        "dr10-resid": "ls-dr10-resid",
        "resid": "ls-dr10-resid",
        "hsc": "hsc-dr3",
        "hsc-dr3": "hsc-dr3",
        "unwise": "unwise-neo7",
        "dss2": "dss2",
        "dss2-color": "dss2",
        "dss2-red": "dss2-red",
        "dss2_red": "dss2-red",
        "dss2-blue": "dss2-blue",
        "dss2_blue": "dss2-blue",
        "dss1": "dss1",
        "dss1-red": "dss1",
        "poss1": "dss1",
        "poss1_red": "dss1",
        "ps1": "ps1",
        "panstarrs": "ps1",
    }
    if sv not in alias_map:
        raise ValueError(
            f"Unsupported cutout survey '{survey}'. Supported: ls-dr10, ls-dr10-resid, "
            "hsc-dr3, ps1, dss2, dss2-red, dss2-blue, dss1, unwise."
        )
    layer = alias_map[sv]
    key_str = f"{layer}:{ra_f:.6f}:{dec_f:.6f}:{sz}:{px:.4f}"
    cache_path = _cache_key("cutouts", key_str, "jpg", cache_dir)
    if use_cache and not force and cache_path.exists():
        raw = cache_path.read_bytes()
        if _validate_jpeg_bytes(raw):
            _warn_if_blank_cutout(raw, layer, ra_f, dec_f, size_px=sz)
            return raw
        cache_path.unlink(missing_ok=True)

    hips_layers = {
        "dss2": ("CDS/P/DSS2/color", 0.015),
        "dss2-red": ("CDS/P/DSS2/red", 0.015),
        "dss2-blue": ("CDS/P/DSS2/blue", 0.015),
        "ps1": ("CDS/P/PanSTARRS/DR1/color-z-zg-g", 0.005),
    }
    if layer in hips_layers:
        hips_id, min_fov = hips_layers[layer]
        fov_deg = max((sz * px) / 3600.0, min_fov)
        params = {
            "hips": hips_id,
            "width": str(sz),
            "height": str(sz),
            "fov": f"{fov_deg:.6f}",
            "projection": "TAN",
            "coordsys": "icrs",
            "ra": f"{ra_f:.6f}",
            "dec": f"{dec_f:.6f}",
            "format": "jpg",
        }
        url = f"{CDS_HIPS2FITS_URL}?{urllib.parse.urlencode(params)}"
    elif layer == "dss1":
        fov_deg = max((sz * px) / 3600.0, 0.015)
        params = {
            "Position": f"{ra_f:.6f}, {dec_f:.6f}",
            "Survey": "dss1r",
            "Pixels": str(sz),
            "Size": f"{fov_deg:.6f}",
            "Return": "JPG",
        }
        url = f"{SKYVIEW_CUTOUT_URL}?{urllib.parse.urlencode(params)}"
    else:
        params = {
            "ra": f"{ra_f:.6f}",
            "dec": f"{dec_f:.6f}",
            "layer": layer,
            "pixscale": f"{px:.4f}",
            "size": str(sz),
        }
        url = f"{LEGACY_CUTOUT_URL}?{urllib.parse.urlencode(params)}"

    sess = _make_session()
    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            resp = sess.get(url, timeout=timeout)
            if resp.status_code == 200 and _validate_jpeg_bytes(resp.content):
                if use_cache:
                    _atomic_write_bytes(cache_path, resp.content)
                _warn_if_blank_cutout(resp.content, layer, ra_f, dec_f, size_px=sz)
                return resp.content
            last_err = RuntimeError(f"Cutout HTTP {resp.status_code} ({len(resp.content)} bytes)")
        except requests.RequestException as exc:
            last_err = exc
        if attempt < 3:
            _backoff_sleep(attempt, base=1.0)
    raise RuntimeError(f"Failed fetching {layer} cutout at ({ra_f:.5f}, {dec_f:.5f}): {last_err}")


def query_mast_imaging(
    ra: float,
    dec: float,
    radius_arcsec: float = 15.0,
    *,
    missions: Sequence[str] = ("HST", "JWST", "EUCLID"),
    top: int = 50,
    timeout: int = 20,
    max_attempts: int = 3,
    use_cache: bool = True,
    force: bool = False,
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Fast filtered MAST CAOM query for space imaging (HST, JWST, Euclid).

    Uses ``Mast.Caom.Filtered`` restricted to the requested missions and a tight
    ``(s_ra, s_dec)`` bounding box, then filters exact spherical separation
    ``<= radius_arcsec`` sorted by ``sep_arcsec ASC``.
    """
    ra_f, dec_f = validate_coordinates(ra, dec, radius_arcsec)
    rad_arcsec = float(radius_arcsec)
    if int(top) < 1:
        raise ValueError(f"top must be >= 1, got {top}")
    mission_list = [m.strip().upper() for m in missions if str(m).strip()]
    if not mission_list:
        raise ValueError("missions must contain at least one mission name.")

    rad_deg = rad_arcsec / 3600.0
    dec_lo = max(-90.0, dec_f - rad_deg)
    dec_hi = min(90.0, dec_f + rad_deg)
    if abs(dec_f) + rad_deg >= 89.0:
        ra_ranges = [{"min": 0.0, "max": 360.0}]
    else:
        cos_dec = max(math.cos(math.radians(max(abs(dec_lo), abs(dec_hi)))), 1e-4)
        dra = min(180.0, rad_deg / cos_dec)
        ra_lo = (ra_f - dra) % 360.0
        ra_hi = (ra_f + dra) % 360.0
        if dra >= 180.0:
            ra_ranges = [{"min": 0.0, "max": 360.0}]
        elif ra_lo <= ra_hi:
            ra_ranges = [{"min": ra_lo, "max": ra_hi}]
        else:
            ra_ranges = [{"min": ra_lo, "max": 360.0}, {"min": 0.0, "max": ra_hi}]

    cols = [
        "obs_collection",
        "instrument_name",
        "filters",
        "dataproduct_type",
        "t_exptime",
        "obs_id",
        "s_ra",
        "s_dec",
    ]
    req_obj = {
        "service": "Mast.Caom.Filtered",
        "params": {
            "columns": ",".join(cols),
            "filters": [
                {"paramName": "obs_collection", "values": mission_list},
                {"paramName": "s_ra", "values": ra_ranges},
                {"paramName": "s_dec", "values": [{"min": dec_lo, "max": dec_hi}]},
            ],
        },
        "format": "json",
        "pagesize": max(int(top) * 3, 50),
        "page": 1,
    }

    cache_key_str = f"{ra_f:.6f}:{dec_f:.6f}:{rad_arcsec:.2f}:{','.join(sorted(mission_list))}:{int(top)}"
    cache_path = _cache_key("mast_caom", cache_key_str, "csv", cache_dir)
    if use_cache and not force:
        cached = _read_cached_csv(cache_path)
        if cached is not None:
            return cached

    sess = _make_session()
    last_err: Exception | None = None
    rows: list[dict[str, Any]] | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = sess.post(MAST_INVOKE_URL, data={"request": json.dumps(req_obj)}, timeout=timeout)
            if resp.status_code == 200:
                payload = resp.json()
                if str(payload.get("status", "")).upper() == "ERROR":
                    last_err = RuntimeError(f"MAST CAOM error: {payload.get('msg')}")
                else:
                    rows = list(payload.get("data") or [])
                    break
            else:
                last_err = RuntimeError(f"MAST CAOM HTTP {resp.status_code}: {resp.text[:300]}")
        except Exception as exc:
            last_err = exc
        if attempt < max_attempts:
            _backoff_sleep(attempt, base=0.8)
    if rows is None:
        raise RuntimeError(f"MAST CAOM query failed after {max_attempts} attempts: {last_err}")

    if not rows:
        df = pd.DataFrame(columns=cols + ["sep_arcsec"])
    else:
        df = pd.DataFrame(rows)
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        df = df[cols].copy()
        r2 = np.radians(pd.to_numeric(df["s_ra"], errors="coerce").to_numpy(dtype=np.float64))
        d2 = np.radians(pd.to_numeric(df["s_dec"], errors="coerce").to_numpy(dtype=np.float64))
        r1, d1 = math.radians(ra_f), math.radians(dec_f)
        sd = np.sin(0.5 * (d2 - d1))
        sr = np.sin(0.5 * (r2 - r1))
        a = np.clip(sd * sd + math.cos(d1) * np.cos(d2) * sr * sr, 0.0, 1.0)
        seps = np.degrees(2.0 * np.arcsin(np.sqrt(a))) * 3600.0
        df["sep_arcsec"] = np.round(seps, 3)
        df = df[np.isfinite(seps) & (seps <= rad_arcsec)].sort_values("sep_arcsec").head(int(top)).reset_index(drop=True)

    if use_cache:
        _atomic_write_csv(cache_path, df)
    return df


__all__ = [
    "MAST_CAOM_TAP_SYNC",
    "MAST_INVOKE_URL",
    "USER_AGENT",
    "desi_healpix_from_radec",
    "fetch_allwise",
    "fetch_cutout",
    "fetch_desi_cframe_exposures",
    "fetch_desi_coadd",
    "fetch_kepler_s3",
    "fetch_neowise",
    "fetch_snad_ztf",
    "fetch_tess_s3",
    "gaia_tap_query",
    "get_cache_dir",
    "heasarc_tap_query",
    "list_tess_sectors",
    "query_mast_imaging",
    "resolve_desi_target",
]
