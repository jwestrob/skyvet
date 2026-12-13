"""Clean Python connector for local DuckDB astronomical data lakes (SkyLake).

Provides read-only (concurrent-safe) schema discovery, exact spherical cone
searches (handling RA=0/360 and polar boundaries), and high-throughput catalog
deduplication backed by DuckDB SQL and ``skyvet.kernels.cone_crossmatch``.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
from typing import Any, Sequence

import duckdb
import numpy as np
import pandas as pd

from .kernels import cone_crossmatch
from .schemas import validate_coordinates

_RA_CANDIDATES = (
    "ra", "ra_deg", "raj2000", "ra_j2000", "target_ra", "mean_fiber_ra",
    "s_ra", "ra_icrs", "ra_ep2000", "ra_mean",
)
_DEC_CANDIDATES = (
    "dec", "dec_deg", "dej2000", "de_j2000", "dec_j2000", "target_dec",
    "mean_fiber_dec", "s_dec", "dec_icrs", "dec_ep2000", "dec_mean",
)
_ID_CANDIDATES = (
    "source_id", "targetid", "tic_id", "tic", "kic", "main_id", "name",
    "designation", "oid", "objid", "id", "lens_source_id", "detuid",
)
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _quote_ident(name: str) -> str:
    """Safely double-quote a DuckDB SQL identifier."""
    escaped = name.replace('"', '""')
    return f'"{escaped}"'


def _detect_col(columns: Sequence[str], candidates: Sequence[str]) -> str | None:
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


class SkyLake:
    """Read-only DuckDB connector for local SkyLake catalog databases.

    Parameters
    ----------
    path : str | Path | None
        Path to a DuckDB file. If ``None``, reads the ``SKYLAKE_PATH``
        environment variable.
    read_only : bool
        Open DuckDB in read-only mode (default ``True`` for safe parallel
        access from cluster workers).
    """

    def __init__(self, path: str | Path | None = None, *, read_only: bool = True) -> None:
        raw = path if path is not None else os.environ.get("SKYLAKE_PATH")
        if not raw:
            raise ValueError(
                "No SkyLake database path provided. Pass path=... or set SKYLAKE_PATH."
            )
        self.path = Path(raw).expanduser().resolve()
        if read_only and not self.path.exists():
            raise FileNotFoundError(f"SkyLake DuckDB file not found: {self.path}")
        self.read_only = bool(read_only)
        self._con = duckdb.connect(str(self.path), read_only=self.read_only)
        self._meta_cache: dict[str, dict[str, Any]] | None = None

    def __enter__(self) -> "SkyLake":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying DuckDB connection."""
        if getattr(self, "_con", None) is not None:
            self._con.close()
            self._con = None  # type: ignore[assignment]

    def _introspect(self, refresh: bool = False) -> dict[str, dict[str, Any]]:
        if self._meta_cache is not None and not refresh:
            return self._meta_cache
        tbl_rows = self._con.execute(
            """
            SELECT table_name, table_type
            FROM information_schema.tables
            WHERE table_schema = 'main'
            ORDER BY table_name
            """
        ).fetchall()
        meta: dict[str, dict[str, Any]] = {}
        for tname, ttype in tbl_rows:
            col_rows = self._con.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'main' AND table_name = ?
                ORDER BY ordinal_position
                """,
                [tname],
            ).fetchall()
            cols = [r[0] for r in col_rows]
            meta[tname] = {
                "table_name": tname,
                "table_type": ttype,
                "columns": cols,
                "ra_col": _detect_col(cols, _RA_CANDIDATES),
                "dec_col": _detect_col(cols, _DEC_CANDIDATES),
                "id_col": _detect_col(cols, _ID_CANDIDATES),
            }
        self._meta_cache = meta
        return meta

    def tables(self, *, count_rows: bool = True, refresh: bool = False) -> pd.DataFrame:
        """Return a summary DataFrame of all tables and views in the SkyLake DB."""
        meta = self._introspect(refresh=refresh)
        rows: list[dict[str, Any]] = []
        for tname, info in meta.items():
            n_rows: int | None = None
            if count_rows:
                try:
                    n_rows = int(
                        self._con.execute(f"SELECT COUNT(*) FROM {_quote_ident(tname)}").fetchone()[0]
                    )
                except Exception:
                    n_rows = None
            rows.append(
                {
                    "table_name": tname,
                    "table_type": info["table_type"],
                    "row_count": n_rows,
                    "n_columns": len(info["columns"]),
                    "ra_col": info["ra_col"],
                    "dec_col": info["dec_col"],
                    "id_col": info["id_col"],
                    "columns": ", ".join(info["columns"]),
                }
            )
        return pd.DataFrame(rows)

    def query(self, sql: str, params: Sequence[Any] | None = None) -> pd.DataFrame:
        """Execute an arbitrary read-only SQL query and return a DataFrame."""
        if params is not None:
            return self._con.execute(sql, list(params)).df()
        return self._con.execute(sql).df()

    def cone_search(
        self,
        table: str,
        ra: float,
        dec: float,
        radius_arcsec: float = 15.0,
        *,
        ra_col: str | None = None,
        dec_col: str | None = None,
        columns: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Run an exact spherical cone search on ``table`` inside DuckDB.

        Uses a bounding-box pre-filter (handling RA=0/360 wrap and high
        declinations) followed by exact Haversine angular separation sorted by
        ``sep_arcsec ASC``.
        """
        ra_f, dec_f = validate_coordinates(ra, dec, radius_arcsec)
        rad_arcsec = float(radius_arcsec)
        if limit is not None and (isinstance(limit, bool) or int(limit) < 1):
            raise ValueError(f"limit must be >= 1, got {limit}")

        meta = self._introspect()
        if table not in meta:
            raise KeyError(f"Table '{table}' not found in {self.path}. Available: {sorted(meta)}")
        info = meta[table]
        r_col = ra_col or info["ra_col"]
        d_col = dec_col or info["dec_col"]
        if not r_col or not d_col:
            raise ValueError(
                f"Table '{table}' has no auto-detected RA/Dec columns (columns: {info['columns']}). "
                "Specify ra_col and dec_col explicitly."
            )

        if columns is None:
            sel_sql = "*"
        else:
            sel_sql = ", ".join(_quote_ident(c) for c in columns)

        q_tbl = _quote_ident(table)
        q_ra = _quote_ident(r_col)
        q_dec = _quote_ident(d_col)

        rad_deg = rad_arcsec / 3600.0
        dec_lo = max(-90.0, dec_f - rad_deg)
        dec_hi = min(90.0, dec_f + rad_deg)

        # RA bounding predicate (skip RA clip near celestial poles)
        if abs(dec_f) + rad_deg >= 89.0:
            ra_pred = "TRUE"
        else:
            # Conservative cos(dec) uses max(|dec_lo|, |dec_hi|) so box never shrinks
            cos_dec = max(math.cos(math.radians(max(abs(dec_lo), abs(dec_hi)))), 1e-4)
            dra = min(180.0, rad_deg / cos_dec)
            ra_lo = (ra_f - dra) % 360.0
            ra_hi = (ra_f + dra) % 360.0
            if dra >= 180.0:
                ra_pred = "TRUE"
            elif ra_lo <= ra_hi:
                ra_pred = f"{q_ra} BETWEEN {ra_lo:.9f} AND {ra_hi:.9f}"
            else:
                ra_pred = f"({q_ra} >= {ra_lo:.9f} OR {q_ra} <= {ra_hi:.9f})"

        sep_expr = (
            f"DEGREES(2.0 * ASIN(LEAST(1.0, SQRT("
            f"POWER(SIN(RADIANS({q_dec} - {dec_f:.9f}) * 0.5), 2) + "
            f"COS(RADIANS({dec_f:.9f})) * COS(RADIANS({q_dec})) * "
            f"POWER(SIN(RADIANS({q_ra} - {ra_f:.9f}) * 0.5), 2)"
            f")))) * 3600.0"
        )

        limit_sql = f" LIMIT {int(limit)}" if limit is not None else ""
        sql = f"""
            SELECT * FROM (
                SELECT {sel_sql}, {sep_expr} AS sep_arcsec
                FROM {q_tbl}
                WHERE {q_dec} BETWEEN {dec_lo:.9f} AND {dec_hi:.9f}
                  AND {ra_pred}
                  AND {q_ra} IS NOT NULL AND {q_dec} IS NOT NULL
            ) sub
            WHERE sep_arcsec <= {rad_arcsec:.9f}
            ORDER BY sep_arcsec ASC{limit_sql}
        """
        return self._con.execute(sql).df()

    def dedup(
        self,
        df: pd.DataFrame,
        radius_arcsec: float = 15.0,
        *,
        tables: Sequence[str] | None = None,
        ra_col: str = "ra",
        dec_col: str = "dec",
        id_col: str | None = None,
        annotate: bool = False,
    ) -> pd.DataFrame:
        """Cross-match a candidate DataFrame against SkyLake spatial tables.

        Parameters
        ----------
        df : pd.DataFrame
            Candidate table containing sky coordinates.
        radius_arcsec : float
            Match cone radius in arcseconds.
        tables : Sequence[str] | None
            Subset of SkyLake tables to check (defaults to all spatial tables).
        annotate : bool
            If ``False`` (default), returns a tidy match table with one row per
            ``(candidate, SkyLake match)`` pair. If ``True``, returns a copy of
            ``df`` annotated with ``skylake_hit``, ``skylake_n_hits``,
            ``skylake_nearest_table``, ``skylake_nearest_id``, and
            ``skylake_nearest_sep_arcsec``.
        """
        if ra_col not in df.columns or dec_col not in df.columns:
            raise ValueError(f"Input DataFrame must contain '{ra_col}' and '{dec_col}'.")
        validate_coordinates(0.0, 0.0, radius_arcsec)

        meta = self._introspect()
        if tables is None:
            target_tables = [
                t for t, info in meta.items() if info["ra_col"] and info["dec_col"]
            ]
        else:
            target_tables = list(tables)

        cand_ra = pd.to_numeric(df[ra_col], errors="coerce").to_numpy(dtype=np.float64)
        cand_dec = pd.to_numeric(df[dec_col], errors="coerce").to_numpy(dtype=np.float64)
        valid_mask = np.isfinite(cand_ra) & np.isfinite(cand_dec)
        valid_idx = np.where(valid_mask)[0]

        match_rows: list[dict[str, Any]] = []
        if valid_idx.size > 0 and target_tables:
            v_ra = cand_ra[valid_idx]
            v_dec = cand_dec[valid_idx]
            rad_deg = float(radius_arcsec) / 3600.0
            dec_min = max(-90.0, float(np.min(v_dec)) - rad_deg)
            dec_max = min(90.0, float(np.max(v_dec)) + rad_deg)

            for tname in target_tables:
                if tname not in meta:
                    raise KeyError(f"Table '{tname}' not found in {self.path}.")
                info = meta[tname]
                tr_col, td_col, ti_col = info["ra_col"], info["dec_col"], info["id_col"]
                if not tr_col or not td_col:
                    continue

                if v_ra.size <= 32:
                    # Direct DuckDB cone queries are fastest for small candidate lists
                    for pos_i, orig_i in enumerate(valid_idx):
                        sub = self.cone_search(
                            tname, float(v_ra[pos_i]), float(v_dec[pos_i]), radius_arcsec
                        )
                        for _, mrow in sub.iterrows():
                            match_rows.append(
                                {
                                    "candidate_index": int(orig_i),
                                    "candidate_id": df.iloc[orig_i][id_col] if id_col and id_col in df.columns else int(orig_i),
                                    "table": tname,
                                    "match_id": str(mrow[ti_col]) if ti_col and ti_col in mrow else "",
                                    "sep_arcsec": float(mrow["sep_arcsec"]),
                                    "match_ra": float(mrow[tr_col]),
                                    "match_dec": float(mrow[td_col]),
                                }
                            )
                else:
                    # Pull declination-bounded slice once and cross-match with Numba kernel
                    id_sql = f", CAST({_quote_ident(ti_col)} AS VARCHAR) AS _mid" if ti_col else ", '' AS _mid"
                    sql = (
                        f"SELECT CAST({_quote_ident(tr_col)} AS DOUBLE) AS _ra, "
                        f"CAST({_quote_ident(td_col)} AS DOUBLE) AS _dec{id_sql} "
                        f"FROM {_quote_ident(tname)} "
                        f"WHERE {_quote_ident(td_col)} BETWEEN {dec_min:.9f} AND {dec_max:.9f} "
                        f"AND {_quote_ident(tr_col)} IS NOT NULL AND {_quote_ident(td_col)} IS NOT NULL"
                    )
                    cat = self._con.execute(sql).df()
                    if len(cat) == 0:
                        continue
                    i1, i2, seps = cone_crossmatch(
                        v_ra, v_dec,
                        cat["_ra"].to_numpy(dtype=np.float64),
                        cat["_dec"].to_numpy(dtype=np.float64),
                        radius_arcsec,
                    )
                    mids = cat["_mid"].to_numpy()
                    mras = cat["_ra"].to_numpy(dtype=np.float64)
                    mdecs = cat["_dec"].to_numpy(dtype=np.float64)
                    for a, b, sep in zip(i1, i2, seps):
                        orig_i = int(valid_idx[a])
                        match_rows.append(
                            {
                                "candidate_index": orig_i,
                                "candidate_id": df.iloc[orig_i][id_col] if id_col and id_col in df.columns else orig_i,
                                "table": tname,
                                "match_id": str(mids[b]),
                                "sep_arcsec": float(sep),
                                "match_ra": float(mras[b]),
                                "match_dec": float(mdecs[b]),
                            }
                        )

        cols = [
            "candidate_index", "candidate_id", "table", "match_id",
            "sep_arcsec", "match_ra", "match_dec",
        ]
        matches = (
            pd.DataFrame(match_rows, columns=cols)
            .sort_values(["candidate_index", "sep_arcsec"])
            .reset_index(drop=True)
            if match_rows
            else pd.DataFrame(columns=cols)
        )

        if not annotate:
            return matches

        out = df.copy()
        n = len(out)
        hit_arr = np.zeros(n, dtype=bool)
        cnt_arr = np.zeros(n, dtype=np.int64)
        tbl_arr = np.full(n, "", dtype=object)
        mid_arr = np.full(n, "", dtype=object)
        sep_arr = np.full(n, np.nan, dtype=np.float64)

        if len(matches) > 0:
            for cidx, grp in matches.groupby("candidate_index"):
                ci = int(cidx)
                hit_arr[ci] = True
                cnt_arr[ci] = len(grp)
                first = grp.iloc[0]
                tbl_arr[ci] = str(first["table"])
                mid_arr[ci] = str(first["match_id"])
                sep_arr[ci] = float(first["sep_arcsec"])

        out["skylake_hit"] = hit_arr
        out["skylake_n_hits"] = cnt_arr
        out["skylake_nearest_table"] = tbl_arr
        out["skylake_nearest_id"] = mid_arr
        out["skylake_nearest_sep_arcsec"] = sep_arr
        return out


__all__ = ["SkyLake"]
