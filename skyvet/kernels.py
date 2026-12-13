"""Numba-accelerated astrophysical physics kernels.

Implements five compiled computational kernels:
1. ``cone_crossmatch`` — O(N log M) sorted-declination spherical cross-matcher.
2. ``asymmetric_dip_scan`` — Multi-scale rolling dip and exocomet skewness detector.
3. ``fast_lomb_scargle`` — Parallel floating-mean Lomb-Scargle periodogram.
4. ``batch_pspl_fit`` — Paczynski PSPL microlensing grid search + analytical flux-ratio refinement.
5. ``integrate_mw_orbit_3d`` & ``mc_encounter_pvalue`` — 3D axisymmetric Milky Way
   RK4 orbit integrator and parallel Monte Carlo encounter null test.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from numba import njit, prange
import numpy as np

# Physical constants for Galactocentric orbit integration
G_KPC_KMS2_MSUN = 4.30091727003628e-6
KPC_PER_MYR_TO_KMS = 977.7922216807891
KMS_TO_KPC_PER_MYR = 1.0 / KPC_PER_MYR_TO_KMS

# Default 3-component axisymmetric Milky Way potential parameters:
# Hernquist bulge + Miyamoto-Nagai disk + spherical NFW halo
# Produces v_circ(8.122 kpc) = 230.01 km/s and v_esc(8.122 kpc) = 557.82 km/s.
DEFAULT_MW_PARAMS = (
    5.00e9,   # M_bul [M_sun]
    0.60,     # a_bul [kpc]
    6.80e10,  # M_dsk [M_sun]
    3.00,     # a_dsk [kpc]
    0.28,     # b_dsk [kpc]
    5.40e11,  # M_hal [M_sun]
    15.62,    # r_hal [kpc]
)


# ===========================================================================
# 1. Spherical Cone Cross-Matcher: O(N log M) Sorted-Declination Sweep
# ===========================================================================


@njit(cache=True)
def _lower_bound(arr: np.ndarray, val: float) -> int:
    lo = 0
    hi = arr.shape[0]
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _upper_bound(arr: np.ndarray, val: float) -> int:
    lo = 0
    hi = arr.shape[0]
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] <= val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True, parallel=True)
def _cone_crossmatch_counts(
    x1: np.ndarray,
    y1: np.ndarray,
    z1: np.ndarray,
    dec1_deg: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    z2: np.ndarray,
    dec2_sorted_deg: np.ndarray,
    rad_deg: float,
    chord2_max: float,
) -> np.ndarray:
    n1 = x1.shape[0]
    counts = np.zeros(n1, dtype=np.int64)
    for i in prange(n1):
        d1 = dec1_deg[i]
        lo = _lower_bound(dec2_sorted_deg, d1 - rad_deg)
        hi = _upper_bound(dec2_sorted_deg, d1 + rad_deg)
        xi = x1[i]
        yi = y1[i]
        zi = z1[i]
        c = 0
        for j in range(lo, hi):
            dx = xi - x2[j]
            dy = yi - y2[j]
            dz = zi - z2[j]
            if dx * dx + dy * dy + dz * dz <= chord2_max:
                c += 1
        counts[i] = c
    return counts


@njit(cache=True, parallel=True)
def _cone_crossmatch_fill(
    x1: np.ndarray,
    y1: np.ndarray,
    z1: np.ndarray,
    dec1_deg: np.ndarray,
    idx1_map: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    z2: np.ndarray,
    dec2_sorted_deg: np.ndarray,
    idx2_sorted_map: np.ndarray,
    rad_deg: float,
    chord2_max: float,
    zero_radius: bool,
    offsets: np.ndarray,
    out_idx1: np.ndarray,
    out_idx2: np.ndarray,
    out_sep_arcsec: np.ndarray,
) -> None:
    n1 = x1.shape[0]
    rad_to_arcsec = 648000.0 / math.pi
    for i in prange(n1):
        d1 = dec1_deg[i]
        lo = _lower_bound(dec2_sorted_deg, d1 - rad_deg)
        hi = _upper_bound(dec2_sorted_deg, d1 + rad_deg)
        xi = x1[i]
        yi = y1[i]
        zi = z1[i]
        orig_i1 = idx1_map[i]
        pos = offsets[i]
        for j in range(lo, hi):
            xj = x2[j]
            yj = y2[j]
            zj = z2[j]
            dx = xi - xj
            dy = yi - yj
            dz = zi - zj
            ch2 = dx * dx + dy * dy + dz * dz
            if ch2 <= chord2_max:
                if zero_radius:
                    sep_arcsec = 0.0
                else:
                    # Exact atan2(||u x v||, u . v) preserves full precision at both 0 and 180 deg
                    cx = yi * zj - zi * yj
                    cy = zi * xj - xi * zj
                    cz = xi * yj - yi * xj
                    cross_norm = math.sqrt(cx * cx + cy * cy + cz * cz)
                    dot = xi * xj + yi * yj + zi * zj
                    sep_arcsec = math.atan2(cross_norm, dot) * rad_to_arcsec
                out_idx1[pos] = orig_i1
                out_idx2[pos] = idx2_sorted_map[j]
                out_sep_arcsec[pos] = sep_arcsec
                pos += 1


@njit(cache=True, parallel=True)
def _radec_to_unit_xyz(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = ra_deg.shape[0]
    x = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    z = np.empty(n, dtype=np.float64)
    deg2rad = math.pi / 180.0
    for i in prange(n):
        d_deg = dec_deg[i]
        if d_deg == 90.0:
            x[i] = 0.0
            y[i] = 0.0
            z[i] = 1.0
        elif d_deg == -90.0:
            x[i] = 0.0
            y[i] = 0.0
            z[i] = -1.0
        else:
            r_deg = ra_deg[i] % 360.0
            if r_deg == 360.0:
                r_deg = 0.0
            ra = r_deg * deg2rad
            dec = d_deg * deg2rad
            cd = math.cos(dec)
            x[i] = cd * math.cos(ra)
            y[i] = cd * math.sin(ra)
            z[i] = math.sin(dec)
    return x, y, z


def cone_crossmatch(
    ra1: np.ndarray | Sequence[float],
    dec1: np.ndarray | Sequence[float],
    ra2: np.ndarray | Sequence[float],
    dec2: np.ndarray | Sequence[float],
    radius_arcsec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spherical cone cross-match between two coordinate catalogs.

    Uses a Numba-parallelized sorted-declination binary-search sweep with
    exact 3D unit-sphere chord geometry (free of RA=0/360, polar, and antipodal
    artifacts). Non-finite (``NaN``/``Inf``) entries are skipped while
    preserving original catalog indices.

    Returns
    -------
    idx1, idx2, sep_arcsec : tuple[np.ndarray, np.ndarray, np.ndarray]
        Matched zero-based indices into catalogs 1 and 2, and exact angular
        separations in arcseconds.
    """
    ra1_a = np.asarray(ra1, dtype=np.float64)
    dec1_a = np.asarray(dec1, dtype=np.float64)
    ra2_a = np.asarray(ra2, dtype=np.float64)
    dec2_a = np.asarray(dec2, dtype=np.float64)
    if ra1_a.ndim != 1 or dec1_a.ndim != 1 or ra2_a.ndim != 1 or dec2_a.ndim != 1:
        raise ValueError("RA and Dec inputs must be 1D arrays.")
    if ra1_a.shape != dec1_a.shape or ra2_a.shape != dec2_a.shape:
        raise ValueError("RA and Dec arrays must have matching shapes.")
    if isinstance(radius_arcsec, bool):
        raise ValueError("radius_arcsec must be numeric, not bool.")
    rad_arcsec = float(radius_arcsec)
    if not math.isfinite(rad_arcsec) or rad_arcsec < 0.0:
        raise ValueError(f"radius_arcsec must be finite and non-negative, got {radius_arcsec}")

    ok1 = np.isfinite(ra1_a) & np.isfinite(dec1_a)
    ok2 = np.isfinite(ra2_a) & np.isfinite(dec2_a)
    if np.any(np.abs(dec1_a[ok1]) > 90.0) or np.any(np.abs(dec2_a[ok2]) > 90.0):
        raise ValueError("Declinations must lie within [-90, 90] degrees.")

    idx1_map = np.flatnonzero(ok1).astype(np.int64)
    idx2_map = np.flatnonzero(ok2).astype(np.int64)
    if idx1_map.size == 0 or idx2_map.size == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )

    ra1_v = np.ascontiguousarray(ra1_a[idx1_map], dtype=np.float64)
    dec1_v = np.ascontiguousarray(dec1_a[idx1_map], dtype=np.float64)
    ra2_v = ra2_a[idx2_map]
    dec2_v = dec2_a[idx2_map]

    order2 = np.argsort(dec2_v, kind="mergesort").astype(np.int64)
    ra2_s = np.ascontiguousarray(ra2_v[order2], dtype=np.float64)
    dec2_s = np.ascontiguousarray(dec2_v[order2], dtype=np.float64)
    idx2_sorted_map = np.ascontiguousarray(idx2_map[order2], dtype=np.int64)

    x1, y1, z1 = _radec_to_unit_xyz(ra1_v, dec1_v)
    x2, y2, z2 = _radec_to_unit_xyz(ra2_s, dec2_s)

    rad_deg = rad_arcsec / 3600.0
    zero_radius = rad_arcsec == 0.0
    if rad_deg >= 180.0:
        chord2_max = 5.0
        dec_pad = 360.0
    elif zero_radius:
        chord2_max = 1e-28
        dec_pad = 1e-12
    else:
        rad_rad = math.radians(rad_deg)
        half_chord = math.sin(0.5 * rad_rad)
        chord2_max = 4.0 * half_chord * half_chord
        dec_pad = rad_deg + 1e-12

    counts = _cone_crossmatch_counts(
        x1, y1, z1, dec1_v, x2, y2, z2, dec2_s, dec_pad, chord2_max
    )
    offsets = np.empty(counts.shape[0] + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    total = int(offsets[-1])

    out_idx1 = np.empty(total, dtype=np.int64)
    out_idx2 = np.empty(total, dtype=np.int64)
    out_sep = np.empty(total, dtype=np.float64)
    if total > 0:
        _cone_crossmatch_fill(
            x1, y1, z1, dec1_v, idx1_map,
            x2, y2, z2, dec2_s, idx2_sorted_map,
            dec_pad, chord2_max, zero_radius, offsets,
            out_idx1, out_idx2, out_sep,
        )
    return out_idx1, out_idx2, out_sep


# ===========================================================================
# 2. Multi-Scale Asymmetric Dip & Exocomet Scanner
# ===========================================================================


@njit(cache=True, fastmath=True, parallel=True)
def _asymmetric_dip_scan_core(
    time: np.ndarray,
    flux: np.ndarray,
    widths_days: np.ndarray,
    sigma: float,
    global_med: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute multi-scale local-continuum dip SNR, depth, and asymmetry matrices."""
    n = time.shape[0]
    nw = widths_days.shape[0]
    snr_mat = np.zeros((nw, n), dtype=np.float64)
    depth_mat = np.zeros((nw, n), dtype=np.float64)
    skew_mat = np.zeros((nw, n), dtype=np.float64)

    # Flag deep negative points so flanking continuum sums are uncontaminated by dips
    clean = np.empty(n, dtype=np.int8)
    for i in range(n):
        clean[i] = 1 if (flux[i] >= global_med - 3.5 * sigma) else 0

    # Prefix sums for O(1) range means
    pf_all = np.zeros(n + 1, dtype=np.float64)
    pf_clean = np.zeros(n + 1, dtype=np.float64)
    pc_clean = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        pf_all[i + 1] = pf_all[i] + flux[i]
        if clean[i] == 1:
            pf_clean[i + 1] = pf_clean[i] + flux[i]
            pc_clean[i + 1] = pc_clean[i] + 1
        else:
            pf_clean[i + 1] = pf_clean[i]
            pc_clean[i + 1] = pc_clean[i]

    inv_sig = 1.0 / max(sigma, 1e-12)

    for wi in prange(nw):
        w = widths_days[wi]
        hw = 0.5 * w
        flank_in = 0.75 * w
        flank_out = 2.75 * w

        in_l = 0
        in_r = 0
        fl_l0 = 0
        fl_l1 = 0
        fl_r0 = 0
        fl_r1 = 0

        for i in range(n):
            ti = time[i]
            while in_l < n and time[in_l] < ti - hw:
                in_l += 1
            while in_r < n and time[in_r] <= ti + hw:
                in_r += 1
            n_in = in_r - in_l
            if n_in < 3:
                continue

            while fl_l0 < n and time[fl_l0] < ti - flank_out:
                fl_l0 += 1
            while fl_l1 < n and time[fl_l1] < ti - flank_in:
                fl_l1 += 1
            while fl_r0 < n and time[fl_r0] <= ti + flank_in:
                fl_r0 += 1
            while fl_r1 < n and time[fl_r1] <= ti + flank_out:
                fl_r1 += 1

            c_flank = (pc_clean[fl_l1] - pc_clean[fl_l0]) + (pc_clean[fl_r1] - pc_clean[fl_r0])
            if c_flank >= 4:
                s_flank = (pf_clean[fl_l1] - pf_clean[fl_l0]) + (pf_clean[fl_r1] - pf_clean[fl_r0])
                base = s_flank / c_flank
            else:
                base = global_med

            sum_in = pf_all[in_r] - pf_all[in_l]
            mean_in = sum_in / n_in
            depth = base - mean_in
            if depth <= 0.0:
                continue
            snr = (depth * math.sqrt(float(n_in))) * inv_sig
            snr_mat[wi, i] = snr
            depth_mat[wi, i] = depth

            # Compute flux-deficit asymmetry only above 3-sigma to keep O(N) fast
            if snr >= 3.0:
                # Smooth flux over a small sub-window to locate the dip minimum
                # without single-cadence noise jitter on flat-bottom/Gaussian dips
                sm_half = max(1, min(6, n_in // 12))
                pk = in_l
                min_sm = 1e30
                for k in range(in_l, in_r):
                    s0 = k - sm_half if k - sm_half >= in_l else in_l
                    s1 = k + sm_half + 1 if k + sm_half + 1 <= in_r else in_r
                    sm_val = (pf_all[s1] - pf_all[s0]) / (s1 - s0)
                    if sm_val < min_sm:
                        min_sm = sm_val
                        pk = k
                # Expand to +/- 1.5*w around smoothed minimum to capture slow egress tail
                a_lo = in_l
                while a_lo > 0 and time[a_lo - 1] >= time[pk] - 1.5 * w:
                    a_lo -= 1
                a_hi = in_r
                while a_hi < n and time[a_hi] <= time[pk] + 1.5 * w:
                    a_hi += 1

                # Integrate only significant flux deficit (> 2*sigma) so wing noise cancels
                def_thresh = 2.0 * sigma
                area_ing = 0.0
                area_egr = 0.0
                for k in range(a_lo, a_hi):
                    def_k = base - flux[k]
                    if def_k <= def_thresh:
                        continue
                    if k == a_lo:
                        dt_k = time[k + 1] - time[k] if k + 1 < a_hi else 1.0
                    elif k == a_hi - 1:
                        dt_k = time[k] - time[k - 1]
                    else:
                        dt_k = 0.5 * (time[k + 1] - time[k - 1])
                    if dt_k <= 0.0:
                        dt_k = 1e-6
                    if k < pk:
                        area_ing += def_k * dt_k
                    elif k > pk:
                        area_egr += def_k * dt_k
                denom = area_ing + area_egr
                if denom > 0.0:
                    skew_mat[wi, i] = (area_egr - area_ing) / denom

    return snr_mat, depth_mat, skew_mat


def asymmetric_dip_scan(
    time: np.ndarray | Sequence[float],
    flux: np.ndarray | Sequence[float],
    widths_days: Sequence[float] = (0.05, 0.15, 0.4, 1.0),
    *,
    min_snr: float = 5.0,
    max_candidates: int = 20,
    is_magnitude: bool = False,
) -> dict[str, Any]:
    """Multi-scale Numba rolling dip and exocomet asymmetry scanner.

    Parameters
    ----------
    time, flux : 1D array-like
        Observation timestamps (days) and flux (or magnitude if
        ``is_magnitude=True``).
    widths_days : Sequence[float]
        Non-empty sequence of strictly positive window widths in days.
    min_snr : float
        Minimum dip SNR to report in ``candidates``.
    max_candidates : int
        Maximum number of non-overlapping candidate dips returned.
    is_magnitude : bool
        Set ``True`` when passing magnitudes (fainter = larger value) so dips
        are detected as fading events rather than brightenings.

    Returns
    -------
    dict
        Contains ``time``, ``widths_days``, ``snr_matrix``, ``depth_matrix``,
        ``skew_matrix``, ``max_snr`` (1D array of peak SNR across widths at
        each timestamp), ``sigma``, and ``candidates`` (non-overlapping events
        sorted by peak SNR descending, each reporting ``t_peak``, ``t_center``
        [alias of ``t_peak``], ``t_min``, ``snr``, ``depth``, ``peak_depth``,
        ``width_days``, ``asymmetry_skew`` in ``[-1, +1]``, where positive
        values indicate sharp ingress + slow egress tail, and ``index``).
    """
    t = np.asarray(time, dtype=np.float64)
    f = np.asarray(flux, dtype=np.float64)
    if t.ndim != 1 or f.ndim != 1 or t.shape != f.shape:
        raise ValueError("time and flux must be 1D arrays with the same shape.")

    w_arr = np.asarray(widths_days, dtype=np.float64)
    if w_arr.ndim != 1 or w_arr.size == 0 or not np.all(np.isfinite(w_arr)) or np.any(w_arr <= 0.0):
        raise ValueError("widths_days must be a non-empty 1D sequence of positive finite values.")
    w_arr = np.ascontiguousarray(w_arr, dtype=np.float64)

    if not math.isfinite(float(min_snr)):
        raise ValueError(f"min_snr must be finite, got {min_snr}")
    if int(max_candidates) < 0:
        raise ValueError(f"max_candidates must be non-negative, got {max_candidates}")

    ok = np.isfinite(t) & np.isfinite(f)
    t = t[ok]
    f = f[ok]
    if t.size < 10:
        return {
            "time": t,
            "widths_days": w_arr,
            "snr_matrix": np.zeros((w_arr.size, t.size), dtype=np.float64),
            "depth_matrix": np.zeros((w_arr.size, t.size), dtype=np.float64),
            "skew_matrix": np.zeros((w_arr.size, t.size), dtype=np.float64),
            "max_snr": np.zeros(t.size, dtype=np.float64),
            "sigma": np.nan,
            "candidates": [],
        }

    order = np.argsort(t, kind="mergesort")
    t = np.ascontiguousarray(t[order], dtype=np.float64)
    f = np.ascontiguousarray(f[order], dtype=np.float64)

    # Degenerate zero-baseline input (all timestamps identical): no temporal dip structure
    if float(t[-1] - t[0]) <= 0.0:
        return {
            "time": t,
            "widths_days": w_arr,
            "snr_matrix": np.zeros((w_arr.size, t.size), dtype=np.float64),
            "depth_matrix": np.zeros((w_arr.size, t.size), dtype=np.float64),
            "skew_matrix": np.zeros((w_arr.size, t.size), dtype=np.float64),
            "max_snr": np.zeros(t.size, dtype=np.float64),
            "sigma": np.nan,
            "candidates": [],
        }

    work_f = np.ascontiguousarray(-f if is_magnitude else f, dtype=np.float64)
    med = float(np.median(work_f))
    mad_glob = 1.4826 * float(np.median(np.abs(work_f - med)))
    mad_diff = 1.4826 * float(np.median(np.abs(np.diff(work_f)))) / math.sqrt(2.0)
    sigma = max(min(mad_glob, mad_diff) if mad_diff > 0 else mad_glob, 1e-12)

    snr_mat, depth_mat, skew_mat = _asymmetric_dip_scan_core(t, work_f, w_arr, sigma, med)
    best_wi = np.argmax(snr_mat, axis=0)
    max_snr = snr_mat[best_wi, np.arange(t.size)]

    # Greedy non-overlapping peak extraction
    candidates: list[dict[str, float | int]] = []
    work_snr = max_snr.copy()
    for _ in range(int(max_candidates)):
        idx = int(np.argmax(work_snr))
        peak_snr = float(work_snr[idx])
        if peak_snr < float(min_snr):
            break
        wi = int(best_wi[idx])
        w = float(w_arr[wi])
        t_c = float(t[idx])
        in_win = (t >= t_c - 0.75 * w) & (t <= t_c + 0.75 * w)
        in_indices = np.where(in_win)[0]
        pk_local = int(in_indices[int(np.argmin(work_f[in_indices]))]) if in_indices.size > 0 else idx
        candidates.append(
            {
                "t_peak": t_c,
                "t_center": t_c,
                "t_min": float(t[pk_local]),
                "snr": peak_snr,
                "depth": float(depth_mat[wi, idx]),
                "peak_depth": float(med - work_f[pk_local]),
                "width_days": w,
                "asymmetry_skew": float(skew_mat[wi, idx]),
                "index": idx,
            }
        )
        # Mask +/- 1.5 * width around detected dip
        work_snr[np.abs(t - t_c) <= 1.5 * w] = 0.0

    return {
        "time": t,
        "widths_days": w_arr,
        "snr_matrix": snr_mat,
        "depth_matrix": depth_mat,
        "skew_matrix": skew_mat,
        "max_snr": max_snr,
        "sigma": sigma,
        "candidates": candidates,
    }


# ===========================================================================
# 3. Parallel Floating-Mean Lomb-Scargle Periodogram
# ===========================================================================


@njit(cache=True, fastmath=True, parallel=True)
def _lomb_scargle_kernel(
    t: np.ndarray,
    y_centered: np.ndarray,
    w_norm: np.ndarray,
    yy: float,
    freqs: np.ndarray,
) -> np.ndarray:
    """Exact Zechmeister & Kurster (2009) floating-mean Lomb-Scargle power."""
    n = t.shape[0]
    nf = freqs.shape[0]
    power = np.zeros(nf, dtype=np.float64)
    two_pi = 2.0 * math.pi
    inv_yy = 1.0 / yy

    for fi in prange(nf):
        omega = two_pi * freqs[fi]
        c_sum = 0.0
        s_sum = 0.0
        cc_sum = 0.0
        cs_sum = 0.0
        yc_sum = 0.0
        ys_sum = 0.0
        for i in range(n):
            ang = omega * t[i]
            ci = math.cos(ang)
            si = math.sin(ang)
            wi = w_norm[i]
            wy = wi * y_centered[i]
            c_sum += wi * ci
            s_sum += wi * si
            cc_sum += wi * ci * ci
            cs_sum += wi * ci * si
            yc_sum += wy * ci
            ys_sum += wy * si

        ss_sum = 1.0 - cc_sum
        cc_hat = cc_sum - c_sum * c_sum
        ss_hat = ss_sum - s_sum * s_sum
        cs_hat = cs_sum - c_sum * s_sum
        det = cc_hat * ss_hat - cs_hat * cs_hat
        if det > 1e-18:
            p = (ss_hat * yc_sum * yc_sum + cc_hat * ys_sum * ys_sum - 2.0 * cs_hat * yc_sum * ys_sum) * (
                inv_yy / det
            )
            if p < 0.0:
                p = 0.0
            elif p > 1.0:
                p = 1.0
            power[fi] = p
    return power


def fast_lomb_scargle(
    time: np.ndarray | Sequence[float],
    flux: np.ndarray | Sequence[float],
    err: np.ndarray | Sequence[float] | None,
    freqs: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Numba-parallelized floating-mean Lomb-Scargle periodogram.

    Matches ``astropy.timeseries.LombScargle(time, flux, err, fit_mean=True,
    normalization="standard").power(freqs)`` to floating-point precision.
    Non-finite frequencies return ``NaN``.
    """
    t = np.asarray(time, dtype=np.float64)
    y = np.asarray(flux, dtype=np.float64)
    f = np.asarray(freqs, dtype=np.float64)
    if t.ndim != 1 or y.ndim != 1 or t.shape != y.shape:
        raise ValueError("time and flux must be 1D arrays with the same shape.")
    if f.ndim != 1:
        raise ValueError("freqs must be a 1D array.")
    if err is None:
        e = np.ones_like(t, dtype=np.float64)
    else:
        e = np.asarray(err, dtype=np.float64)
        if e.ndim != 1 or e.shape != t.shape:
            raise ValueError("err must be a 1D array matching time and flux.")

    finite_f = np.isfinite(f)
    out = np.full(f.shape[0], np.nan, dtype=np.float64)
    if f.size == 0:
        return out

    ok = np.isfinite(t) & np.isfinite(y) & np.isfinite(e) & (e > 0.0)
    t = np.ascontiguousarray(t[ok] - np.min(t[ok]), dtype=np.float64) if np.any(ok) else np.empty(0)
    y = y[ok]
    e = e[ok]
    if t.size < 3:
        out[finite_f] = 0.0
        return out

    w = 1.0 / (e * e)
    w_norm = np.ascontiguousarray(w / np.sum(w), dtype=np.float64)
    y_mean = float(np.sum(w_norm * y))
    y_c = np.ascontiguousarray(y - y_mean, dtype=np.float64)
    yy = float(np.sum(w_norm * y_c * y_c))
    if yy <= 0.0:
        out[finite_f] = 0.0
        return out

    if np.all(finite_f):
        return _lomb_scargle_kernel(t, y_c, w_norm, yy, np.ascontiguousarray(f, dtype=np.float64))

    if np.any(finite_f):
        f_valid = np.ascontiguousarray(f[finite_f], dtype=np.float64)
        out[finite_f] = _lomb_scargle_kernel(t, y_c, w_norm, yy, f_valid)
    return out


# ===========================================================================
# 4. Vectorized Paczynski PSPL Microlensing Grid Search + Analytical Refinement
# ===========================================================================


@njit(cache=True, fastmath=True)
def _eval_pspl_linear(
    t: np.ndarray,
    f: np.ndarray,
    w: np.ndarray,
    s_1: float,
    s_f: float,
    t0: float,
    tE: float,
    u0: float,
    allow_blend: bool,
) -> tuple[float, float, float]:
    """Solve optimal linear-flux (F_s, F_b) analytically and return (chi2, F_s, F_b)."""
    n = t.shape[0]
    inv_tE = 1.0 / tE
    u0_2 = u0 * u0
    s_a = 0.0
    s_aa = 0.0
    s_af = 0.0
    for i in range(n):
        tau = (t[i] - t0) * inv_tE
        u2 = u0_2 + tau * tau
        a_i = (u2 + 2.0) / math.sqrt(u2 * (u2 + 4.0))
        wi = w[i]
        wa = wi * a_i
        s_a += wa
        s_aa += wa * a_i
        s_af += wa * f[i]

    if allow_blend:
        det = s_aa * s_1 - s_a * s_a
        if det > 1e-18:
            fs = (s_1 * s_af - s_a * s_f) / det
            fb = (s_aa * s_f - s_a * s_af) / det
        else:
            fs = s_af / max(s_aa, 1e-18)
            fb = 0.0
        if fb < 0.0:
            fb = 0.0
            fs = s_af / max(s_aa, 1e-18)
    else:
        fb = 0.0
        fs = s_af / max(s_aa, 1e-18)

    if fs <= 0.0:
        return 1e30, 0.0, max(fb, 0.0)

    chi2 = 0.0
    for i in range(n):
        tau = (t[i] - t0) * inv_tE
        u2 = u0_2 + tau * tau
        a_i = (u2 + 2.0) / math.sqrt(u2 * (u2 + 4.0))
        res = f[i] - (fs * a_i + fb)
        chi2 += w[i] * res * res
    return chi2, fs, fb


@njit(cache=True, fastmath=True)
def _fit_single_pspl_numba(
    t: np.ndarray,
    f: np.ndarray,
    w: np.ndarray,
    t0_grid: np.ndarray,
    tE_grid: np.ndarray,
    u0_grid: np.ndarray,
    allow_blend: bool,
) -> tuple[float, float, float, float, float, float, float]:
    """Grid search over (t0, tE, u0) + iterative local pattern-search refinement."""
    n = t.shape[0]
    s_1 = 0.0
    s_f = 0.0
    for i in range(n):
        s_1 += w[i]
        s_f += w[i] * f[i]
    f_flat = s_f / max(s_1, 1e-18)
    chi2_flat = 0.0
    for i in range(n):
        df = f[i] - f_flat
        chi2_flat += w[i] * df * df

    best_chi2 = chi2_flat
    best_t0 = t0_grid[0]
    best_tE = tE_grid[0]
    best_u0 = u0_grid[0]
    # Flat-baseline null model has F_s = 0, F_b = f_flat (reconstructs constant flux cleanly)
    best_fs = 0.0
    best_fb = f_flat

    nt0 = t0_grid.shape[0]
    ntE = tE_grid.shape[0]
    nu0 = u0_grid.shape[0]

    # Exact constant light curve: no PSPL event can improve on chi2_flat == 0
    if chi2_flat <= 1e-18:
        return best_t0, best_tE, best_u0, best_fs, best_fb, best_chi2, chi2_flat

    for i0 in range(nt0):
        t0 = t0_grid[i0]
        for iE in range(ntE):
            tE = tE_grid[iE]
            if tE <= 0.0:
                continue
            for iu in range(nu0):
                u0 = u0_grid[iu]
                if u0 <= 0.0:
                    continue
                c2, fs, fb = _eval_pspl_linear(t, f, w, s_1, s_f, t0, tE, u0, allow_blend)
                if c2 < best_chi2:
                    best_chi2 = c2
                    best_t0 = t0
                    best_tE = tE
                    best_u0 = u0
                    best_fs = fs
                    best_fb = fb

    # Coordinate refinement around winning grid point
    dt0 = (t0_grid[1] - t0_grid[0]) if nt0 > 1 else max(1.0, 0.1 * best_tE)
    dtE = (tE_grid[1] - tE_grid[0]) if ntE > 1 else max(0.5, 0.1 * best_tE)
    du0 = (u0_grid[1] - u0_grid[0]) if nu0 > 1 else max(0.05, 0.1 * best_u0)
    step_t0 = abs(dt0) * 0.5
    step_tE = max(abs(dtE) * 0.5, 0.05 * best_tE)
    step_u0 = max(abs(du0) * 0.5, 0.05 * best_u0)

    for _ in range(18):
        improved = False
        # Refine t0
        for sgn in (-1.0, 1.0):
            cand = best_t0 + sgn * step_t0
            c2, fs, fb = _eval_pspl_linear(t, f, w, s_1, s_f, cand, best_tE, best_u0, allow_blend)
            if c2 < best_chi2:
                best_chi2, best_t0, best_fs, best_fb = c2, cand, fs, fb
                improved = True
        # Refine tE
        for sgn in (-1.0, 1.0):
            cand = best_tE + sgn * step_tE
            if cand > 0.2:
                c2, fs, fb = _eval_pspl_linear(t, f, w, s_1, s_f, best_t0, cand, best_u0, allow_blend)
                if c2 < best_chi2:
                    best_chi2, best_tE, best_fs, best_fb = c2, cand, fs, fb
                    improved = True
        # Refine u0
        for sgn in (-1.0, 1.0):
            cand = best_u0 + sgn * step_u0
            if 1e-4 < cand < 5.0:
                c2, fs, fb = _eval_pspl_linear(t, f, w, s_1, s_f, best_t0, best_tE, cand, allow_blend)
                if c2 < best_chi2:
                    best_chi2, best_u0, best_fs, best_fb = c2, cand, fs, fb
                    improved = True
        if not improved:
            step_t0 *= 0.5
            step_tE *= 0.5
            step_u0 *= 0.5
            if step_t0 < 1e-4 and step_tE < 1e-4 and step_u0 < 1e-5:
                break

    return best_t0, best_tE, best_u0, best_fs, best_fb, best_chi2, chi2_flat


@njit(cache=True, fastmath=True, parallel=True)
def _batch_pspl_fit_2d(
    times_2d: np.ndarray,
    flux_2d: np.ndarray,
    weights_2d: np.ndarray,
    lengths: np.ndarray,
    t0_grid: np.ndarray,
    tE_grid: np.ndarray,
    u0_grid: np.ndarray,
    allow_blend: bool,
) -> np.ndarray:
    n_curves = times_2d.shape[0]
    out = np.empty((n_curves, 7), dtype=np.float64)
    for k in prange(n_curves):
        m = lengths[k]
        if m < 5:
            out[k, :] = np.nan
            continue
        t_k = times_2d[k, :m]
        f_k = flux_2d[k, :m]
        w_k = weights_2d[k, :m]
        res = _fit_single_pspl_numba(t_k, f_k, w_k, t0_grid, tE_grid, u0_grid, allow_blend)
        out[k, 0] = res[0]
        out[k, 1] = res[1]
        out[k, 2] = res[2]
        out[k, 3] = res[3]
        out[k, 4] = res[4]
        out[k, 5] = res[5]
        out[k, 6] = res[6]
    return out


def batch_pspl_fit(
    times: np.ndarray | Sequence[np.ndarray],
    mags: np.ndarray | Sequence[np.ndarray],
    errs: np.ndarray | Sequence[np.ndarray],
    t0_grid: np.ndarray | Sequence[float],
    tE_grid: np.ndarray | Sequence[float],
    *,
    u0_grid: np.ndarray | Sequence[float] | None = None,
    allow_blend: bool = True,
) -> dict[str, Any]:
    """Numba-accelerated Paczynski PSPL microlensing grid search + analytical flux-ratio refinement.

    Accepts either a single light curve (1D arrays) or a batch of light curves
    (2D arrays or lists of 1D arrays). Solves linear source/blend fluxes
    ``(F_s, F_b)`` in exact closed form at every ``(t0, tE, u0)`` point and
    polishes the optimum with coordinate refinement.
    """
    t0_g = np.asarray(t0_grid, dtype=np.float64)
    tE_g = np.asarray(tE_grid, dtype=np.float64)
    if u0_grid is None:
        u0_g = np.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5], dtype=np.float64)
    else:
        u0_g = np.asarray(u0_grid, dtype=np.float64)

    if t0_g.ndim != 1 or t0_g.size == 0 or not np.all(np.isfinite(t0_g)):
        raise ValueError("t0_grid must be a non-empty 1D sequence of finite values.")
    if tE_g.ndim != 1 or tE_g.size == 0 or not np.all(np.isfinite(tE_g)) or np.any(tE_g <= 0.0):
        raise ValueError("tE_grid must be a non-empty 1D sequence of strictly positive finite values.")
    if u0_g.ndim != 1 or u0_g.size == 0 or not np.all(np.isfinite(u0_g)) or np.any(u0_g <= 0.0):
        raise ValueError("u0_grid must be a non-empty 1D sequence of strictly positive finite values.")

    t0_g = np.ascontiguousarray(t0_g, dtype=np.float64)
    tE_g = np.ascontiguousarray(tE_g, dtype=np.float64)
    u0_g = np.ascontiguousarray(u0_g, dtype=np.float64)

    # Detect single 1D curve vs batch
    is_single = isinstance(times, np.ndarray) and times.ndim == 1
    if not is_single and not isinstance(times, np.ndarray):
        first = times[0] if len(times) > 0 else 0.0
        if np.ndim(first) == 0:
            is_single = True

    if is_single:
        curves_t = [np.asarray(times, dtype=np.float64)]
        curves_m = [np.asarray(mags, dtype=np.float64)]
        curves_e = [np.asarray(errs, dtype=np.float64)]
    elif isinstance(times, np.ndarray) and times.ndim == 2:
        curves_t = [times[i] for i in range(times.shape[0])]
        curves_m = [mags[i] for i in range(mags.shape[0])]
        curves_e = [errs[i] for i in range(errs.shape[0])]
    else:
        curves_t = [np.asarray(a, dtype=np.float64) for a in times]
        curves_m = [np.asarray(a, dtype=np.float64) for a in mags]
        curves_e = [np.asarray(a, dtype=np.float64) for a in errs]

    if len(curves_t) != len(curves_m) or len(curves_t) != len(curves_e):
        raise ValueError("times, mags, and errs must contain the same number of light curves.")

    n_curves = len(curves_t)
    cleaned_t: list[np.ndarray] = []
    cleaned_f: list[np.ndarray] = []
    cleaned_w: list[np.ndarray] = []
    m_refs = np.empty(n_curves, dtype=np.float64)
    max_len = 0
    ln10_04 = 0.4 * math.log(10.0)

    for k in range(n_curves):
        tk = curves_t[k]
        mk = curves_m[k]
        ek = curves_e[k]
        if tk.ndim != 1 or mk.ndim != 1 or ek.ndim != 1 or not (tk.shape == mk.shape == ek.shape):
            raise ValueError(
                f"Light curve {k} arrays must be 1D with matching lengths "
                f"(got {tk.shape}, {mk.shape}, {ek.shape})."
            )
        ok = np.isfinite(tk) & np.isfinite(mk) & np.isfinite(ek) & (ek > 0.0)
        tk, mk, ek = tk[ok], mk[ok], ek[ok]
        if tk.size == 0:
            cleaned_t.append(np.empty(0, dtype=np.float64))
            cleaned_f.append(np.empty(0, dtype=np.float64))
            cleaned_w.append(np.empty(0, dtype=np.float64))
            m_refs[k] = np.nan
            continue
        m_ref = float(np.median(mk))
        m_refs[k] = m_ref
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            fk = np.power(10.0, -0.4 * (mk - m_ref))
            sig_f = np.maximum(ln10_04 * fk * ek, 1e-6)
            wk = 1.0 / (sig_f * sig_f)
        if not (np.all(np.isfinite(fk)) and np.all(np.isfinite(wk)) and np.all(wk > 0.0)):
            raise ValueError(
                f"Light curve {k} magnitude excursion overflows float64 flux/weight conversion."
            )
        cleaned_t.append(tk)
        cleaned_f.append(fk)
        cleaned_w.append(wk)
        if tk.size > max_len:
            max_len = tk.size

    times_2d = np.zeros((n_curves, max(max_len, 1)), dtype=np.float64)
    flux_2d = np.zeros((n_curves, max(max_len, 1)), dtype=np.float64)
    weights_2d = np.zeros((n_curves, max(max_len, 1)), dtype=np.float64)
    lengths = np.zeros(n_curves, dtype=np.int64)
    for k in range(n_curves):
        mk_len = cleaned_t[k].size
        lengths[k] = mk_len
        if mk_len > 0:
            times_2d[k, :mk_len] = cleaned_t[k]
            flux_2d[k, :mk_len] = cleaned_f[k]
            weights_2d[k, :mk_len] = cleaned_w[k]

    raw = _batch_pspl_fit_2d(
        times_2d, flux_2d, weights_2d, lengths, t0_g, tE_g, u0_g, allow_blend
    )
    t0_out = raw[:, 0]
    tE_out = raw[:, 1]
    u0_out = raw[:, 2]
    fs_lin = raw[:, 3]
    fb_lin = raw[:, 4]
    chi2_out = raw[:, 5]
    chi2_flat_out = raw[:, 6]
    tot_f = np.maximum(fs_lin + fb_lin, 1e-30)
    blend_frac = fs_lin / tot_f
    m0_out = m_refs - 2.5 * np.log10(tot_f)
    dchi2_out = chi2_flat_out - chi2_out

    if is_single:
        return {
            "t0": float(t0_out[0]),
            "tE": float(tE_out[0]),
            "u0": float(u0_out[0]),
            "f_s": float(blend_frac[0]),
            "m0": float(m0_out[0]),
            "chi2": float(chi2_out[0]),
            "chi2_flat": float(chi2_flat_out[0]),
            "delta_chi2": float(dchi2_out[0]),
            "n_obs": int(lengths[0]),
        }

    return {
        "t0": t0_out,
        "tE": tE_out,
        "u0": u0_out,
        "f_s": blend_frac,
        "m0": m0_out,
        "chi2": chi2_out,
        "chi2_flat": chi2_flat_out,
        "delta_chi2": dchi2_out,
        "n_obs": lengths,
    }


# ===========================================================================
# 5. 3D Axisymmetric Milky Way RK4 Orbit Integrator & Encounter Null Test
# ===========================================================================


def _validate_mw_params(params: tuple[float, ...]) -> tuple[float, ...]:
    if len(params) != 7:
        raise ValueError(f"Milky Way potential params must have 7 elements, got {len(params)}.")
    vals = tuple(float(v) for v in params)
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("Milky Way potential params must all be finite.")
    if vals[0] < 0.0 or vals[2] < 0.0 or vals[5] < 0.0:
        raise ValueError("Milky Way potential masses must be non-negative.")
    if vals[1] <= 0.0 or vals[3] <= 0.0 or vals[4] <= 0.0 or vals[6] <= 0.0:
        raise ValueError("Milky Way potential scale radii must be strictly positive.")
    return vals


@njit(cache=True)
def _mw_acc_and_phi(
    x: float,
    y: float,
    z: float,
    m_bul: float,
    a_bul: float,
    m_dsk: float,
    a_dsk: float,
    b_dsk: float,
    m_hal: float,
    r_hal: float,
) -> tuple[float, float, float, float]:
    """Return (phi [km^2/s^2], ax, ay, az [km^2/s^2/kpc]) in axisymmetric MW potential."""
    R2 = x * x + y * y
    r2 = R2 + z * z
    r = math.sqrt(r2 + 1e-24)
    G = G_KPC_KMS2_MSUN

    # 1. Hernquist bulge
    r_ab = r + a_bul
    phi_b = -G * m_bul / r_ab
    fac_b = -G * m_bul / (r * r_ab * r_ab)

    # 2. Miyamoto-Nagai disk
    zb = math.sqrt(z * z + b_dsk * b_dsk)
    B = a_dsk + zb
    D2 = R2 + B * B
    D = math.sqrt(D2)
    phi_d = -G * m_dsk / D
    fac_d_xy = -G * m_dsk / (D2 * D)
    fac_d_z = fac_d_xy * (B / zb)

    # 3. Spherical NFW halo (use exact Taylor series for u < 1e-4 to avoid cancellation)
    u_h = r / r_hal
    if u_h < 1e-4:
        phi_h = -(G * m_hal / r_hal) * (
            1.0 - 0.5 * u_h + (u_h * u_h) / 3.0 - 0.25 * u_h * u_h * u_h + 0.2 * u_h * u_h * u_h * u_h
        )
        dphi_dr_h = (G * m_hal / (r_hal * r_hal)) * (
            0.5 - (2.0 / 3.0) * u_h + 0.75 * u_h * u_h - 0.8 * u_h * u_h * u_h + (5.0 / 6.0) * u_h * u_h * u_h * u_h
        )
    else:
        ln_term = math.log1p(u_h)
        phi_h = -G * m_hal * ln_term / r
        dphi_dr_h = G * m_hal * (ln_term / (r2 + 1e-24) - 1.0 / (r * (r + r_hal)))
    fac_h = -dphi_dr_h / r

    phi = phi_b + phi_d + phi_h
    fac_xy = fac_b + fac_d_xy + fac_h
    fac_z = fac_b + fac_d_z + fac_h
    return phi, fac_xy * x, fac_xy * y, fac_z * z


def mw_potential_and_acc(
    pos_kpc: np.ndarray | Sequence[float],
    params: tuple[float, ...] = DEFAULT_MW_PARAMS,
) -> tuple[float, np.ndarray]:
    """Evaluate Milky Way potential [km^2/s^2] and acceleration [km^2/s^2/kpc]."""
    p = np.asarray(pos_kpc, dtype=np.float64)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError("pos_kpc must be a finite 3-element vector.")
    par = _validate_mw_params(params)
    phi, ax, ay, az = _mw_acc_and_phi(
        float(p[0]), float(p[1]), float(p[2]),
        par[0], par[1], par[2], par[3], par[4], par[5], par[6],
    )
    return float(phi), np.array([ax, ay, az], dtype=np.float64)


def mw_energy_and_lz(
    pos_kpc: np.ndarray,
    vel_kms: np.ndarray,
    params: tuple[float, ...] = DEFAULT_MW_PARAMS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute specific total energy E [km^2/s^2] and z-angular momentum Lz [kpc km/s]."""
    par = _validate_mw_params(params)
    pos_in = np.asarray(pos_kpc, dtype=np.float64)
    vel_in = np.asarray(vel_kms, dtype=np.float64)
    if pos_in.shape != vel_in.shape or pos_in.ndim not in (1, 2) or pos_in.shape[-1] != 3:
        raise ValueError("pos_kpc and vel_kms must have matching shape (3,) or (N, 3).")
    if not (np.all(np.isfinite(pos_in)) and np.all(np.isfinite(vel_in))):
        raise ValueError("pos_kpc and vel_kms must contain finite values.")
    pos = np.atleast_2d(pos_in)
    vel = np.atleast_2d(vel_in)
    n = pos.shape[0]
    energy = np.empty(n, dtype=np.float64)
    lz = np.empty(n, dtype=np.float64)
    for i in range(n):
        phi, _, _, _ = _mw_acc_and_phi(
            pos[i, 0], pos[i, 1], pos[i, 2],
            par[0], par[1], par[2], par[3], par[4], par[5], par[6],
        )
        v2 = vel[i, 0] ** 2 + vel[i, 1] ** 2 + vel[i, 2] ** 2
        energy[i] = 0.5 * v2 + phi
        lz[i] = pos[i, 0] * vel[i, 1] - pos[i, 1] * vel[i, 0]
    if pos_in.ndim == 1:
        return float(energy[0]), float(lz[0])  # type: ignore[return-value]
    return energy, lz


@njit(cache=True)
def _rk4_step_mw(
    x: float, y: float, z: float,
    vx: float, vy: float, vz: float,
    dt_myr: float,
    m_bul: float, a_bul: float,
    m_dsk: float, a_dsk: float, b_dsk: float,
    m_hal: float, r_hal: float,
) -> tuple[float, float, float, float, float, float]:
    c = KMS_TO_KPC_PER_MYR
    dt = dt_myr
    hdt = 0.5 * dt

    # k1
    _, ax1, ay1, az1 = _mw_acc_and_phi(x, y, z, m_bul, a_bul, m_dsk, a_dsk, b_dsk, m_hal, r_hal)
    k1x, k1y, k1z = vx * c, vy * c, vz * c
    k1vx, k1vy, k1vz = ax1 * c, ay1 * c, az1 * c

    # k2
    x2, y2, z2 = x + hdt * k1x, y + hdt * k1y, z + hdt * k1z
    vx2, vy2, vz2 = vx + hdt * k1vx, vy + hdt * k1vy, vz + hdt * k1vz
    _, ax2, ay2, az2 = _mw_acc_and_phi(x2, y2, z2, m_bul, a_bul, m_dsk, a_dsk, b_dsk, m_hal, r_hal)
    k2x, k2y, k2z = vx2 * c, vy2 * c, vz2 * c
    k2vx, k2vy, k2vz = ax2 * c, ay2 * c, az2 * c

    # k3
    x3, y3, z3 = x + hdt * k2x, y + hdt * k2y, z + hdt * k2z
    vx3, vy3, vz3 = vx + hdt * k2vx, vy + hdt * k2vy, vz + hdt * k2vz
    _, ax3, ay3, az3 = _mw_acc_and_phi(x3, y3, z3, m_bul, a_bul, m_dsk, a_dsk, b_dsk, m_hal, r_hal)
    k3x, k3y, k3z = vx3 * c, vy3 * c, vz3 * c
    k3vx, k3vy, k3vz = ax3 * c, ay3 * c, az3 * c

    # k4
    x4, y4, z4 = x + dt * k3x, y + dt * k3y, z + dt * k3z
    vx4, vy4, vz4 = vx + dt * k3vx, vy + dt * k3vy, vz + dt * k3vz
    _, ax4, ay4, az4 = _mw_acc_and_phi(x4, y4, z4, m_bul, a_bul, m_dsk, a_dsk, b_dsk, m_hal, r_hal)
    k4x, k4y, k4z = vx4 * c, vy4 * c, vz4 * c
    k4vx, k4vy, k4vz = ax4 * c, ay4 * c, az4 * c

    sixth = dt / 6.0
    return (
        x + sixth * (k1x + 2.0 * k2x + 2.0 * k3x + k4x),
        y + sixth * (k1y + 2.0 * k2y + 2.0 * k3y + k4y),
        z + sixth * (k1z + 2.0 * k2z + 2.0 * k3z + k4z),
        vx + sixth * (k1vx + 2.0 * k2vx + 2.0 * k3vx + k4vx),
        vy + sixth * (k1vy + 2.0 * k2vy + 2.0 * k3vy + k4vy),
        vz + sixth * (k1vz + 2.0 * k2vz + 2.0 * k3vz + k4vz),
    )


@njit(cache=True)
def _integrate_mw_orbit_single(
    x0: np.ndarray,
    v0: np.ndarray,
    dt_myr: float,
    n_steps: int,
    m_bul: float, a_bul: float,
    m_dsk: float, a_dsk: float, b_dsk: float,
    m_hal: float, r_hal: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times = np.empty(n_steps + 1, dtype=np.float64)
    pos = np.empty((n_steps + 1, 3), dtype=np.float64)
    vel = np.empty((n_steps + 1, 3), dtype=np.float64)

    x, y, z = x0[0], x0[1], x0[2]
    vx, vy, vz = v0[0], v0[1], v0[2]
    times[0] = 0.0
    pos[0, 0], pos[0, 1], pos[0, 2] = x, y, z
    vel[0, 0], vel[0, 1], vel[0, 2] = vx, vy, vz

    for s in range(1, n_steps + 1):
        x, y, z, vx, vy, vz = _rk4_step_mw(
            x, y, z, vx, vy, vz, dt_myr,
            m_bul, a_bul, m_dsk, a_dsk, b_dsk, m_hal, r_hal,
        )
        times[s] = s * dt_myr
        pos[s, 0], pos[s, 1], pos[s, 2] = x, y, z
        vel[s, 0], vel[s, 1], vel[s, 2] = vx, vy, vz

    return times, pos, vel


def integrate_mw_orbit_3d(
    x0: np.ndarray | Sequence[float],
    v0: np.ndarray | Sequence[float],
    dt_myr: float = -0.1,
    n_steps: int = 1000,
    *,
    params: tuple[float, ...] = DEFAULT_MW_PARAMS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate a 3D orbit in the axisymmetric Milky Way potential using RK4.

    Parameters
    ----------
    x0 : array-like of shape (3,)
        Initial Galactocentric Cartesian position ``(x, y, z)`` in kpc.
    v0 : array-like of shape (3,)
        Initial Galactocentric Cartesian velocity ``(vx, vy, vz)`` in km/s.
    dt_myr : float
        Time step in Myr (negative integrates backward in time; positive
        integrates forward).
    n_steps : int
        Number of RK4 integration steps.

    Returns
    -------
    times_myr, positions_kpc, velocities_kms : tuple[np.ndarray, np.ndarray, np.ndarray]
        Arrays of shape ``(n_steps + 1,)``, ``(n_steps + 1, 3)``, and ``(n_steps + 1, 3)``.
    """
    x0_a = np.ascontiguousarray(x0, dtype=np.float64)
    v0_a = np.ascontiguousarray(v0, dtype=np.float64)
    if x0_a.shape != (3,) or v0_a.shape != (3,):
        raise ValueError("x0 and v0 must be 3-element vectors.")
    if not (np.all(np.isfinite(x0_a)) and np.all(np.isfinite(v0_a))):
        raise ValueError("x0 and v0 must contain finite values.")
    dt_f = float(dt_myr)
    if not math.isfinite(dt_f):
        raise ValueError(f"dt_myr must be finite, got {dt_myr}")
    if int(n_steps) < 1:
        raise ValueError("n_steps must be >= 1.")
    par = _validate_mw_params(params)
    return _integrate_mw_orbit_single(
        x0_a, v0_a, dt_f, int(n_steps),
        par[0], par[1], par[2], par[3], par[4], par[5], par[6],
    )


@njit(cache=True, parallel=True)
def _mc_encounter_null_kernel(
    ref_pos: np.ndarray,
    x2_0: np.ndarray,
    v2_samples: np.ndarray,
    dt_myr: float,
    n_steps: int,
    start_step: int,
    m_bul: float, a_bul: float,
    m_dsk: float, a_dsk: float, b_dsk: float,
    m_hal: float, r_hal: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate n_mc velocity-scrambled orbits and record min 3D distance to ref_pos."""
    n_mc = v2_samples.shape[0]
    d_mins = np.empty(n_mc, dtype=np.float64)
    step_mins = np.empty(n_mc, dtype=np.int64)
    for k in prange(n_mc):
        x, y, z = x2_0[0], x2_0[1], x2_0[2]
        vx, vy, vz = v2_samples[k, 0], v2_samples[k, 1], v2_samples[k, 2]
        best_d2 = 1e308
        best_s = start_step
        if start_step == 0:
            dx = x - ref_pos[0, 0]
            dy = y - ref_pos[0, 1]
            dz = z - ref_pos[0, 2]
            best_d2 = dx * dx + dy * dy + dz * dz
            best_s = 0
        for s in range(1, n_steps + 1):
            x, y, z, vx, vy, vz = _rk4_step_mw(
                x, y, z, vx, vy, vz, dt_myr,
                m_bul, a_bul, m_dsk, a_dsk, b_dsk, m_hal, r_hal,
            )
            if s >= start_step:
                dx = x - ref_pos[s, 0]
                dy = y - ref_pos[s, 1]
                dz = z - ref_pos[s, 2]
                d2 = dx * dx + dy * dy + dz * dz
                if d2 < best_d2:
                    best_d2 = d2
                    best_s = s
        d_mins[k] = math.sqrt(best_d2)
        step_mins[k] = best_s
    return d_mins, step_mins


@njit(cache=True, parallel=True)
def _mc_encounter_both_kernel(
    x1_0: np.ndarray,
    v1_samples: np.ndarray,
    x2_0: np.ndarray,
    v2_samples: np.ndarray,
    dt_myr: float,
    n_steps: int,
    start_step: int,
    m_bul: float, a_bul: float,
    m_dsk: float, a_dsk: float, b_dsk: float,
    m_hal: float, r_hal: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate n_mc velocity-scrambled orbit pairs in parallel and record min 3D distance."""
    n_mc = v1_samples.shape[0]
    d_mins = np.empty(n_mc, dtype=np.float64)
    step_mins = np.empty(n_mc, dtype=np.int64)
    for k in prange(n_mc):
        x1, y1, z1 = x1_0[0], x1_0[1], x1_0[2]
        vx1, vy1, vz1 = v1_samples[k, 0], v1_samples[k, 1], v1_samples[k, 2]
        x2, y2, z2 = x2_0[0], x2_0[1], x2_0[2]
        vx2, vy2, vz2 = v2_samples[k, 0], v2_samples[k, 1], v2_samples[k, 2]
        best_d2 = 1e308
        best_s = start_step
        if start_step == 0:
            dx = x2 - x1
            dy = y2 - y1
            dz = z2 - z1
            best_d2 = dx * dx + dy * dy + dz * dz
            best_s = 0
        for s in range(1, n_steps + 1):
            x1, y1, z1, vx1, vy1, vz1 = _rk4_step_mw(
                x1, y1, z1, vx1, vy1, vz1, dt_myr,
                m_bul, a_bul, m_dsk, a_dsk, b_dsk, m_hal, r_hal,
            )
            x2, y2, z2, vx2, vy2, vz2 = _rk4_step_mw(
                x2, y2, z2, vx2, vy2, vz2, dt_myr,
                m_bul, a_bul, m_dsk, a_dsk, b_dsk, m_hal, r_hal,
            )
            if s >= start_step:
                dx = x2 - x1
                dy = y2 - y1
                dz = z2 - z1
                d2 = dx * dx + dy * dy + dz * dz
                if d2 < best_d2:
                    best_d2 = d2
                    best_s = s
        d_mins[k] = math.sqrt(best_d2)
        step_mins[k] = best_s
    return d_mins, step_mins


def _local_circular_velocity(
    x_a: np.ndarray,
    rot_sign: float,
    par: tuple[float, ...],
) -> np.ndarray:
    """Return local Galactic circular velocity vector at ``x_a`` for ``rot_sign``."""
    R = float(math.hypot(x_a[0], x_a[1]))
    if R > 1e-6:
        _, acc_r = mw_potential_and_acc(np.array([R, 0.0, 0.0]), params=par)
        v_circ = math.sqrt(max(0.0, -R * float(acc_r[0])))
        return np.array(
            [rot_sign * v_circ * (x_a[1] / R), -rot_sign * v_circ * (x_a[0] / R), 0.0],
            dtype=np.float64,
        )
    return np.zeros(3, dtype=np.float64)


def _sample_isotropic_velocities(
    x_a: np.ndarray,
    v_a: np.ndarray,
    rot_sign: float,
    n_mc_i: int,
    rng: np.random.Generator,
    par: tuple[float, ...],
) -> np.ndarray:
    """Preserve Galactic co-rotation at ``x_a`` and isotropically scramble peculiar velocity."""
    v_rot = _local_circular_velocity(x_a, rot_sign, par)
    v_pec = v_a - v_rot
    pec_speed = float(np.linalg.norm(v_pec))
    dirs = rng.normal(size=(n_mc_i, 3))
    if pec_speed == 0.0:
        return np.ascontiguousarray(np.broadcast_to(v_rot, (n_mc_i, 3)).copy(), dtype=np.float64)
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    return np.ascontiguousarray(
        v_rot[None, :] + (dirs / np.maximum(norms, 1e-12)) * pec_speed,
        dtype=np.float64,
    )


def mc_encounter_pvalue(
    x1: np.ndarray | Sequence[float],
    v1: np.ndarray | Sequence[float],
    x2: np.ndarray | Sequence[float],
    v2: np.ndarray | Sequence[float],
    *,
    dt_myr: float = -0.1,
    n_steps: int = 1000,
    n_mc: int = 2000,
    t_min_myr: float = 0.0,
    scramble: str = "both",
    velocity_pool: np.ndarray | None = None,
    seed: int = 42,
    params: tuple[float, ...] = DEFAULT_MW_PARAMS,
) -> dict[str, Any]:
    """Fast parallel Monte Carlo velocity-scrambled closest-approach null test.

    Integrates both objects backward in the 3D Milky Way potential using exact
    IEEE-754 RK4 arithmetic to measure the observed closest approach
    ``d_min_obs_kpc``, then compares it against ``n_mc`` velocity-scrambled
    null orbits integrated in parallel with the identical kernel.

    Parameters
    ----------
    scramble : {"both", "second", "first"}
        Controls which object velocities are randomized in the Monte Carlo null:

        * ``"both"`` (default): Scrambles both ``v1`` and ``v2`` (preserving
          each object's peculiar speed relative to local Galactic rotation, or
          drawing both independently from ``velocity_pool``). Symmetric under
          swapping ``(x1, v1)`` and ``(x2, v2)``, preventing order-dependent
          p-value flips when comparing objects with very different peculiar
          speeds (such as a runaway star and an open cluster).
        * ``"second"``: Holds object 1 fixed on its observed orbit and scrambles
          only ``v2`` (legacy one-sided test).
        * ``"first"``: Holds object 2 fixed on its observed orbit and scrambles
          only ``v1``.
    t_min_myr : float
        When ``t_min_myr == 0.0`` (default), all null orbits start at the same
        present-day positions and share an upper bound ``d_min <= ||x1 - x2||``
        at ``t = 0``. Set ``t_min_myr > 0.0`` (for example ``0.5`` Myr) to
        exclude the present-day boundary and test strictly past encounters.
    """
    if isinstance(n_mc, bool) or int(n_mc) < 1:
        raise ValueError(f"n_mc must be >= 1, got {n_mc}")
    n_mc_i = int(n_mc)

    if not isinstance(scramble, str):
        raise ValueError(f"scramble must be 'both', 'second', or 'first', got {scramble!r}")
    scr = scramble.strip().lower()
    if scr not in {"both", "second", "first"}:
        raise ValueError(f"scramble must be 'both', 'second', or 'first', got {scramble!r}")

    dt_f = float(dt_myr)
    if not math.isfinite(dt_f) or dt_f == 0.0:
        raise ValueError(f"dt_myr must be finite and non-zero, got {dt_myr}")
    dt_back = -abs(dt_f)

    t_min_f = float(t_min_myr)
    if not math.isfinite(t_min_f) or t_min_f < 0.0:
        raise ValueError(f"t_min_myr must be finite and >= 0, got {t_min_myr}")

    n_steps_i = int(n_steps)
    if n_steps_i < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    start_step = 0 if t_min_f == 0.0 else int(math.ceil(t_min_f / abs(dt_back)))
    if start_step > n_steps_i:
        raise ValueError(
            f"t_min_myr={t_min_f} Myr exceeds integration span {n_steps_i * abs(dt_back):.3f} Myr."
        )

    par = _validate_mw_params(params)

    x1_a = np.ascontiguousarray(x1, dtype=np.float64)
    v1_a = np.ascontiguousarray(v1, dtype=np.float64)
    x2_a = np.ascontiguousarray(x2, dtype=np.float64)
    v2_a = np.ascontiguousarray(v2, dtype=np.float64)
    for name, arr in (("x1", x1_a), ("v1", v1_a), ("x2", x2_a), ("v2", v2_a)):
        if arr.shape != (3,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be a finite 3-element vector.")

    if velocity_pool is not None:
        pool = np.asarray(velocity_pool, dtype=np.float64)
        if pool.ndim != 2 or pool.shape[1] != 3 or pool.shape[0] < 1:
            raise ValueError("velocity_pool must be a non-empty array of shape (M, 3).")
        if not np.all(np.isfinite(pool)):
            raise ValueError("velocity_pool must contain finite values.")
    else:
        pool = None

    lz1 = float(x1_a[0] * v1_a[1] - x1_a[1] * v1_a[0])
    lz2 = float(x2_a[0] * v2_a[1] - x2_a[1] * v2_a[0])
    rng = np.random.default_rng(seed)

    if scr == "both":
        # Evaluate observed orbit through the identical pair kernel as null draws (zero ULP drift)
        obs_d_arr, obs_step_arr = _mc_encounter_both_kernel(
            x1_a,
            np.ascontiguousarray(v1_a[None, :], dtype=np.float64),
            x2_a,
            np.ascontiguousarray(v2_a[None, :], dtype=np.float64),
            dt_back, n_steps_i, start_step,
            par[0], par[1], par[2], par[3], par[4], par[5], par[6],
        )
        d_min_obs = float(obs_d_arr[0])
        t_min_obs = float(int(obs_step_arr[0]) * dt_back)

        if pool is not None:
            pick1 = rng.integers(0, pool.shape[0], size=n_mc_i)
            pick2 = rng.integers(0, pool.shape[0], size=n_mc_i)
            v1_samples = np.ascontiguousarray(pool[pick1], dtype=np.float64)
            v2_samples = np.ascontiguousarray(pool[pick2], dtype=np.float64)
        else:
            # Symmetric rotation-sense detection invariant under swapping (x1, v1) <-> (x2, v2)
            rot_sign = 1.0 if (lz1 + lz2) <= 0.0 else -1.0
            v1_samples = _sample_isotropic_velocities(x1_a, v1_a, rot_sign, n_mc_i, rng, par)
            v2_samples = _sample_isotropic_velocities(x2_a, v2_a, rot_sign, n_mc_i, rng, par)

        null_d_mins, _ = _mc_encounter_both_kernel(
            x1_a, v1_samples, x2_a, v2_samples,
            dt_back, n_steps_i, start_step,
            par[0], par[1], par[2], par[3], par[4], par[5], par[6],
        )
    elif scr == "second":
        t1, pos1, _ = _integrate_mw_orbit_single(
            x1_a, v1_a, dt_back, n_steps_i,
            par[0], par[1], par[2], par[3], par[4], par[5], par[6],
        )
        obs_d_arr, obs_step_arr = _mc_encounter_null_kernel(
            pos1, x2_a, np.ascontiguousarray(v2_a[None, :], dtype=np.float64),
            dt_back, n_steps_i, start_step,
            par[0], par[1], par[2], par[3], par[4], par[5], par[6],
        )
        d_min_obs = float(obs_d_arr[0])
        t_min_obs = float(t1[int(obs_step_arr[0])])

        if pool is not None:
            pick = rng.integers(0, pool.shape[0], size=n_mc_i)
            v2_samples = np.ascontiguousarray(pool[pick], dtype=np.float64)
        else:
            rot_sign = 1.0 if lz1 <= 0.0 else -1.0
            v2_samples = _sample_isotropic_velocities(x2_a, v2_a, rot_sign, n_mc_i, rng, par)

        null_d_mins, _ = _mc_encounter_null_kernel(
            pos1, x2_a, v2_samples, dt_back, n_steps_i, start_step,
            par[0], par[1], par[2], par[3], par[4], par[5], par[6],
        )
    else:  # scr == "first"
        t2, pos2, _ = _integrate_mw_orbit_single(
            x2_a, v2_a, dt_back, n_steps_i,
            par[0], par[1], par[2], par[3], par[4], par[5], par[6],
        )
        obs_d_arr, obs_step_arr = _mc_encounter_null_kernel(
            pos2, x1_a, np.ascontiguousarray(v1_a[None, :], dtype=np.float64),
            dt_back, n_steps_i, start_step,
            par[0], par[1], par[2], par[3], par[4], par[5], par[6],
        )
        d_min_obs = float(obs_d_arr[0])
        t_min_obs = float(t2[int(obs_step_arr[0])])

        if pool is not None:
            pick = rng.integers(0, pool.shape[0], size=n_mc_i)
            v1_samples = np.ascontiguousarray(pool[pick], dtype=np.float64)
        else:
            rot_sign = 1.0 if lz2 <= 0.0 else -1.0
            v1_samples = _sample_isotropic_velocities(x1_a, v1_a, rot_sign, n_mc_i, rng, par)

        null_d_mins, _ = _mc_encounter_null_kernel(
            pos2, x1_a, v1_samples, dt_back, n_steps_i, start_step,
            par[0], par[1], par[2], par[3], par[4], par[5], par[6],
        )

    n_closer = int(np.sum(null_d_mins <= d_min_obs))
    p_value = (1.0 + n_closer) / (1.0 + n_mc_i)
    return {
        "d_min_obs_kpc": d_min_obs,
        "t_min_obs_myr": t_min_obs,
        "p_value": float(p_value),
        "n_closer": n_closer,
        "n_mc": n_mc_i,
        "t_min_myr": t_min_f,
        "scramble": scr,
        "null_d_min_median_kpc": float(np.median(null_d_mins)),
        "null_d_min_p05_kpc": float(np.percentile(null_d_mins, 5.0)),
        "null_d_min_kpc": null_d_mins,
    }


__all__ = [
    "DEFAULT_MW_PARAMS",
    "G_KPC_KMS2_MSUN",
    "KMS_TO_KPC_PER_MYR",
    "KPC_PER_MYR_TO_KMS",
    "asymmetric_dip_scan",
    "batch_pspl_fit",
    "cone_crossmatch",
    "fast_lomb_scargle",
    "integrate_mw_orbit_3d",
    "mc_encounter_pvalue",
    "mw_energy_and_lz",
    "mw_potential_and_acc",
]
