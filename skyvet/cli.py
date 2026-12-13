"""Command-line interface for skyvet."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
import time
from typing import Any, Sequence

import numpy as np

from . import __version__
from .kernels import (
    asymmetric_dip_scan,
    batch_pspl_fit,
    cone_crossmatch,
    fast_lomb_scargle,
    integrate_mw_orbit_3d,
    mc_encounter_pvalue,
    mw_potential_and_acc,
)
from .lake import SkyLake
from .vet import (
    check_known_catalogs,
    parse_sky_coords,
    resolve_object_name,
    verify_desi_exposures,
)


def run_benchmarks(
    *,
    n_stars: int = 100_000,
    n_freqs: int = 10_000,
    n_mc: int = 2_000,
) -> list[dict[str, Any]]:
    """Run real Numba vs. Astropy / SciPy / NumPy kernel timing benchmarks."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord, search_around_sky
    from astropy.timeseries import LombScargle
    from scipy.integrate import solve_ivp

    rng = np.random.default_rng(2026)
    rows: list[dict[str, Any]] = []

    # 1. Cone cross-match: Numba O(N log M) vs astropy.coordinates.search_around_sky
    ra1 = rng.uniform(0.0, 360.0, n_stars)
    dec1 = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n_stars)))
    ra2 = rng.uniform(0.0, 360.0, n_stars)
    dec2 = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n_stars)))
    # Inject 500 true close pairs
    ra2[:500] = (ra1[:500] + rng.uniform(-0.0005, 0.0005, 500)) % 360.0
    dec2[:500] = np.clip(dec1[:500] + rng.uniform(-0.0005, 0.0005, 500), -89.9, 89.9)

    # Warmup JIT
    cone_crossmatch(ra1[:100], dec1[:100], ra2[:100], dec2[:100], 5.0)
    t0 = time.perf_counter()
    i1, i2, sep = cone_crossmatch(ra1, dec1, ra2, dec2, 5.0)
    dt_numba = time.perf_counter() - t0

    t0 = time.perf_counter()
    c1 = SkyCoord(ra=ra1 * u.deg, dec=dec1 * u.deg)
    c2 = SkyCoord(ra=ra2 * u.deg, dec=dec2 * u.deg)
    a1, a2, asep, _ = search_around_sky(c1, c2, 5.0 * u.arcsec)
    dt_ref = time.perf_counter() - t0
    rows.append(
        {
            "kernel": f"cone_crossmatch ({n_stars:,} x {n_stars:,}, 5\")",
            "reference": "astropy search_around_sky",
            "numba_ms": round(dt_numba * 1000.0, 2),
            "ref_ms": round(dt_ref * 1000.0, 2),
            "speedup": round(dt_ref / max(dt_numba, 1e-9), 2),
            "detail": f"{len(i1)} matches (astropy={len(a1)})",
        }
    )

    # 2. Floating-mean Lomb-Scargle: Numba parallel vs Astropy LombScargle (direct)
    n_obs = 2_000
    t_lc = np.sort(rng.uniform(0.0, 100.0, n_obs))
    err_lc = np.full(n_obs, 0.01)
    y_lc = 1.0 + 0.05 * np.sin(2.0 * np.pi * t_lc / 1.37) + rng.normal(0.0, 0.01, n_obs)
    freqs = np.linspace(0.02, 5.0, n_freqs)

    fast_lomb_scargle(t_lc[:50], y_lc[:50], err_lc[:50], freqs[:50])
    t0 = time.perf_counter()
    p_numba = fast_lomb_scargle(t_lc, y_lc, err_lc, freqs)
    dt_numba = time.perf_counter() - t0

    t0 = time.perf_counter()
    p_ref = LombScargle(t_lc, y_lc, err_lc, fit_mean=True).power(freqs, method="cython")
    dt_ref = time.perf_counter() - t0
    max_diff = float(np.max(np.abs(p_numba - p_ref)))
    rows.append(
        {
            "kernel": f"fast_lomb_scargle (N={n_obs:,}, Nf={n_freqs:,})",
            "reference": "astropy LombScargle (cython)",
            "numba_ms": round(dt_numba * 1000.0, 2),
            "ref_ms": round(dt_ref * 1000.0, 2),
            "speedup": round(dt_ref / max(dt_numba, 1e-9), 2),
            "detail": f"max |diff|={max_diff:.2e}",
        }
    )

    # 3. Asymmetric dip scan (20,000 irregular cadences, 4 widths) vs NumPy irregular searchsorted baseline
    n_cad = 20_000
    t_dip = np.sort(rng.uniform(0.0, 27.4, n_cad))
    f_dip = 1.0 + rng.normal(0.0, 0.001, n_cad)
    # Inject shark-fin exocomet dip
    mask_e = t_dip >= 12.0
    f_dip[mask_e] -= 0.025 * np.exp(-(t_dip[mask_e] - 12.0) / 0.25)
    widths = (0.05, 0.15, 0.4, 1.0)

    asymmetric_dip_scan(t_dip[:500], f_dip[:500], widths)
    t0 = time.perf_counter()
    dip_res = asymmetric_dip_scan(t_dip, f_dip, widths)
    dt_numba = time.perf_counter() - t0

    t0 = time.perf_counter()
    med_f = float(np.median(f_dip))
    sig_f = 1.4826 * float(np.median(np.abs(f_dip - med_f)))
    pf_all = np.concatenate([[0.0], np.cumsum(f_dip)])
    clean_m = f_dip >= med_f - 3.5 * sig_f
    pf_cl = np.concatenate([[0.0], np.cumsum(np.where(clean_m, f_dip, 0.0))])
    pc_cl = np.concatenate([[0], np.cumsum(clean_m.astype(np.int64))])
    for w in widths:
        hw = 0.5 * w
        il = np.searchsorted(t_dip, t_dip - hw, side="left")
        ir = np.searchsorted(t_dip, t_dip + hw, side="right")
        fl0 = np.searchsorted(t_dip, t_dip - 2.75 * w, side="left")
        fl1 = np.searchsorted(t_dip, t_dip - 0.75 * w, side="left")
        fr0 = np.searchsorted(t_dip, t_dip + 0.75 * w, side="right")
        fr1 = np.searchsorted(t_dip, t_dip + 2.75 * w, side="right")
        n_in = np.maximum(ir - il, 1)
        c_fl = (pc_cl[fl1] - pc_cl[fl0]) + (pc_cl[fr1] - pc_cl[fr0])
        s_fl = (pf_cl[fl1] - pf_cl[fl0]) + (pf_cl[fr1] - pf_cl[fr0])
        base = np.where(c_fl >= 4, s_fl / np.maximum(c_fl, 1), med_f)
        depth = base - (pf_all[ir] - pf_all[il]) / n_in
        _ = depth * np.sqrt(n_in) / sig_f
    dt_ref = time.perf_counter() - t0
    top_skew = dip_res["candidates"][0]["asymmetry_skew"] if dip_res["candidates"] else np.nan
    rows.append(
        {
            "kernel": f"asymmetric_dip_scan (N={n_cad:,}, 4 scales)",
            "reference": "numpy searchsorted sliding window",
            "numba_ms": round(dt_numba * 1000.0, 2),
            "ref_ms": round(dt_ref * 1000.0, 2),
            "speedup": round(dt_ref / max(dt_numba, 1e-9), 2),
            "detail": f"top skew={top_skew:+.3f} (shark-fin)",
        }
    )

    # 4. Batch PSPL microlensing grid fit (32 curves x 400 pts) vs Python/NumPy grid loop
    n_curves = 32
    n_pts = 400
    t_ml = np.linspace(58000.0, 60000.0, n_pts)
    t0_grid = np.linspace(58500.0, 59500.0, 25)
    tE_grid = np.linspace(15.0, 120.0, 12)
    u0_grid = np.array([0.1, 0.3, 0.6, 1.0])
    t_batch = np.tile(t_ml, (n_curves, 1))
    e_batch = np.full((n_curves, n_pts), 0.02)
    m_batch = np.empty((n_curves, n_pts))
    for k in range(n_curves):
        u_t = np.sqrt(0.35**2 + ((t_ml - (58900.0 + 10.0 * k)) / 45.0) ** 2)
        A_t = (u_t**2 + 2.0) / (u_t * np.sqrt(u_t**2 + 4.0))
        m_batch[k] = 17.5 - 2.5 * np.log10(A_t) + rng.normal(0.0, 0.02, n_pts)

    batch_pspl_fit(t_batch[:2], m_batch[:2], e_batch[:2], t0_grid[:3], tE_grid[:3], u0_grid=u0_grid)
    t0 = time.perf_counter()
    pspl_res = batch_pspl_fit(t_batch, m_batch, e_batch, t0_grid, tE_grid, u0_grid=u0_grid)
    dt_numba = time.perf_counter() - t0

    # Reference pure-NumPy grid evaluation for 4 curves scaled to n_curves (exact per-curve measurement)
    n_ref_curves = 4
    t0 = time.perf_counter()
    for k in range(n_ref_curves):
        fk = 10.0 ** (-0.4 * (m_batch[k] - np.median(m_batch[k])))
        sf = 0.4 * np.log(10.0) * fk * e_batch[k]
        wk = 1.0 / (sf * sf)
        s1 = np.sum(wk)
        s_f = np.sum(wk * fk)
        for tt0 in t0_grid:
            for ttE in tE_grid:
                tau2 = ((t_ml - tt0) / ttE) ** 2
                for uu0 in u0_grid:
                    u2 = uu0 * uu0 + tau2
                    A = (u2 + 2.0) / np.sqrt(u2 * (u2 + 4.0))
                    wA = wk * A
                    sA = np.sum(wA)
                    sAA = np.sum(wA * A)
                    sAF = np.sum(wA * fk)
                    det = sAA * s1 - sA * sA
                    fs = (s1 * sAF - sA * s_f) / det
                    fb = max(0.0, (sAA * s_f - sA * sAF) / det)
                    _ = np.sum(wk * (fk - (fs * A + fb)) ** 2)
    dt_ref_scaled = (time.perf_counter() - t0) * (n_curves / n_ref_curves)
    rows.append(
        {
            "kernel": f"batch_pspl_fit ({n_curves} curves x {len(t0_grid)*len(tE_grid)*len(u0_grid)} grid)",
            "reference": "numpy grid loop (scaled from 4)",
            "numba_ms": round(dt_numba * 1000.0, 2),
            "ref_ms": round(dt_ref_scaled * 1000.0, 2),
            "speedup": round(dt_ref_scaled / max(dt_numba, 1e-9), 2),
            "detail": f"med |t0 err|={float(np.median(np.abs(pspl_res['t0'] - (58900.0 + 10.0*np.arange(n_curves))))):.2f} d",
        }
    )

    # 5. 3D Milky Way RK4 orbit MC null test vs SciPy DOP853
    x1 = np.array([-8.122, 0.0, 0.0208])
    v1 = np.array([12.9, 245.6, 7.78])
    x2 = np.array([-8.05, 0.08, 0.05])
    v2 = np.array([25.0, 230.0, -15.0])
    mc_encounter_pvalue(x1, v1, x2, v2, dt_myr=-0.1, n_steps=100, n_mc=32)

    t0 = time.perf_counter()
    mc_res = mc_encounter_pvalue(x1, v1, x2, v2, dt_myr=-0.1, n_steps=500, n_mc=n_mc)
    dt_numba = time.perf_counter() - t0

    # Measure 10 SciPy solve_ivp orbits and scale to n_mc
    c_conv = 1.0 / 977.7922216807891
    def _rhs(_t: float, y: np.ndarray) -> np.ndarray:
        _, acc = mw_potential_and_acc(y[:3])
        return np.concatenate([y[3:] * c_conv, acc * c_conv])

    n_ref_orb = 10
    t0 = time.perf_counter()
    for _ in range(n_ref_orb):
        solve_ivp(_rhs, (0.0, -50.0), np.concatenate([x2, v2]), method="RK45", rtol=1e-7, atol=1e-9)
    dt_ref_orb = (time.perf_counter() - t0) * (n_mc / n_ref_orb)
    rows.append(
        {
            "kernel": f"mc_encounter_pvalue ({n_mc:,} x 500-step RK4)",
            "reference": "scipy solve_ivp RK45 (scaled)",
            "numba_ms": round(dt_numba * 1000.0, 2),
            "ref_ms": round(dt_ref_orb * 1000.0, 2),
            "speedup": round(dt_ref_orb / max(dt_numba, 1e-9), 2),
            "detail": f"d_min={mc_res['d_min_obs_kpc']:.3f} kpc, p={mc_res['p_value']:.4f}",
        }
    )

    return rows


def _cmd_vet(args: argparse.Namespace) -> int:
    identifiers = list(args.id or [])
    if args.name:
        if args.ra is not None or args.dec is not None:
            raise ValueError("Specify either positional (ra, dec) OR --name, not both.")
        resolved = resolve_object_name(args.name)
        ra_f, dec_f = resolved["ra"], resolved["dec"]
        if args.name not in identifiers:
            identifiers.append(args.name)
    else:
        if args.ra is None or args.dec is None:
            raise ValueError("Provide positional RA and Dec (degrees or sexagesimal), or use --name.")
        ra_f, dec_f = parse_sky_coords(args.ra, args.dec)

    report = check_known_catalogs(
        ra_f,
        dec_f,
        radius_arcsec=args.radius,
        pm_radius_arcsec=args.pm_radius,
        epoch=args.epoch,
        lake_path=args.lake,
        skydex_dir=args.skydex,
        identifiers=identifiers,
        check_literature=not args.no_lit,
        check_variable_catalogs=args.extended,
        exclude_gaia_nss_self=args.exclude_gaia_nss_self,
    )
    if args.json:
        print(report.to_json())
    else:
        print(report.summary())
    if not report.complete and not args.allow_incomplete:
        return 3
    return 0


def _cmd_desi_cframe(args: argparse.Namespace) -> int:
    audit = verify_desi_exposures(
        args.targetid,
        args.survey,
        args.program,
        args.healpix,
        args.waves,
        min_snr=args.min_snr,
        direction=args.direction,
        check_petal_sky=not args.no_sky_check,
    )
    if args.json:
        print(json.dumps(asdict(audit), indent=2))
    else:
        print(
            f"DESI TARGETID {audit.targetid} ({audit.survey}/{audit.program}/hp{audit.healpix}) | "
            f"exposures={audit.n_exposures} | passed={audit.passed} | "
            f"cosmic_ray={audit.cosmic_ray_flag} | sky_resid={audit.sky_residual_flag}"
        )
        for label, info in audit.lines.items():
            snrs = ", ".join(f"{s:+.1f}sigma" if s is not None else "n/a" for s in info["snrs"])
            sky_s = ", ".join(f"{s:+.1f}sigma" if s is not None else "n/a" for s in info.get("petal_sky_snrs", []))
            print(
                f"  {label:10s} (arm {info['arm']}, {info.get('direction', 'emission')}): "
                f"{info['n_confirmed']}/{info['n_valid']} confirmed [{snrs}] | petal_sky=[{sky_s}]"
            )
        if audit.flags:
            print(f"  Flags: {'; '.join(audit.flags)}")
    if args.strict and not audit.passed:
        return 1
    return 0


def _cmd_lake(args: argparse.Namespace) -> int:
    with SkyLake(args.db_path, read_only=True) as lake:
        if args.lake_action == "tables":
            df = lake.tables(count_rows=not args.no_counts)
            if args.json:
                print(df.to_json(orient="records", indent=2))
            else:
                print(df.to_string(index=False))
        elif args.lake_action == "cone":
            df = lake.cone_search(
                args.table, args.ra, args.dec, radius_arcsec=args.radius, limit=args.limit
            )
            if args.json:
                print(df.to_json(orient="records", indent=2))
            else:
                print(df.to_string(index=False) if len(df) > 0 else "0 matches")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    rows = run_benchmarks(n_stars=args.n_stars, n_freqs=args.n_freqs, n_mc=args.n_mc)
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print("| Kernel | Reference | Numba (ms) | Reference (ms) | Speedup | Verification |")
        print("| --- | --- | ---: | ---: | ---: | --- |")
        for r in rows:
            print(
                f"| {r['kernel']} | {r['reference']} | {r['numba_ms']:.2f} | "
                f"{r['ref_ms']:.2f} | {r['speedup']:.1f}x | {r['detail']} |"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="skyvet",
        description="Schema-pinned astronomical archive vetting, SkyLake queries, and Numba physics benchmarks.",
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    # skyvet vet
    p_vet = sub.add_parser(
        "vet",
        help="Run parallel multi-archive catalog vetting at (ra, dec) or --name.",
    )
    p_vet.add_argument("ra", nargs="?", default=None, type=str, help="Right Ascension in degrees or sexagesimal.")
    p_vet.add_argument("dec", nargs="?", default=None, type=str, help="Declination in degrees or sexagesimal.")
    p_vet.add_argument("--name", type=str, default=None, help="Resolve an astronomical object name via Sesame/Gaia/HEASARC.")
    p_vet.add_argument("--radius", type=float, default=15.0, help="Primary cone radius in arcsec (default: 15).")
    p_vet.add_argument("--pm-radius", type=float, default=30.0, help="SIMBAD high-PM radius in arcsec (default: 30).")
    p_vet.add_argument("--epoch", type=float, default=None, help="Observation epoch in decimal years for PM back-propagation.")
    p_vet.add_argument("--lake", type=str, default=None, help="Optional path to local SkyLake DuckDB file.")
    p_vet.add_argument("--skydex", type=str, default=None, help="Optional path to local skydex directory.")
    p_vet.add_argument("--id", action="append", default=[], help="Optional known identifier/alias (repeatable).")
    p_vet.add_argument("--extended", action="store_true", help="Also query Prsa TESS EB, ASAS-SN, ExoFOP CTOI, and Gaia DR4 Vari/NSS.")
    p_vet.add_argument("--exclude-gaia-nss-self", action="store_true", help="Exclude gaiadr4.nss_two_body_orbit self-hits from is_known when --extended is enabled.")
    p_vet.add_argument("--no-lit", action="store_true", help="Skip OpenAlex/arXiv literature lookup.")
    p_vet.add_argument("--allow-incomplete", action="store_true", help="Exit 0 even if one or more archive backends are unavailable.")
    p_vet.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_vet.set_defaults(func=_cmd_vet)

    # skyvet desi-cframe
    p_desi = sub.add_parser(
        "desi-cframe",
        help="Verify DESI DR1 emission lines across individual cframe exposures.",
    )
    p_desi.add_argument("targetid", type=int, help="DESI TARGETID.")
    p_desi.add_argument("survey", type=str, help="DESI survey (e.g. main, sv3).")
    p_desi.add_argument("program", type=str, help="DESI program (e.g. dark, bright).")
    p_desi.add_argument("healpix", type=int, help="DESI nside=64 nested HEALPix index.")
    p_desi.add_argument("--waves", type=float, nargs="+", required=True, help="Observed wavelengths in Angstroms.")
    p_desi.add_argument("--min-snr", type=float, default=3.0, help="Per-exposure confirmation SNR threshold.")
    p_desi.add_argument(
        "--direction",
        choices=("emission", "absorption", "either"),
        default="emission",
        help="Feature polarity to verify (default: emission).",
    )
    p_desi.add_argument("--no-sky-check", action="store_true", help="Disable same-petal SKY fiber residual check.")
    p_desi.add_argument("--strict", action="store_true", help="Exit non-zero if exposure verification fails.")
    p_desi.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_desi.set_defaults(func=_cmd_desi_cframe)

    # skyvet lake
    p_lake = sub.add_parser("lake", help="Query a local SkyLake DuckDB catalog database.")
    p_lake.add_argument("db_path", type=str, help="Path to SkyLake DuckDB file.")
    lake_sub = p_lake.add_subparsers(dest="lake_action", required=True)

    p_lt = lake_sub.add_parser("tables", help="List tables and views in SkyLake.")
    p_lt.add_argument("--no-counts", action="store_true", help="Skip row counts.")
    p_lt.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_lc = lake_sub.add_parser("cone", help="Run a spherical cone search on a SkyLake table.")
    p_lc.add_argument("table", type=str, help="Table or view name.")
    p_lc.add_argument("ra", type=float, help="Right Ascension in degrees.")
    p_lc.add_argument("dec", type=float, help="Declination in degrees.")
    p_lc.add_argument("--radius", type=float, default=15.0, help="Cone radius in arcsec (default: 15).")
    p_lc.add_argument("--limit", type=int, default=20, help="Maximum rows to return (default: 20).")
    p_lc.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_lake.set_defaults(func=_cmd_lake)

    # skyvet bench
    p_bench = sub.add_parser("bench", help="Benchmark Numba physics kernels against Astropy/SciPy/NumPy.")
    p_bench.add_argument("--n-stars", type=int, default=100_000, help="Stars per catalog for cone_crossmatch.")
    p_bench.add_argument("--n-freqs", type=int, default=10_000, help="Frequency grid size for Lomb-Scargle.")
    p_bench.add_argument("--n-mc", type=int, default=2_000, help="Monte Carlo orbits for encounter null test.")
    p_bench.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_bench.set_defaults(func=_cmd_bench)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, KeyError, FileNotFoundError, RuntimeError) as exc:
        print(f"skyvet: error: {exc}", file=sys.stderr)
        return 2


__all__ = ["build_parser", "main", "run_benchmarks"]


if __name__ == "__main__":
    sys.exit(main())
