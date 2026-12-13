# skyvet

Schema-pinned public astronomy archive vetting, disk-cached data clients, local DuckDB catalog access (`SkyLake`), and Numba-accelerated physics kernels.

`skyvet` combines four components built for candidate verification across ESA Gaia DR4, DESI DR1 (`iron`), HEASARC, ZTF, NEOWISE/AllWISE, and STScI TESS/Kepler archives:

1. **Pinned archive schemas & ADQL builders (`skyvet.schemas`)** — Live-verified column inventories and gotcha guards (e.g., `paczynski0_tmax` instead of `t0` in `gaiadr4.vari_microlensing`, `b1_counts` instead of `b0_counts` in HEASARC `erass1main`, 1-indexed `component_id` in `gaiadr4.grav_lens_component`, ESA ADQL `'true'/'false'` booleans, and Gaia DR4 `highest_peaks_ratio` tuple-array parsing).
2. **Resilient, disk-cached archive clients (`skyvet.archives`)** — Sync/async ESA Gaia TAP, HEASARC VOTable TAP, SNAD ZTF v3 (server-side `catflags == 0`), fast IRSA Gator cone search (with TAP fallback) for NEOWISE (`qual_frame > 0, qi_fact > 0, saa_sep > 0`, `moon_masked == '00'`, non-null W1 errors) & AllWISE, DESI DR1 HTTP-Range coadd and individual-exposure `cframe` streaming (~0.65 MB per spectrum instead of 750 MB coadd files, plus automatic HEALPix/target resolution from `(ra, dec)` and same-petal `SKY` fiber stack extraction), unsigned STScI `s3://stpubdata` TESS/Kepler downloads (with offline cache reuse and `list_tess_sectors`), filtered MAST CAOM space imaging (`query_mast_imaging` for HST/JWST/Euclid), and Legacy DR10 / DR10-residual / Subaru HSC DR3 / Pan-STARRS1 / DSS2 / DSS1 cutouts (with blank-tile detection). All cache files use atomic writes with automatic corrupt-cache detection and re-fetch.
3. **Multi-archive vetting & artifact gates (`skyvet.vet`)** — Parallel distance-ordered SIMBAD (with `ident` alias capture, proper-motion back-propagation, and `max_pm_30arcsec`), NED, AAVSO VSX, ALeRCE/ZTF, Gaia DR4 `science_alerts`, OpenAlex/arXiv literature (with `OPENALEX_API_KEY` support and explicit outage/rate-limit diagnostics), optional extended variable/binary/planet catalogs (`check_variable_catalogs=True`: Prsa+2022 TESS EB, ASAS-SN Variables, ExoFOP CTOI, Gaia DR4 Vari/NSS), optional local `SkyLake` DuckDB and `skydex` deduplication, calibrated 2D TESS Target Pixel File centroid + background anti-correlation audits, individual-exposure DESI `cframe` repeat checks (`direction="emission" | "absorption" | "either"` + same-petal `SKY` residual veto), and solution-type-aware Gaia DR4 NSS two-body orbit audits (single-row or full DataFrame).
4. **Numba-accelerated physics kernels (`skyvet.kernels`)** — Compiled, parallelized implementations of `O(N log M)` spherical cone cross-matching, multi-scale asymmetric dip scanning (flux or magnitude exocomet shark-fin detection), floating-mean Lomb-Scargle periodograms, vectorized Paczynski PSPL microlensing fitting, and exact IEEE-754 3D axisymmetric Milky Way RK4 backward orbit integration with Monte Carlo velocity-scrambled encounter null tests.

---

## Installation

```bash
pip install -e .
# Optional unsigned boto3 support for s3://stpubdata (falls back to pure HTTPS if omitted):
pip install -e ".[s3]"
# Development + test dependencies:
pip install -e ".[dev]"
```

Requires Python `>= 3.11`. Data clients in `skyvet.archives` cache responses on disk under `~/.cache/skyvet` (override with `SKYVET_CACHE_DIR`). Live catalog vetting (`check_known_catalogs`) queries archives fresh by default so newly reported alerts are never stale (pass `use_cache=True` for repeatable batch runs, and set `OPENALEX_API_KEY` to avoid anonymous OpenAlex rate limits).

---

## Quickstart

### 1. Multi-archive candidate vetting (aliases, high-PM propagation, and variable catalogs)

```python
from skyvet import check_known_catalogs

# 4FGL J1904.7-0708 optical counterpart: SIMBAD has 0 entries, while
# Gaia DR4 science_alerts and AAVSO VSX recover Gaia19byg at 0.00"-0.10"
report = check_known_catalogs(
    286.197334,
    -7.128334,
    radius_arcsec=15.0,
    pm_radius_arcsec=30.0,
    check_variable_catalogs=True,  # adds Prsa+2022 TESS EB, ASAS-SN, ExoFOP CTOI, Gaia Vari/NSS
)
print(report.summary())
print("Status:", report.status, "Complete:", report.complete)
print("Known variable/candidate:", report.is_known_variable_or_candidate)
print("Static counterpart only:", report.has_static_counterpart and not report.is_known)
```

### 2. Schema-validated ADQL and live archive clients

```python
from skyvet import build_cone_adql, adql_bool, gaia_tap_query, heasarc_tap_query

# Note: rv_assumed_sb2 is NULL for stars without RVS spectra, so include IS NULL
# when excluding confirmed SB2 contaminants on faint targets.
sql = build_cone_adql(
    "gaiadr4.gaia_source",
    ra=286.197334,
    dec=-7.128334,
    radius_arcsec=15.0,
    columns=["source_id", "ra", "dec", "phot_g_mean_mag", "rv_assumed_sb2"],
    where=f"(rv_assumed_sb2 = {adql_bool(False)} OR rv_assumed_sb2 IS NULL)",
    top=5,
    include_distance=True,
)
gaia_df = gaia_tap_query(sql)

xray_df = heasarc_tap_query(
    "SELECT TOP 5 name, ra, dec, b1_counts, b0_detect_likelihood FROM erass1main"
)
```

### 3. DESI DR1 HTTP-Range coadd and individual-exposure `cframe` verification

```python
from skyvet import verify_desi_exposures

# J031741-052806 (z_fg=0.4292 -> z_bg=0.7143): verify [O III] 4960/5008 in every exposure
audit = verify_desi_exposures(
    targetid=39627652809626439,
    survey="main",
    program="dark",
    healpix=36820,
    obs_waves={"OIII_4960": 8503.38, "OIII_5008": 8585.57},
    min_snr=3.0,
)
print(audit.passed, audit.n_exposures, audit.lines["OIII_5008"])
```

### 4. Local DuckDB catalog access (`SkyLake`) & local markdown dedup (`skydex`)

`SkyLake` works with any DuckDB database containing spatial tables or Parquet views (`ra`/`dec`, `ra_deg`/`dec_deg`, `raj2000`/`dej2000`, `target_ra`/`target_dec`, etc. are auto-detected).

```python
import pandas as pd
from skyvet import SkyLake

with SkyLake("/path/to/skylake.duckdb") as lake:
    print(lake.tables())
    nearby = lake.cone_search("gaia_source", ra=49.42222, dec=-5.46855, radius_arcsec=15.0)
    cands = pd.DataFrame({"ra": [49.42222, 286.197334], "dec": [-5.46855, -7.128334]})
    annotated = lake.dedup(cands, radius_arcsec=15.0, annotate=True)
```

Passing `skydex_dir` to `check_known_catalogs` scans markdown notes with YAML frontmatter (`id`, `kind`, `coords: {ra_deg, dec_deg}`, `identifiers: [...]`) inside `skydex_dir/findings/*.md` (or `skydex_dir/*.md`) to prevent duplicate rediscoveries across sessions.

### 5. Numba physics kernels

```python
import numpy as np
from skyvet import (
    asymmetric_dip_scan,
    batch_pspl_fit,
    cone_crossmatch,
    fast_lomb_scargle,
    integrate_mw_orbit_3d,
    mc_encounter_pvalue,
)

# 3D axisymmetric Milky Way backward orbit integration (Hernquist + Miyamoto-Nagai + NFW)
x0 = np.array([-8.122, 0.0, 0.0208])   # kpc
v0 = np.array([12.9, 245.6, 7.78])     # km/s
t_myr, pos_kpc, vel_kms = integrate_mw_orbit_3d(x0, v0, dt_myr=-0.1, n_steps=1000)
```

---

## Command-Line Interface

```bash
# Show installed version
skyvet --version

# Parallel multi-archive candidate vetting by decimal degrees, sexagesimal, or --name
skyvet vet 286.197334 -7.128334 --radius 15 --pm-radius 30 --extended
skyvet vet "19:04:47.36" "-07:07:42.0" --no-lit
skyvet vet --name "Ton 368" --epoch 2021.5 --no-lit

# DESI DR1 individual-exposure cframe verification (eliminates single-exposure cosmic rays)
skyvet desi-cframe 39627652809626439 main dark 36820 --waves 8503.38 8585.57 --strict

# Query a local SkyLake DuckDB database
skyvet lake /path/to/skylake.duckdb tables
skyvet lake /path/to/skylake.duckdb cone erass1main 49.42222 -5.46855 --radius 30

# Run live Numba vs. Astropy / SciPy / NumPy kernel benchmarks
skyvet bench
```

---

## Benchmarks

Measured via `skyvet bench` (v0.2.0, strict IEEE-754 geometry/orbits) on an Apple M4 Max (16 CPU cores; Python 3.12.5, Numba 0.68.1, NumPy 2.5.5, Astropy 8.0.3, SciPy 1.18.1), steady-state after JIT warmup:

| Kernel | Reference | Numba (ms) | Reference (ms) | Speedup | Verification |
| --- | --- | ---: | ---: | ---: | --- |
| `cone_crossmatch` (100,000 x 100,000, 5") | `astropy.coordinates.search_around_sky` | 12.49 | 63.16 | 5.1x | 500/500 exact matches (`< 1e-6"` err) |
| `fast_lomb_scargle` (`N=2,000`, `Nf=10,000`) | `astropy.timeseries.LombScargle` (`cython`) | 13.43 | 250.59 | 18.7x | `max \|diff\| = 1.68e-14` |
| `asymmetric_dip_scan` (`N=20,000`, 4 scales) | NumPy `searchsorted` sliding window | 4.74 | 10.59 | 2.2x | shark-fin skew `+0.931` |
| `batch_pspl_fit` (32 curves x 1,200 grid) | NumPy grid loop (scaled from 4 curves) | 4.84 | 329.78 | 68.2x | median `\|t0 err\| = 0.20 d` |
| `mc_encounter_pvalue` (2,000 x 500-step RK4) | `scipy.integrate.solve_ivp` RK45 (scaled) | 11.19 | 2336.37 | 208.8x | `\|dE/E\| < 1e-6`, `\|dLz/Lz\| < 1e-6` |

---

## Pinned Archive Schemas

| Archive | Registered Tables / Layouts | Key Pinned Gotchas |
| --- | --- | --- |
| ESA Gaia DR4 | `gaia_source`, `nss_two_body_orbit`, `nss_masses`, `nss_vim_fl`, `vari_microlensing`, `vari_summary`, `vari_classifier_result`, `grav_lens_component`, `grav_lens_combination`, `qso_candidates`, `bh_two_body_orbit`, `gaia_exoplanet_candidates`, `science_alerts` | ADQL string booleans `'true'/'false'`; `paczynski0_tmax` (not `t0`); `solution_type` (not `nss_solution_type`); 1-indexed `component_id`; `highest_peaks_ratio` tuple parsing; `chi2r` & `wasserstein_distance` |
| HEASARC Xamin TAP | `erass1main`, `erass1hard`, `swift2sxps`, `atnfpulsar` | VOTable transport (`FORMAT=csv` unsupported); `erass1main` uses `b1_counts` (not `b0_counts`) |
| DESI DR1 (`iron`) | `desi_dr1.coadd`, `desi_dr1.cframe` | Public NERSC HTTP-Range coadd slicing; `petal = FIBER // 500`, `fib_in_petal = FIBER % 500` |
| SNAD ZTF v3 | `snad.ztf_v3` | Filter `catflags == 0` |
| IRSA WISE | `neowiser_p1bs_psd`, `allwise_p3as_psd` | `qual_frame > 0 AND qi_fact > 0 AND saa_sep > 0` for NEOWISE-R |
| STScI AWS S3 | `stpubdata.tess_spoc`, `stpubdata.tess_qlp`, `stpubdata.kepler` | Unsigned `s3://stpubdata`; QLP prefix starts with `mast/hlsp/qlp/`; Kepler uses `SAP_QUALITY` |

---

## Testing

```bash
# Offline unit, mathematical accuracy, and v0.2.0 regression suite (27 tests)
pytest -v -m "not live"

# Live public-archive integration smoke tests (7 tests; queries live ESA/HEASARC/NERSC/SNAD/IRSA/MAST/S3/SIMBAD)
pytest -v -m live

# Full suite (34 tests)
pytest -v
```

## License

MIT License — Copyright (c) 2026 Jacob West-Roberts.
