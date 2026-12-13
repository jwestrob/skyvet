# skyvet

Fast candidate vetting, clean public archive downloads, and Numba-accelerated analysis tools for observational astronomy.

When a survey search turns up an unusual star, binary, lens, or transient, most of the work goes into answering two questions: *is it already known?* and *is the signal real?* `skyvet` bundles those checks into a lightweight Python library and command-line tool covering Gaia DR4, DESI DR1, TESS, Kepler, ZTF, WISE/NEOWISE, HEASARC, and major imaging archives.

## What it does

- **Multi-archive novelty checks.** Query SIMBAD, NED, AAVSO VSX, Gaia DR4 Science Alerts, ALeRCE/ZTF, and astronomy literature in parallel from a coordinate or object name. High-proper-motion neighbors are propagated back to the survey epoch, static star entries stay separate from known variables or transients, and archive outages are reported explicitly instead of returning false clears. Optional extended checks cover TESS eclipsing binaries, ASAS-SN variables, ExoFOP community planet candidates, and Gaia DR4 binary tables.
- **Artifact and blend verification.** Verify TESS dips directly on raw Target Pixel Files to catch off-target background blends, check DESI emission or absorption features across individual exposures (`cframe` files) to reject single-frame cosmic rays and sky residuals, and audit Gaia DR4 orbital solutions against known failure modes.
- **Clean, cached archive clients.** Download light curves, spectra, tables, and sky cutouts with automatic disk caching and safe default quality cuts. DESI spectra stream over HTTP range requests (under 1 MB per spectrum instead of 750 MB coadd files), WISE queries use fast IRSA Gator searches, TESS/Kepler files stream directly from public AWS S3, and built-in table schemas catch common column-name traps before queries run.
- **Fast local analysis kernels.** Numba-compiled routines provide 5x to 200x speedups over pure-Python and Astropy/SciPy baselines for sky cone cross-matching, Lomb-Scargle periodograms, asymmetric dip scanning, microlensing fits, and 3D Milky Way orbit integration, alongside a DuckDB connector for querying local catalog mirrors.

## Installation

Requires Python 3.11 or newer.

```bash
git clone https://github.com/jwestrob/skyvet.git
cd skyvet
pip install -e .
```

Optional extras:

```bash
# Unsigned AWS S3 downloads for TESS and Kepler (falls back to HTTPS without it)
pip install -e ".[s3]"

# Test suite dependencies
pip install -e ".[dev]"
```

Downloaded archive files are cached locally in `~/.cache/skyvet` (override with `SKYVET_CACHE_DIR`). Live novelty checks query archives fresh by default so recent alerts stay current; set `OPENALEX_API_KEY` if you run large batches of literature queries.

## Quickstart

### Vet a candidate from the command line

```bash
# Check a sky position in decimal degrees or sexagesimal coordinates
skyvet vet 286.197334 -7.128334 --extended
skyvet vet "19:04:47.36" "-07:07:42.0" --no-lit

# Look up an object by name
skyvet vet --name "Ton 368" --no-lit

# Verify emission lines in individual DESI exposures
skyvet desi-cframe 39627652809626439 main dark 36820 --waves 8503.38 8585.57 --strict

# Run local Numba kernel benchmarks
skyvet bench
```

### Vet a candidate in Python

```python
from skyvet import check_known_catalogs

report = check_known_catalogs(
    286.197334,
    -7.128334,
    radius_arcsec=15.0,
    pm_radius_arcsec=30.0,
    check_variable_catalogs=True,
)

print(report.summary())
print("Status:", report.status)
print("Known variable or candidate:", report.is_known_variable_or_candidate)
```

### Verify a DESI feature across individual exposures

Coadded spectra can hide single-frame cosmic rays and persistent sky lines. `verify_desi_exposures` fetches only the individual exposures for a target and checks both repeatability and same-petal sky fibers:

```python
from skyvet import verify_desi_exposures

audit = verify_desi_exposures(
    targetid=39627652809626439,
    survey="main",
    program="dark",
    healpix=36820,
    obs_waves={"OIII_4960": 8503.38, "OIII_5008": 8585.57},
    direction="emission",  # also supports "absorption" or "either"
    min_snr=3.0,
)

print("Confirmed across exposures:", audit.passed, f"({audit.n_exposures} exposures)")
```

### Fetch clean photometry and sky cutouts

```python
from skyvet import fetch_cutout, fetch_neowise, fetch_snad_ztf, gaia_tap_query, build_cone_adql

ztf = fetch_snad_ztf(ra=125.351638, dec=23.800200, radius_arcsec=2.0)
wise = fetch_neowise(ra=125.351638, dec=23.800200, radius_arcsec=3.0)
cutout = fetch_cutout(ra=125.351638, dec=23.800200, survey="ls-dr10", size_arcsec=30.0)

sql = build_cone_adql(
    "gaiadr4.gaia_source",
    ra=125.351638,
    dec=23.800200,
    radius_arcsec=15.0,
    columns=["source_id", "ra", "dec", "phot_g_mean_mag", "parallax"],
    include_distance=True,
    top=5,
)
gaia = gaia_tap_query(sql)
```

### Run fast analysis kernels

All physics kernels compile with Numba and use strict IEEE-754 arithmetic:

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

# Integrate a 3D Milky Way orbit backward for 100 Myr
pos_kpc = np.array([-8.122, 0.0, 0.0208])
vel_kms = np.array([12.9, 245.6, 7.78])
t_myr, trajectory, velocities = integrate_mw_orbit_3d(pos_kpc, vel_kms, dt_myr=-0.1, n_steps=1000)
```

### Query a local DuckDB catalog

If you keep local Parquet or DuckDB mirrors of large sky catalogs, `SkyLake` auto-detects coordinate columns and supports fast cone searches and batch deduplication:

```python
import pandas as pd
from skyvet import SkyLake

with SkyLake("/path/to/catalogs.duckdb") as lake:
    print(lake.tables())
    nearby = lake.cone_search("gaia_source", ra=49.42222, dec=-5.46855, radius_arcsec=15.0)

    candidates = pd.DataFrame({"ra": [49.42222, 286.197334], "dec": [-5.46855, -7.128334]})
    matched = lake.dedup(candidates, radius_arcsec=15.0, annotate=True)
```

## Supported archives

| Archive | Capabilities |
| --- | --- |
| **ESA Gaia DR4** | Sync/async TAP queries, validated table schemas, Science Alerts, and binary orbit audits |
| **DESI DR1** | HTTP-range coadd and per-exposure `cframe` streaming, sky-fiber checks, and target lookup |
| **TESS & Kepler** | Unsigned S3 downloads, sector listing, and Target Pixel File centroid blend audits |
| **ZTF (SNAD / ALeRCE)** | Clean optical light curves and alert cross-checks |
| **WISE / NEOWISE** | Fast IRSA Gator mid-infrared light curves with standard quality filtering |
| **HEASARC** | X-ray and pulsar TAP queries (eROSITA eRASS1, Swift 2SXPS, ATNF) |
| **Imaging & Space Archives** | Cutouts from Legacy DR10 (and residuals), HSC DR3, Pan-STARRS1, DSS1/DSS2, plus HST/JWST/Euclid footprint checks via MAST |
| **Variable & Literature Catalogs** | SIMBAD, NED, AAVSO VSX, Prsa+2022 TESS EBs, ASAS-SN, ExoFOP CTOI, OpenAlex, and arXiv |

## Benchmarks

Measured via `skyvet bench` on an Apple M4 Max (16 CPU cores, Python 3.12, Numba 0.68, Astropy 8.0, SciPy 1.18) after JIT warmup:

| Routine | Workload | `skyvet` | Baseline | Speedup | Accuracy |
| --- | --- | ---: | ---: | ---: | --- |
| `cone_crossmatch` | 100k x 100k catalog match (5") | 12.5 ms | 63.2 ms (Astropy) | 5.1x | 500/500 exact matches |
| `fast_lomb_scargle` | 2,000 points, 10,000 frequencies | 13.4 ms | 250.6 ms (Astropy Cython) | 18.7x | Max diff 1.7e-14 |
| `asymmetric_dip_scan` | 20,000 points, 4 timescales | 4.7 ms | 10.6 ms (NumPy) | 2.2x | Exact sliding-window match |
| `batch_pspl_fit` | 32 microlensing curves x 1,200 grid | 4.8 ms | 329.8 ms (NumPy) | 68.2x | 0.20 d median peak error |
| `mc_encounter_pvalue` | 2,000 orbits x 500 RK4 steps | 11.2 ms | 2336 ms (SciPy RK45) | 209x | Energy and Lz conserved to <1e-6 |

## Running tests

```bash
# Offline unit and mathematical accuracy tests (27 tests)
pytest -v -m "not live"

# Live archive integration tests (7 tests; requires internet access)
pytest -v -m live

# Full suite
pytest -v
```

## License

MIT License. Copyright (c) 2026 Jacob West-Roberts.
