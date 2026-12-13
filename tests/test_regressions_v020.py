"""Comprehensive offline regression tests for every v0.2.0 P0, P1, P2, and field fix."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import warnings

from astropy.io import fits
import duckdb
import numpy as np
import pandas as pd
import pytest

import skyvet
from skyvet.archives import (
    _atomic_write_csv,
    _atomic_write_npz,
    _read_cached_csv,
    _read_cached_json,
    _read_cached_npz,
    _validate_fits_file,
    desi_healpix_from_radec,
    fetch_allwise,
    fetch_cutout,
    fetch_neowise,
    fetch_snad_ztf,
    fetch_tess_s3,
)
from skyvet.cli import main as cli_main
from skyvet.kernels import (
    asymmetric_dip_scan,
    batch_pspl_fit,
    cone_crossmatch,
    fast_lomb_scargle,
    integrate_mw_orbit_3d,
    mc_encounter_pvalue,
    mw_energy_and_lz,
    mw_potential_and_acc,
)
from skyvet.lake import SkyLake
from skyvet.schemas import (
    build_cone_adql,
    build_id_adql,
    parse_gaia_array,
    parse_tic_id,
    validate_coordinates,
)
from skyvet.vet import (
    CatalogHit,
    _is_photometry_only_hit,
    _is_variable_or_candidate_hit,
    _min_pm_trajectory_sep_arcsec,
    angular_separation_arcsec,
    audit_gaia_nss_orbit,
    check_known_catalogs,
    format_jname,
    parse_sky_coords,
    verify_tess_centroid,
)


# ---------------------------------------------------------------------------
# P0-6: ADQL builders (numpy.int64 IDs & IRSA Haversine distance)
# ---------------------------------------------------------------------------


def test_p0_build_id_adql_numpy_integers_and_validation() -> None:
    s = pd.Series([5996887295822366976, np.int64(4205482687504597632)], dtype="int64")
    sql = build_id_adql("gaiadr4.nss_two_body_orbit", s)
    assert "source_id IN (5996887295822366976, 4205482687504597632)" in sql
    assert "'5996887295822366976'" not in sql

    with pytest.raises(ValueError):
        build_id_adql("gaiadr4.gaia_source", [float("nan")])
    with pytest.raises(ValueError):
        build_id_adql("gaiadr4.gaia_source", [True])


def test_p0_build_cone_adql_irsa_haversine_no_distance_point() -> None:
    sql = build_cone_adql("allwise_p3as_psd", 42.23, 14.0176, 10.0, top=5, include_distance=True)
    assert "DISTANCE(" not in sql
    assert "ASIN(SQRT(" in sql
    assert "AS sep_arcsec" in sql
    assert "ORDER BY" not in sql

    sql_gaia = build_cone_adql("gaiadr4.gaia_source", 42.23, 14.0176, 10.0, top=5, include_distance=True)
    assert "DISTANCE(POINT('ICRS'" in sql_gaia
    assert "ORDER BY sep_arcsec ASC" in sql_gaia


# ---------------------------------------------------------------------------
# P0-3 & P1-1/P1-2: mc_encounter_pvalue 0-ULP identity, validation, t_min_myr
# ---------------------------------------------------------------------------


def test_p0_mc_encounter_identical_trajectories_exact_p1_and_validation() -> None:
    x1 = np.array([-7.77056729315975, 0.06474012203051026, -0.08026476131563182])
    v1 = np.array([8.586499413785802, -273.2893083044227, 3.437932372060766])
    x2 = np.array([-7.827883322077649, 0.002035296011740864, -0.1450914749088282])
    v2 = np.array([0.4675029770224061, -233.05446025234716, -6.4460265236106835])
    res = mc_encounter_pvalue(
        x1, v1, x2, v2, dt_myr=-0.1, n_steps=300, n_mc=400,
        scramble="second", velocity_pool=np.array([v2]), seed=1,
    )
    assert res["n_closer"] == 400
    assert res["p_value"] == 1.0

    # Present-day minimum (receding backward in time): t_min_myr=0 gives p=1.0;
    # setting t_min_myr=1.0 excludes t=0 boundary atom cleanly.
    xa = np.array([-8.122, 0.0, 0.02])
    va = np.array([10.0, 230.0, 5.0])
    xb = np.array([-8.122, 0.05, 0.02])
    vb = np.array([10.0, 200.0, 5.0])
    r0 = mc_encounter_pvalue(xa, va, xb, vb, dt_myr=-0.1, n_steps=200, n_mc=100, seed=1)
    assert r0["t_min_obs_myr"] == 0.0
    assert r0["p_value"] == 1.0

    r_past = mc_encounter_pvalue(xa, va, xb, vb, dt_myr=-0.1, n_steps=200, n_mc=100, t_min_myr=1.0, seed=1)
    assert r_past["t_min_obs_myr"] <= -1.0
    assert r_past["t_min_myr"] == 1.0

    # Strict validation on invalid inputs
    with pytest.raises(ValueError):
        mc_encounter_pvalue(xa, va, xb, vb, n_mc=0)
    with pytest.raises(ValueError):
        mc_encounter_pvalue(xa, va, [np.nan, 0.0, 0.0], vb, n_mc=10)
    with pytest.raises(ValueError):
        mc_encounter_pvalue(xa, va, xb, [0.0, np.inf, 0.0], n_mc=10)
    with pytest.raises(ValueError):
        mc_encounter_pvalue(xa, va, xb, vb, velocity_pool=np.empty((0, 3)), n_mc=10)
    with pytest.raises(ValueError):
        mw_potential_and_acc([np.nan, 0.0, 0.0])
    with pytest.raises(ValueError):
        integrate_mw_orbit_3d([np.nan, 0.0, 0.0], [0.0, 220.0, 0.0])

    # Verify solar-circle circular & escape velocities match updated docstring (230.01 / 557.82 km/s)
    phi, acc = mw_potential_and_acc([-8.122, 0.0, 0.0])
    v_circ = math.sqrt(8.122 * abs(float(acc[0])))
    v_esc = math.sqrt(-2.0 * phi)
    assert v_circ == pytest.approx(230.01, abs=0.05)
    assert v_esc == pytest.approx(557.82, abs=0.1)


# ---------------------------------------------------------------------------
# P0-4: cone_crossmatch NaN/Inf, seam r=0, pole r=0, antipodes r=180 deg
# ---------------------------------------------------------------------------


def test_p0_cone_crossmatch_nan_seam_pole_and_antipodes() -> None:
    # NaN / Inf must never produce matches while finite controls preserve original indices
    ra1 = np.array([np.nan, 10.0, np.inf, -np.inf])
    dec1 = np.array([0.0, 20.0, 0.0, 0.0])
    ra2 = np.array([10.0, np.nan])
    dec2 = np.array([20.0, np.nan])
    i1, i2, sep = cone_crossmatch(ra1, dec1, ra2, dec2, radius_arcsec=60.0)
    assert i1.tolist() == [1]
    assert i2.tolist() == [0]
    assert sep[0] == pytest.approx(0.0, abs=1e-9)

    # Zero-radius RA=0/360 seam and exact pole matching
    i1, i2, sep = cone_crossmatch([0.0, 0.0], [0.0, 90.0], [360.0, 180.0], [0.0, 90.0], radius_arcsec=0.0)
    assert set(zip(i1.tolist(), i2.tolist())) == {(0, 0), (1, 1)}
    assert np.all(sep == 0.0)

    # Full-sphere 180 deg crossmatch including exact antipodes
    rng = np.random.default_rng(7)
    ra = rng.uniform(0.0, 360.0, 32)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 32)))
    ra_anti = (ra + 180.0) % 360.0
    dec_anti = -dec
    i1, i2, sep = cone_crossmatch(ra, dec, ra_anti, dec_anti, radius_arcsec=648000.0)
    assert len(i1) == 32 * 32
    diag = sep[i1 == i2]
    assert np.max(np.abs(diag - 648000.0)) < 1e-6

    # Reject out-of-range declinations and 2D arrays
    with pytest.raises(ValueError):
        cone_crossmatch([10.0], [95.0], [10.0], [0.0], 10.0)
    with pytest.raises(ValueError):
        cone_crossmatch(np.zeros((2, 2)), np.zeros((2, 2)), [0.0], [0.0], 10.0)


# ---------------------------------------------------------------------------
# P0-5 & P1-7/P1-8: batch_pspl_fit, asymmetric_dip_scan, fast_lomb_scargle
# ---------------------------------------------------------------------------


def test_p0_batch_pspl_fit_flat_sentinel_grid_validation_and_overflow() -> None:
    t = np.linspace(0.0, 100.0, 80)
    m_flat = np.full_like(t, 18.0)
    e = np.full_like(t, 0.02)
    res = batch_pspl_fit(t, m_flat, e, t0_grid=np.linspace(20.0, 80.0, 7), tE_grid=[5.0, 20.0])
    assert res["chi2"] == pytest.approx(0.0, abs=1e-9)
    assert res["chi2_flat"] == pytest.approx(0.0, abs=1e-9)
    assert res["delta_chi2"] == pytest.approx(0.0, abs=1e-9)
    assert res["f_s"] == pytest.approx(0.0, abs=1e-9)
    assert res["m0"] == pytest.approx(18.0, abs=1e-9)

    # Empty, zero, and negative grids must raise ValueError cleanly
    with pytest.raises(ValueError):
        batch_pspl_fit(t, m_flat, e, t0_grid=[], tE_grid=[10.0])
    with pytest.raises(ValueError):
        batch_pspl_fit(t, m_flat, e, t0_grid=[50.0], tE_grid=[0.0])
    with pytest.raises(ValueError):
        batch_pspl_fit(t, m_flat, e, t0_grid=[50.0], tE_grid=[-5.0])
    with pytest.raises(ValueError):
        batch_pspl_fit(t, m_flat, e, t0_grid=[50.0], tE_grid=[10.0], u0_grid=[-0.2])

    # True float64 flux overflow (-1000 mag) raises ValueError cleanly
    m_over = m_flat.copy()
    m_over[40] -= 1000.0
    with pytest.raises(ValueError, match="overflow"):
        batch_pspl_fit(t, m_over, e, t0_grid=[50.0], tE_grid=[10.0])


def test_p1_asymmetric_dip_scan_and_lomb_scargle_edge_cases() -> None:
    # Identical timestamps -> 0 candidates, zero SNR matrix
    res_same = asymmetric_dip_scan(np.zeros(50), np.ones(50) - np.linspace(0, 0.1, 50), widths_days=[0.1])
    assert res_same["candidates"] == []
    assert float(np.max(res_same["max_snr"])) == 0.0

    # Empty or non-positive widths raise ValueError
    with pytest.raises(ValueError):
        asymmetric_dip_scan(np.linspace(0, 10, 50), np.ones(50), widths_days=[])
    with pytest.raises(ValueError):
        asymmetric_dip_scan(np.linspace(0, 10, 50), np.ones(50), widths_days=[-0.1])

    # Magnitude polarity mode detects fading dip and populates both t_peak and t_center
    rng = np.random.default_rng(11)
    t = np.linspace(0.0, 20.0, 2000)
    mag = 14.0 + rng.normal(0.0, 0.005, t.size)
    mag[(t >= 10.0) & (t <= 10.3)] += 0.25  # fading = larger mag
    res_mag = asymmetric_dip_scan(t, mag, widths_days=[0.3], is_magnitude=True)
    assert len(res_mag["candidates"]) >= 1
    top = res_mag["candidates"][0]
    assert "t_peak" in top and "t_center" in top
    assert top["t_peak"] == top["t_center"]
    assert abs(top["t_peak"] - 10.15) < 0.2

    # NaN frequency returns NaN power
    p = fast_lomb_scargle(t[:100], np.sin(2.0 * np.pi * t[:100]), None, [1.0, np.nan, 2.0])
    assert math.isfinite(p[0]) and math.isnan(p[1]) and math.isfinite(p[2])


# ---------------------------------------------------------------------------
# P0-7: Cache validation & atomic writes
# ---------------------------------------------------------------------------


def test_p0_corrupt_cache_detection_and_atomic_writes(tmp_path: Path) -> None:
    # CSV corruption cases
    for name, raw in [("zero", b""), ("quote", b'mjd\n"12'), ("utf8", b"mjd\n\xff\xfe")]:
        p = tmp_path / f"{name}.csv"
        p.write_bytes(raw)
        assert _read_cached_csv(p) is None
        assert not p.exists()  # auto-unlinked

    # Valid empty DataFrame survives round-trip (not 0 bytes!)
    p_empty = tmp_path / "empty.csv"
    _atomic_write_csv(p_empty, pd.DataFrame())
    assert p_empty.stat().st_size > 0
    rt = _read_cached_csv(p_empty)
    assert rt is not None and len(rt) == 0

    # JSON corruption
    p_json = tmp_path / "bad.json"
    p_json.write_bytes(b'{"broken":')
    assert _read_cached_json(p_json) is None
    assert not p_json.exists()

    # NPZ corruption & atomic round-trip
    p_npz = tmp_path / "bad.npz"
    p_npz.write_bytes(b"not an npz")
    assert _read_cached_npz(p_npz, required_keys=("wavelength",)) is None
    assert not p_npz.exists()

    _atomic_write_npz(p_npz, wavelength=np.array([5000.0, 6000.0]))
    loaded = _read_cached_npz(p_npz, required_keys=("wavelength",))
    assert loaded is not None and loaded["wavelength"].tolist() == [5000.0, 6000.0]

    # FITS corruption vs valid FITS
    p_fits = tmp_path / "bad.fits"
    p_fits.write_bytes(b"X" * 5760)
    assert _validate_fits_file(p_fits) is False

    hdu = fits.PrimaryHDU(np.zeros((4, 4), dtype=np.float32))
    p_good = tmp_path / "good.fits"
    hdu.writeto(p_good)
    assert _validate_fits_file(p_good) is True


# ---------------------------------------------------------------------------
# P0-8 & P1-4: audit_gaia_nss_orbit empty dict, NaN/pd.NA, EB placeholder, DataFrame
# ---------------------------------------------------------------------------


def test_p0_audit_gaia_nss_orbit_empty_nan_eb_and_dataframe() -> None:
    # Empty dict must NEVER return passed=True
    empty_res = audit_gaia_nss_orbit({})
    assert empty_res.passed is False
    assert empty_res.n_checks_evaluated == 0
    assert any("insufficient_data" in fl for fl in empty_res.flags)

    # NaN / pd.NA source_id and fields must not crash
    row_na = pd.Series({"source_id": np.nan, "solution_type": "SB1", "period": 10.0, "gof": pd.NA, "significance": 15.0})
    res_na = audit_gaia_nss_orbit(row_na)
    assert res_na.source_id is None
    assert res_na.passed is True
    assert res_na.n_checks_evaluated == 1

    # EclipsingBinary placeholder significance=0.0 must not false-fail
    eb_row = {"source_id": 111, "solution_type": "EclipsingBinary", "significance": 0.0, "g_rank": 0.92, "gof": 1.2}
    res_eb = audit_gaia_nss_orbit(eb_row)
    assert res_eb.passed is True
    assert res_eb.metrics["significance_placeholder"] is True

    # DataFrame batch mode auto-pairs dual orbits sharing source_id
    df = pd.DataFrame(
        [
            {"source_id": 555, "solution_type": "Orbital", "period": 100.0, "significance": 20.0, "gof": 1.0},
            {"source_id": 555, "solution_type": "SB1", "period": 270.0, "significance": 18.0, "gof": 1.5},
        ]
    )
    out_df = audit_gaia_nss_orbit(df)
    assert isinstance(out_df, pd.DataFrame)
    assert len(out_df) == 2
    assert bool(out_df["passed"].iloc[0]) is False
    assert "dual_orbit_period_discordant" in out_df["flags"].iloc[0]

    # Scalar NaN consistency in parse_gaia_array
    assert parse_gaia_array(np.nan) == []
    assert parse_gaia_array(float("nan")) == []
    assert parse_gaia_array("NaN") == []


# ---------------------------------------------------------------------------
# P0-9 & P1-6 & P2: Input validation, QLP tp rejection, format_jname, coords, HEALPix, CLI
# ---------------------------------------------------------------------------


def test_p0_input_validation_qlp_tp_and_format_jname(tmp_path: Path) -> None:
    # QLP + tp must raise ValueError immediately (zero network calls)
    with pytest.raises(ValueError, match="spoc"):
        fetch_tess_s3(25155310, 1, product="tp", pipeline="qlp", cache_dir=tmp_path)

    # TIC prefix string parsing
    assert parse_tic_id("TIC 100100827") == 100100827
    assert parse_tic_id("TIC-25155310") == 25155310
    with pytest.raises(ValueError):
        parse_tic_id("TIC abc")

    # Coordinate validation across network clients and utilities
    for bad_ra, bad_dec, bad_r in [
        (-10.0, 20.0, 5.0),
        (400.0, 20.0, 5.0),
        (10.0, 95.0, 5.0),
        (10.0, -95.0, 5.0),
        (float("nan"), 20.0, 5.0),
        (10.0, 20.0, -5.0),
    ]:
        with pytest.raises(ValueError):
            fetch_neowise(bad_ra, bad_dec, bad_r, cache_dir=tmp_path)
        with pytest.raises(ValueError):
            fetch_allwise(bad_ra, bad_dec, bad_r, cache_dir=tmp_path)
        with pytest.raises(ValueError):
            fetch_snad_ztf(bad_ra, bad_dec, bad_r, cache_dir=tmp_path)
        with pytest.raises(ValueError):
            check_known_catalogs(bad_ra, bad_dec, radius_arcsec=bad_r, check_literature=False)

    with pytest.raises(ValueError):
        fetch_cutout(10.0, 95.0, cache_dir=tmp_path)
    with pytest.raises(ValueError):
        angular_separation_arcsec(float("nan"), 0.0, 10.0, 0.0)
    with pytest.raises(ValueError):
        format_jname(10.0, -95.0)

    # Exact integer rounding in format_jname (no 231959 truncation!)
    assert format_jname(-10.0, 20.0) == ("J2320+2000", "J232000+200000")
    assert format_jname(400.0, 20.0) == ("J0240+2000", "J024000+200000")

    # Sexagesimal + decimal parsing
    ra_s, dec_s = parse_sky_coords("19:04:47.36", "-07:07:42.0")
    assert ra_s == pytest.approx(286.197333, abs=1e-4)
    assert dec_s == pytest.approx(-7.128333, abs=1e-4)
    with pytest.raises(ValueError):
        parse_sky_coords("not-a-number", "0")

    # DESI nested HEALPix nside=64 for J031741-052806
    assert desi_healpix_from_radec(49.4245, -5.4685, nside=64) == 36820

    # SkyLake rejects invalid cones with ValueError before SQL
    db = tmp_path / "val.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE stars (ra DOUBLE, dec DOUBLE); INSERT INTO stars VALUES (10, 0)")
    with SkyLake(db) as lake:
        for ra_b, dec_b, r_b in [(float("nan"), 0.0, 5.0), (10.0, 95.0, 5.0), (10.0, 0.0, -5.0)]:
            with pytest.raises(ValueError):
                lake.cone_search("stars", ra_b, dec_b, r_b)


# ---------------------------------------------------------------------------
# P1-3 + Mission 1: verify_tess_centroid temporal diff_snr, QUALITY==0, zero warnings
# ---------------------------------------------------------------------------


def test_p1_verify_tess_centroid_null_noise_quality_and_local_baseline() -> None:
    rng = np.random.default_rng(99)
    n_cad = 400
    shape = (11, 11)
    rr, cc = np.indices(shape, dtype=np.float64)
    psf = np.exp(-0.5 * (((rr - 5.0) ** 2 + (cc - 5.0) ** 2) / (1.05**2)))
    time_arr = np.linspace(2000.0, 2020.0, n_cad)

    # Bright star with realistic slow 0.4% sector drift + white noise (NO real dip!)
    drift = 1.0 + 0.004 * np.sin(2.0 * np.pi * (time_arr - 2000.0) / 18.0)
    cube = (50_000.0 * drift[:, None, None] * psf[None, :, :]) + 50.0
    cube += rng.normal(0.0, 40.0, size=cube.shape)
    bkg = np.full_like(cube, 50.0) + rng.normal(0.0, 1.0, size=cube.shape)

    # Inject all-NaN bad-quality cadences (Mission 1 RuntimeWarning regression!)
    qual = np.zeros(n_cad, dtype=np.int32)
    qual[10:25] = 128
    cube[10:25] = np.nan
    bkg[10:25] = np.nan

    ap = np.zeros(shape, dtype=bool)
    ap[4:7, 4:7] = True

    in_null = np.zeros(n_cad, dtype=bool)
    in_null[150:190] = True
    out_null = ~in_null

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_null = verify_tess_centroid(
            {"flux": cube, "flux_bkg": bkg, "aperture_mask": ap, "time": time_arr, "quality": qual},
            in_null,
            out_null,
        )
    assert not any("All-NaN slice" in str(w.message) for w in caught)
    # Must NOT produce inflated diff_snr ~ 100+ on pure noise/drift!
    assert res_null.diff_snr < 5.0
    assert res_null.passed is False

    # Now inject a subtle 0.35% single dip on top of the 0.4% sector drift:
    # time_windows + automatic local_baseline_days must recover it cleanly!
    cube_dip = cube.copy()
    dip_mask = (time_arr >= 2010.0) & (time_arr <= 2010.8) & (qual == 0)
    cube_dip[dip_mask] -= 0.0035 * 50_000.0 * psf[None, :, :]
    res_dip = verify_tess_centroid(
        {"flux": cube_dip, "flux_bkg": bkg, "aperture_mask": ap, "time": time_arr, "quality": qual},
        time_windows=[(2010.0, 2010.8)],
        local_baseline_days=1.5,
    )
    assert res_dip.passed is True
    assert res_dip.centroid_offset_px < 0.2
    assert res_dip.diff_snr > 5.0


# ---------------------------------------------------------------------------
# Mission 1 + P1-5: Static vs variable classification & PM back-propagation
# ---------------------------------------------------------------------------


def test_p1_static_vs_variable_classification_and_pm_propagation() -> None:
    static_star = CatalogHit(service="SIMBAD", identifier="HD 12345", object_type="*", sep_arcsec=0.5)
    bare_wisea = CatalogHit(service="NED", identifier="WISEA J031741.33-052806.7", object_type="", sep_arcsec=0.4)
    tess_eb = CatalogHit(service="TESS_EB_Prsa2022", identifier="TIC 12345", object_type="TESS_EB", sep_arcsec=0.3)
    wd_star = CatalogHit(service="SIMBAD", identifier="Ton 368", object_type="WD*", sep_arcsec=7.0)

    assert _is_photometry_only_hit(static_star) is True
    assert _is_photometry_only_hit(bare_wisea) is True
    assert _is_photometry_only_hit(tess_eb) is False
    assert _is_photometry_only_hit(wd_star) is False

    assert _is_variable_or_candidate_hit(static_star) is False
    assert _is_variable_or_candidate_hit(bare_wisea) is False
    assert _is_variable_or_candidate_hit(tess_eb) is True

    # PM trajectory verification: Ton 368 (J2000 -> J2021.5) moves ~7.0"
    sep_ep, best_ep = _min_pm_trajectory_sep_arcsec(
        134.8090, 32.9534, 134.8090 + 0.0020, 32.9534 + 0.0005,
        pmra_mas_yr=-280.0, pmdec_mas_yr=-80.0, epoch=2021.5,
    )
    assert sep_ep < 1.0
    assert best_ep == 2021.5


# ---------------------------------------------------------------------------
# P2: CLI --version & clean error handling without tracebacks
# ---------------------------------------------------------------------------


def test_p2_cli_version_and_clean_errors(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(["--version"])
    assert exc.value.code == 0
    assert skyvet.__version__ in capsys.readouterr().out

    rc = cli_main(["vet", "not-a-number", "0", "--no-lit"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "error:" in err and "Traceback" not in err

    rc2 = cli_main(["vet", "10", "95", "--no-lit"])
    assert rc2 == 2
    err2 = capsys.readouterr().err
    assert "error:" in err2 and "Traceback" not in err2


# ---------------------------------------------------------------------------
# Mission 2: DESI absorption verification, same-petal SKY veto, VizieR HTML failover
# ---------------------------------------------------------------------------


def test_mission2_desi_absorption_and_petal_sky_veto(monkeypatch: pytest.MonkeyPatch) -> None:
    from skyvet import vet as vet_mod

    wave = np.linspace(7100.0, 7350.0, 320)
    rng = np.random.default_rng(123)
    prof = np.exp(-0.5 * ((wave - 7231.0) / 1.8) ** 2)

    # 1. Clean 3-exposure absorption trough (-25 sigma per exposure) with clean sky stack
    def fake_abs_frames(*args, **kwargs):
        out = []
        for idx in range(3):
            flux = 10.0 - 8.0 * prof + rng.normal(0.0, 0.15, wave.size)
            ivar = np.full(wave.size, 1.0 / (0.15**2))
            sky_f = rng.normal(0.0, 0.03, wave.size)
            sky_iv = np.full(wave.size, 30.0 / (0.15**2))
            out.append(
                {
                    "targetid": 1,
                    "night": 20220101 + idx,
                    "expid": 1000 + idx,
                    "fiber": 12,
                    "petal": 0,
                    "fib_in_petal": 12,
                    "arm": "r",
                    "url": "https://example.invalid/cframe",
                    "wavelength": wave,
                    "flux": flux,
                    "ivar": ivar,
                    "mask": np.zeros(wave.size, dtype=np.int32),
                    "sky_flux": sky_f,
                    "sky_ivar": sky_iv,
                    "sky_mask": np.zeros(wave.size, dtype=np.int32),
                    "n_sky_fibers": 30,
                }
            )
        return out

    monkeypatch.setattr(vet_mod, "fetch_desi_cframe_exposures", fake_abs_frames)
    aud_em = vet_mod.verify_desi_exposures(1, "main", "dark", 1, {"CIV": 7231.0}, direction="emission")
    assert aud_em.passed is False
    assert aud_em.lines["CIV"]["n_confirmed"] == 0

    aud_abs = vet_mod.verify_desi_exposures(1, "main", "dark", 1, {"CIV": 7231.0}, direction="absorption")
    assert aud_abs.passed is True
    assert aud_abs.sky_residual_flag is False
    assert aud_abs.lines["CIV"]["n_confirmed"] == 3

    aud_either = vet_mod.verify_desi_exposures(1, "main", "dark", 1, {"CIV": 7231.0}, direction="either")
    assert aud_either.passed is True
    assert aud_either.lines["CIV"]["n_confirmed"] == 3

    # 2. Persistent same-petal OH-sky emission residual must trigger sky_residual_flag!
    def fake_sky_resid_frames(*args, **kwargs):
        out = []
        for idx in range(3):
            flux = 2.0 + 3.0 * prof + rng.normal(0.0, 0.15, wave.size)
            ivar = np.full(wave.size, 1.0 / (0.15**2))
            # Same-petal SKY fibers show a +2.5 amplitude residual at the exact same wavelength
            sky_f = 2.5 * prof + rng.normal(0.0, 0.03, wave.size)
            sky_iv = np.full(wave.size, 30.0 / (0.15**2))
            out.append(
                {
                    "targetid": 2,
                    "night": 20220101 + idx,
                    "expid": 2000 + idx,
                    "fiber": 12,
                    "petal": 0,
                    "fib_in_petal": 12,
                    "arm": "r",
                    "url": "https://example.invalid/cframe",
                    "wavelength": wave,
                    "flux": flux,
                    "ivar": ivar,
                    "mask": np.zeros(wave.size, dtype=np.int32),
                    "sky_flux": sky_f,
                    "sky_ivar": sky_iv,
                    "sky_mask": np.zeros(wave.size, dtype=np.int32),
                    "n_sky_fibers": 30,
                }
            )
        return out

    monkeypatch.setattr(vet_mod, "fetch_desi_cframe_exposures", fake_sky_resid_frames)
    aud_sky = vet_mod.verify_desi_exposures(2, "main", "dark", 1, {"OH_sky": 7231.0}, direction="emission")
    assert aud_sky.passed is False
    assert aud_sky.sky_residual_flag is True
    assert aud_sky.lines["OH_sky"]["sky_residual_suspect"] is True

    # 3. HTML error detection helper rejects maintenance pages cleanly
    assert vet_mod._is_html_error_response("<!DOCTYPE html><html><body>Maintenance</body></html>") is True
    assert vet_mod._is_html_error_response("#VizieR\nName\tRAJ2000\tDEJ2000\n") is False

