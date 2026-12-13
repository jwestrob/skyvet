"""Live public-archive integration tests (run with ``pytest -m live``).

Queries real public servers (ESA Gaia DR4, HEASARC, SNAD ZTF v3, NERSC DESI DR1,
STScI AWS S3 stpubdata, SIMBAD, AAVSO VSX, Legacy Survey DR10) with zero mocks.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from skyvet.archives import (
    _irsa_tap_csv,
    fetch_cutout,
    fetch_desi_coadd,
    fetch_snad_ztf,
    fetch_tess_s3,
    gaia_tap_query,
    heasarc_tap_query,
    list_tess_sectors,
    resolve_desi_target,
)
from skyvet.schemas import build_cone_adql, build_id_adql
from skyvet.vet import check_known_catalogs, resolve_object_name, verify_desi_exposures


@pytest.mark.live
def test_live_gaia_dr4_schemas_and_alerts(tmp_path: Path) -> None:
    # 1. Recover Gaia19byg in gaiadr4.science_alerts for 4FGL J1904.7-0708 optical counterpart
    sql_alert = build_id_adql(
        "gaiadr4.science_alerts",
        [4205482687504597632],
        columns=["source_id", "name", "transit_id"],
    )
    df_alert = gaia_tap_query(sql_alert, cache_dir=tmp_path)
    assert len(df_alert) == 1
    assert df_alert.iloc[0]["name"] == "Gaia19byg"

    # 2. Verify vari_microlensing paczynski0_tmax and grav_lens_component 1-indexed component_id
    df_ml = gaia_tap_query(
        "SELECT TOP 2 source_id, paczynski0_tmax, paczynski0_te FROM gaiadr4.vari_microlensing",
        cache_dir=tmp_path,
    )
    assert len(df_ml) == 2
    assert "paczynski0_tmax" in df_ml.columns

    df_gl = gaia_tap_query(
        "SELECT TOP 5 lens_source_id, component_id, g_mag FROM gaiadr4.grav_lens_component",
        cache_dir=tmp_path,
    )
    assert len(df_gl) == 5
    assert int(df_gl["component_id"].min()) >= 1

    # 3. Verify gaiadr4.nss_acceleration_astro schema live
    df_acc = gaia_tap_query(
        "SELECT TOP 3 source_id, solution_type, acceleration_ra, acceleration_dec, significance "
        "FROM gaiadr4.nss_acceleration_astro",
        cache_dir=tmp_path,
    )
    assert len(df_acc) == 3
    assert {"source_id", "solution_type", "acceleration_ra", "acceleration_dec"}.issubset(
        set(df_acc.columns)
    )


@pytest.mark.live
def test_live_heasarc_erass1main(tmp_path: Path) -> None:
    df = heasarc_tap_query(
        "SELECT TOP 3 name, ra, dec, b1_counts, b0_detect_likelihood FROM erass1main",
        cache_dir=tmp_path,
    )
    assert len(df) == 3
    assert {"name", "b1_counts", "b0_detect_likelihood"}.issubset(set(df.columns))


@pytest.mark.live
def test_live_snad_ztf_and_cutout(tmp_path: Path) -> None:
    df_ztf = fetch_snad_ztf(286.197334, -7.128334, radius_arcsec=2.5, cache_dir=tmp_path)
    assert len(df_ztf) > 50
    assert df_ztf.attrs.get("snad_catflags_server_filtered") is True
    assert df_ztf["catflags"].isna().all() or (df_ztf["catflags"].dropna() == 0).all()

    jpg = fetch_cutout(49.42222, -5.46855, survey="ls-dr10", size_px=80, cache_dir=tmp_path)
    assert len(jpg) > 1000
    assert jpg[:2] == b"\xff\xd8"


@pytest.mark.live
def test_live_desi_j031741_range_coadd_and_cframe_exposures(tmp_path: Path) -> None:
    # J031741-052806 (z_fg=0.4292 -> z_bg=0.7143): [O III] 4960/5008 at 8503.38 / 8585.57 A
    coadd = fetch_desi_coadd(39627652809626439, "main", "dark", 36820, cache_dir=tmp_path)
    assert len(coadd["exposures"]) == 2
    assert coadd["bytes_transferred"] < 10_000_000  # HTTP Range (<< 750 MB full coadd file)
    assert len(coadd["wavelength"]) > 7000

    audit = verify_desi_exposures(
        39627652809626439,
        "main",
        "dark",
        36820,
        obs_waves={"OIII_4960": 4960.30 * 1.71429, "OIII_5008": 5008.24 * 1.71429},
        min_snr=3.0,
        cache_dir=tmp_path,
    )
    assert audit.n_exposures == 2
    assert audit.passed is True
    assert audit.cosmic_ray_flag is False
    assert audit.lines["OIII_5008"]["n_confirmed"] == 2
    assert audit.lines["OIII_4960"]["n_confirmed"] == 2


@pytest.mark.live
def test_live_vet_recovers_gaia19byg_and_high_pm_ton368() -> None:
    # 1. 4FGL J1904.7-0708 optical counterpart must recover Gaia19byg via Gaia Alerts AND VSX
    rep_j1904 = check_known_catalogs(286.197334, -7.128334, radius_arcsec=15.0, check_literature=False)
    assert rep_j1904.is_known is True
    assert rep_j1904.services["Gaia_DR4_Alerts"] == "MATCH_FOUND"
    assert any("gaia19byg" in a.lower() for a in rep_j1904.aliases)

    # 2. High-PM DQ white dwarf Ton 368 (J2021.5 epoch offset ~7.0" from J2000 SIMBAD position)
    rep_ton = check_known_catalogs(134.8090, 32.9534, radius_arcsec=5.0, pm_radius_arcsec=30.0, check_literature=False)
    assert rep_ton.is_known is True
    assert any("ton 368" in a.lower() for a in rep_ton.aliases)
    assert any(h.extra.get("high_pm") for h in rep_ton.hits)


@pytest.mark.live
def test_live_stpubdata_tess_s3(tmp_path: Path) -> None:
    lc_path = fetch_tess_s3(25155310, 1, product="lc", pipeline="spoc", cache_dir=tmp_path)
    assert lc_path.exists()
    assert lc_path.name.endswith("_lc.fits")
    assert lc_path.stat().st_size > 100_000

    # Offline cache hit with string TIC prefix
    lc_path2 = fetch_tess_s3("TIC 25155310", 1, product="lc", pipeline="spoc", cache_dir=tmp_path)
    assert lc_path2 == lc_path

    # Live MAST sector discovery (SPOC and HLSP TESS-SPOC)
    sectors = list_tess_sectors("TIC 100100827", pipeline="spoc", cache_dir=tmp_path)
    assert 2 in sectors and len(sectors) >= 5

    hlsp_sectors = list_tess_sectors(25155310, pipeline="tess-spoc", cache_dir=tmp_path)
    assert 1 in hlsp_sectors

    # Live HLSP TESS-SPOC unsigned S3 fetch
    hlsp_path = fetch_tess_s3(25155310, 1, product="lc", pipeline="tess-spoc", cache_dir=tmp_path)
    assert hlsp_path.exists()
    assert hlsp_path.name.startswith("hlsp_tess-spoc")
    assert hlsp_path.name.endswith("_lc.fits")
    assert hlsp_path.stat().st_size > 10_000


@pytest.mark.live
def test_live_v020_crowded_simbad_irsa_haversine_and_resolvers(tmp_path: Path) -> None:
    # 1. Crowded Galactic Center: SIMBAD ORDER BY DISTANCE must return Sgr A* (< 2")
    rep_gc = check_known_catalogs(266.416837, -29.007811, radius_arcsec=15.0, check_literature=False)
    sim_hits = [h for h in rep_gc.hits if h.service == "SIMBAD"]
    assert len(sim_hits) > 0
    assert sim_hits[0].sep_arcsec is not None and sim_hits[0].sep_arcsec < 2.0

    # 2. 22" north of M87 with radius=5", pm_radius=30": M87 itself (at 22", low PM) must be excluded!
    rep_off = check_known_catalogs(187.705930, 12.397234, radius_arcsec=5.0, pm_radius_arcsec=30.0, check_literature=False)
    assert all(h.sep_arcsec is not None and h.sep_arcsec <= 5.0 for h in rep_off.hits)
    assert not any("M 87" == h.identifier for h in rep_off.hits)

    # 3. IRSA AllWISE build_cone_adql(include_distance=True) works live without ORA-01722
    sql_wise = build_cone_adql("allwise_p3as_psd", 42.2300, 14.0176, 10.0, top=3, include_distance=True)
    df_wise = _irsa_tap_csv(
        sql_wise, namespace="test_irsa", timeout=30, max_attempts=2,
        use_cache=False, force=True, cache_dir=tmp_path,
    )
    assert len(df_wise) >= 1 and "sep_arcsec" in df_wise.columns

    # 4. Extended variable catalogs (Prsa+2022 TESS EB) + object-name + DESI target resolution
    rep_eb = check_known_catalogs(
        83.81861, -5.38969, radius_arcsec=15.0, check_literature=False,
        check_variable_catalogs=True, cache_dir=tmp_path,
    )
    assert rep_eb.services["TESS_EB_Prsa2022"] == "MATCH_FOUND"
    assert rep_eb.is_known_variable_or_candidate is True

    resolved = resolve_object_name("Barnard's Star")
    assert abs(resolved["ra"] - 269.452) < 0.02

    desi_hits = resolve_desi_target(49.42222, -5.46855, survey="main", program="dark", radius_arcsec=5.0)
    assert any(h["targetid"] == 39627652809626439 for h in desi_hits)

    # 5. Mission 2 & 3: ls-dr10-resid, dss1, dss2-red, ps1 cutouts, fast Gator NEOWISE, and MAST CAOM
    from skyvet.archives import fetch_neowise, query_mast_imaging

    for layer in ("ls-dr10-resid", "dss2-red", "ps1", "dss1"):
        img = fetch_cutout(49.42222, -5.46855, survey=layer, size_px=64, cache_dir=tmp_path)
        assert len(img) > 500 and img[:2] == b"\xff\xd8"

    neo_df = fetch_neowise(42.2300, 14.0176, radius_arcsec=3.5, timeout=20, cache_dir=tmp_path)
    assert len(neo_df) > 20
    assert (neo_df["qual_frame"] > 0).all()

    mast_df = query_mast_imaging(187.70593, 12.391123, radius_arcsec=15.0, top=5, cache_dir=tmp_path)
    assert len(mast_df) >= 1
    assert set(mast_df["obs_collection"]).issubset({"HST", "JWST", "EUCLID"})
