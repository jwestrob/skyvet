"""Unit tests for skyvet.schemas (pinned archive tables, gotchas, ADQL builders)."""

from __future__ import annotations

import math

import pytest

from skyvet.schemas import (
    SCHEMAS,
    adql_bool,
    build_cone_adql,
    build_id_adql,
    desi_arm_for_wavelength,
    desi_cframe_url,
    desi_coadd_url,
    get_schema,
    list_schemas,
    parse_gaia_array,
    stpubdata_kepler_prefix,
    stpubdata_tess_prefix,
    validate_columns,
)


def test_required_schemas_registered() -> None:
    expected = {
        "gaiadr4.gaia_source",
        "gaiadr4.nss_two_body_orbit",
        "gaiadr4.nss_masses",
        "gaiadr4.nss_vim_fl",
        "gaiadr4.vari_microlensing",
        "gaiadr4.vari_summary",
        "gaiadr4.vari_classifier_result",
        "gaiadr4.grav_lens_component",
        "gaiadr4.grav_lens_combination",
        "gaiadr4.qso_candidates",
        "gaiadr4.bh_two_body_orbit",
        "gaiadr4.gaia_exoplanet_candidates",
        "gaiadr4.science_alerts",
        "erass1main",
        "erass1hard",
        "swift2sxps",
        "atnfpulsar",
        "desi_dr1.coadd",
        "desi_dr1.cframe",
        "snad.ztf_v3",
        "neowiser_p1bs_psd",
        "allwise_p3as_psd",
        "stpubdata.tess_spoc",
        "stpubdata.tess_qlp",
        "stpubdata.kepler",
    }
    assert expected.issubset(set(SCHEMAS.keys()))
    assert len(list_schemas("gaia_dr4")) >= 13
    assert len(list_schemas("heasarc")) >= 4


def test_known_archive_gotchas_caught_by_validator() -> None:
    # Gaia DR4 vari_microlensing uses paczynski0_tmax, NOT t0
    with pytest.raises(ValueError, match="paczynski0_tmax"):
        validate_columns("gaiadr4.vari_microlensing", ["source_id", "t0"])
    validate_columns("gaiadr4.vari_microlensing", ["source_id", "paczynski0_tmax", "paczynski0_te"])

    # HEASARC erass1main uses b1_counts, NOT b0_counts
    with pytest.raises(ValueError, match="b1_counts"):
        validate_columns("erass1main", ["name", "b0_counts"])
    validate_columns("erass1main", ["name", "b1_counts", "b0_detect_likelihood"])

    # Gaia DR4 nss_two_body_orbit uses solution_type, NOT nss_solution_type
    with pytest.raises(ValueError, match="solution_type"):
        validate_columns("gaiadr4.nss_two_body_orbit", ["source_id", "nss_solution_type"])
    validate_columns("gaiadr4.nss_two_body_orbit", ["source_id", "solution_type", "highest_peaks_ratio"])

    # grav_lens_combination uses chi2r and wasserstein_distance
    with pytest.raises(ValueError, match="wasserstein_distance"):
        validate_columns("gaiadr4.grav_lens_combination", ["lens_source_id", "wasserstein_xp"])
    validate_columns("gaiadr4.grav_lens_combination", ["lens_source_id", "chi2r", "wasserstein_distance"])


def test_adql_bool_and_gaia_array_parsing() -> None:
    assert adql_bool(True) == "'true'"
    assert adql_bool(False) == "'false'"

    parsed = parse_gaia_array("(1.956746, NaN)")
    assert len(parsed) == 2
    assert parsed[0] == pytest.approx(1.956746, rel=1e-6)
    assert math.isnan(parsed[1])

    assert parse_gaia_array("[2.5, 1.1]") == pytest.approx([2.5, 1.1])
    assert parse_gaia_array("{3.25; 0.75}") == pytest.approx([3.25, 0.75])
    assert parse_gaia_array(1.8) == pytest.approx([1.8])
    assert parse_gaia_array(None) == []
    assert parse_gaia_array("NaN") == []


def test_adql_builders_and_url_layouts() -> None:
    sql_cone = build_cone_adql(
        "gaiadr4.gaia_source",
        286.197334,
        -7.128334,
        15.0,
        columns=["source_id", "ra", "dec", "rv_assumed_sb2"],
        where=f"rv_assumed_sb2 = {adql_bool(False)}",
        top=5,
        include_distance=True,
    )
    assert "TOP 5" in sql_cone
    assert "FROM gaiadr4.gaia_source" in sql_cone
    assert "rv_assumed_sb2 = 'false'" in sql_cone
    assert "ORDER BY sep_arcsec ASC" in sql_cone

    # Non-spatial table refuses cone query cleanly
    with pytest.raises(ValueError, match="spatial"):
        build_cone_adql("gaiadr4.vari_microlensing", 10.0, 20.0, 5.0)

    sql_ids = build_id_adql(
        "gaiadr4.science_alerts",
        [4205482687504597632],
        columns=["source_id", "name"],
    )
    assert "source_id IN (4205482687504597632)" in sql_ids

    assert desi_coadd_url("main", "dark", 36820).endswith(
        "/healpix/main/dark/368/36820/coadd-main-dark-36820.fits"
    )
    assert desi_cframe_url(20211022, 105456, "z", 3).endswith(
        "/exposures/20211022/00105456/cframe-z3-00105456.fits.gz"
    )
    assert desi_arm_for_wavelength(4500.0) == "b"
    assert desi_arm_for_wavelength(6500.0) == "r"
    assert desi_arm_for_wavelength(8585.5) == "z"

    assert stpubdata_tess_prefix(25155310, 1, "spoc") == "tess/public/tid/s0001/0000/0000/2515/5310/"
    assert stpubdata_tess_prefix(25155310, 1, "qlp") == "mast/hlsp/qlp/s0001/0000/0000/2515/5310/"
    assert stpubdata_kepler_prefix(757076, "lightcurves") == "kepler/public/lightcurves/0007/000757076/"
    assert get_schema("erass1main").response_format == "votable"
