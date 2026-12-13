"""Offline regression tests for v0.2.1 (Mission 4 Gaia DR4 & TESS-SPOC fixes)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from astropy.io import fits
import numpy as np
import pytest

import skyvet
from skyvet import vet as vet_mod
from skyvet.archives import fetch_tess_s3
from skyvet.kernels import mc_encounter_pvalue, mw_potential_and_acc
from skyvet.schemas import (
    build_cone_adql,
    build_id_adql,
    get_schema,
    stpubdata_tess_prefix,
    validate_columns,
)
from skyvet.vet import CatalogHit, audit_gaia_nss_orbit, check_known_catalogs


# ---------------------------------------------------------------------------
# 1. mc_encounter_pvalue argument-order symmetry ("both" | "second" | "first")
# ---------------------------------------------------------------------------


def test_v021_mc_encounter_argument_order_symmetry() -> None:
    """Swapping (x1, v1) and (x2, v2) must not flip p-values by orders of magnitude."""
    # Asymmetric star + cluster pair modeled on V472 Car vs CWNU_1179:
    # Object 1 (fast star): large peculiar speed (~75 km/s)
    # Object 2 (open cluster): tiny peculiar speed (~5 km/s)
    x_star = np.array([-8.10, -0.30, 0.04])
    x_clus = np.array([-8.05, -0.15, -0.02])

    def _vrot(x: np.ndarray) -> np.ndarray:
        r = float(np.hypot(x[0], x[1]))
        _, acc = mw_potential_and_acc([r, 0.0, 0.0])
        vc = float(np.sqrt(-r * acc[0]))
        return np.array([vc * (x[1] / r), -vc * (x[0] / r), 0.0])

    v_star = _vrot(x_star) + np.array([55.0, -40.0, 32.0])
    v_clus = _vrot(x_clus) + np.array([-3.0, 3.5, -2.0])

    # Default scramble="both" must yield bit-exact d_min/t_min and symmetric p-values
    res_sc = mc_encounter_pvalue(
        x_star, v_star, x_clus, v_clus, dt_myr=-0.1, n_steps=300, n_mc=1500, seed=101
    )
    res_cs = mc_encounter_pvalue(
        x_clus, v_clus, x_star, v_star, dt_myr=-0.1, n_steps=300, n_mc=1500, seed=202
    )
    assert res_sc["scramble"] == "both"
    assert res_cs["scramble"] == "both"
    assert res_sc["d_min_obs_kpc"] == res_cs["d_min_obs_kpc"]
    assert res_sc["t_min_obs_myr"] == res_cs["t_min_obs_myr"]
    assert abs(res_sc["p_value"] - res_cs["p_value"]) < 0.06
    assert abs(res_sc["null_d_min_median_kpc"] - res_cs["null_d_min_median_kpc"]) < 0.03

    # Exact mirror identity: scramble="first" on (1, 2) === scramble="second" on (2, 1)
    r_first = mc_encounter_pvalue(
        x_star, v_star, x_clus, v_clus, dt_myr=-0.1, n_steps=200, n_mc=120, scramble="first", seed=17
    )
    r_second = mc_encounter_pvalue(
        x_clus, v_clus, x_star, v_star, dt_myr=-0.1, n_steps=200, n_mc=120, scramble="second", seed=17
    )
    assert r_first["scramble"] == "first"
    assert r_second["scramble"] == "second"
    assert r_first["d_min_obs_kpc"] == r_second["d_min_obs_kpc"]
    assert r_first["p_value"] == r_second["p_value"]
    assert np.array_equal(r_first["null_d_min_kpc"], r_second["null_d_min_kpc"])

    # Zero peculiar speed on BOTH objects gives exact 0-ULP p_value == 1.0 under scramble="both"
    r_zero = mc_encounter_pvalue(
        x_star, _vrot(x_star), x_clus, _vrot(x_clus), dt_myr=-0.1, n_steps=200, n_mc=100, seed=5
    )
    assert r_zero["n_closer"] == 100
    assert r_zero["p_value"] == 1.0

    # Invalid scramble raises ValueError
    with pytest.raises(ValueError, match="scramble"):
        mc_encounter_pvalue(x_star, v_star, x_clus, v_clus, n_mc=10, scramble="neither")


# ---------------------------------------------------------------------------
# 2. audit_gaia_nss_orbit valid SB2 rows with rv_assumed_sb2=True
# ---------------------------------------------------------------------------


def test_v021_audit_gaia_nss_orbit_sb2_expected_vs_sb1_contaminant() -> None:
    # Valid SB2 / SB2C / AstroSpectroSB2 rows with rv_assumed_sb2=True must PASS
    for sol_type in ("SB2", "SB2C", "AstroSpectroSB2"):
        row = {
            "source_id": 1234567890,
            "solution_type": sol_type,
            "rv_assumed_sb2": True,
            "significance": 28.0,
            "gof": 2.4,
            "largest_gap_in_phase": 0.14,
            "highest_peaks_ratio": "(2.3, 1.9)",
        }
        aud = audit_gaia_nss_orbit(row)
        assert aud.passed is True, f"{sol_type} unexpectedly failed: {aud.flags}"
        assert aud.flags == []
        assert aud.metrics.get("rv_assumed_sb2") is True
        assert aud.metrics.get("rv_assumed_sb2_expected") is True

    # Two-lined EclipsingSpectro (with finite semi_amplitude_secondary) also passes
    eb_sb2 = {
        "source_id": 1234567891,
        "solution_type": "EclipsingSpectro",
        "rv_assumed_sb2": True,
        "semi_amplitude_secondary": 45.2,
        "significance": 22.0,
        "gof": 4.0,
    }
    aud_eb2 = audit_gaia_nss_orbit(eb_sb2)
    assert aud_eb2.passed is True
    assert aud_eb2.metrics.get("rv_assumed_sb2_expected") is True

    # Non-SB2 rows (SB1, Orbital, AstroSpectroSB1) with rv_assumed_sb2=True must FAIL
    for sol_type in ("SB1", "SB1C", "Orbital", "AstroSpectroSB1", "OrbitalAlternative"):
        row = {
            "source_id": 9876543210,
            "solution_type": sol_type,
            "rv_assumed_sb2": True,
            "significance": 35.0,
            "gof": 1.1,
            "largest_gap_in_phase": 0.10,
            "highest_peaks_ratio": "(2.5, NaN)",
        }
        aud = audit_gaia_nss_orbit(row)
        assert aud.passed is False, f"{sol_type} with rv_assumed_sb2=True should fail"
        assert any("rv_assumed_sb2=True" in fl for fl in aud.flags)


# ---------------------------------------------------------------------------
# 3. Literature HTTP 429 honesty & Gaia DR4 NSS self-hit hygiene
# ---------------------------------------------------------------------------


def test_v021_literature_openalex_429_is_honest_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    monkeypatch.setattr(vet_mod, "_polite_wait", lambda *_a, **_kw: None)

    def _mock_get(self, url: str, **_kwargs):
        if "openalex.org" in url:
            return SimpleNamespace(status_code=429, text="Rate limited", json=lambda: {})
        return SimpleNamespace(status_code=200, text="<feed xmlns='http://www.w3.org/2005/Atom'></feed>")

    monkeypatch.setattr(vet_mod.requests.Session, "get", _mock_get)

    # OpenAlex 429 + empty arXiv must NEVER claim "CLEAR"
    status, items, err = vet_mod._query_literature(["Gaia DR4 5996887295822366976"], timeout=5)
    assert status == "UNAVAILABLE"
    assert items == []
    assert err is not None and "OpenAlex HTTP 429" in err

    # If arXiv actually finds a matching paper despite OpenAlex 429 -> MATCH_FOUND + error logged
    def _mock_get_arxiv_hit(self, url: str, **_kwargs):
        if "openalex.org" in url:
            return SimpleNamespace(status_code=429, text="Rate limited", json=lambda: {})
        xml = (
            "<feed><entry><title>Discovery of Test Binary</title>"
            "<published>2026-01-01T00:00:00Z</published>"
            "<id>http://arxiv.org/abs/2601.00001</id></entry></feed>"
        )
        return SimpleNamespace(status_code=200, text=xml)

    monkeypatch.setattr(vet_mod.requests.Session, "get", _mock_get_arxiv_hit)
    status2, items2, err2 = vet_mod._query_literature(["Test Binary"], timeout=5)
    assert status2 == "MATCH_FOUND"
    assert len(items2) == 1
    assert err2 is not None and "OpenAlex HTTP 429" in err2

    # Both OpenAlex and arXiv 200 with 0 results -> honest CLEAR
    def _mock_get_clear(self, url: str, **_kwargs):
        if "openalex.org" in url:
            return SimpleNamespace(status_code=200, text="{}", json=lambda: {"results": []})
        return SimpleNamespace(status_code=200, text="<feed></feed>")

    monkeypatch.setattr(vet_mod.requests.Session, "get", _mock_get_clear)
    status3, items3, err3 = vet_mod._query_literature(["NothingHere999"], timeout=5)
    assert status3 == "CLEAR"
    assert items3 == []
    assert err3 is None


def test_v021_check_known_catalogs_429_and_gaia_nss_self_hygiene(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sid = "5996887295822366976"
    nss_hit = CatalogHit(
        service="Gaia_DR4_Vari_NSS",
        identifier=f"Gaia DR4 {sid}",
        object_type="NSS:SB1",
        sep_arcsec=0.02,
        aliases=[f"Gaia DR4 {sid}"],
        extra={"source_id": sid, "period_days": 14.2, "table": "gaiadr4.nss_two_body_orbit"},
    )
    alert_hit = CatalogHit(
        service="Gaia_DR4_Alerts",
        identifier="Gaia19byg",
        object_type="GaiaScienceAlert",
        sep_arcsec=0.02,
        aliases=["Gaia19byg", f"Gaia DR4 {sid}"],
        extra={"source_id": sid},
    )

    monkeypatch.setattr(vet_mod, "_query_simbad", lambda *a, **k: ("CLEAR", [], None))
    monkeypatch.setattr(vet_mod, "_query_ned", lambda *a, **k: ("CLEAR", [], None))
    monkeypatch.setattr(vet_mod, "_query_vsx", lambda *a, **k: ("CLEAR", [], None))
    monkeypatch.setattr(vet_mod, "_query_alerce", lambda *a, **k: ("CLEAR", [], None))
    monkeypatch.setattr(vet_mod, "_query_gaia_science_alerts", lambda *a, **k: ("CLEAR", [], None))
    monkeypatch.setattr(vet_mod, "_query_tess_eb_prsa", lambda *a, **k: ("CLEAR", [], None))
    monkeypatch.setattr(vet_mod, "_query_asassn_var", lambda *a, **k: ("CLEAR", [], None))
    monkeypatch.setattr(vet_mod, "_query_exofop_ctoi", lambda *a, **k: ("CLEAR", [], None))
    monkeypatch.setattr(vet_mod, "_query_gaia_vari_nss", lambda *a, **k: ("MATCH_FOUND", [nss_hit], None))
    monkeypatch.setattr(vet_mod, "_polite_wait", lambda *_a, **_kw: None)

    # 1. Default check_variable_catalogs=True: Gaia DR4 NSS hit sets is_known=True,
    #    while is_known_external stays False so external novelty is immediately clear!
    rep_default = check_known_catalogs(
        180.0, -30.0, check_literature=False, check_variable_catalogs=True
    )
    assert rep_default.is_known is True
    assert rep_default.is_known_external is False
    assert rep_default.gaia_nss_self_hits == []
    assert "external=False" in rep_default.summary()

    # 2. exclude_gaia_nss_self=True moves NSS self-hit out of hits/is_known cleanly
    rep_excl = check_known_catalogs(
        180.0, -30.0, check_literature=False, check_variable_catalogs=True, exclude_gaia_nss_self=True
    )
    assert rep_excl.is_known is False
    assert rep_excl.is_known_external is False
    assert rep_excl.status == "CLEAR"
    assert rep_excl.services["Gaia_DR4_Vari_NSS"] == "CLEAR"
    assert len(rep_excl.gaia_nss_self_hits) == 1

    # 3. exclude_gaia_source_ids excludes matching source_id from Gaia_DR4_Vari_NSS
    #    but NEVER suppresses a genuine prior Gaia Science Alert!
    monkeypatch.setattr(
        vet_mod, "_query_gaia_science_alerts", lambda *a, **k: ("MATCH_FOUND", [alert_hit], None)
    )
    rep_alert = check_known_catalogs(
        180.0,
        -30.0,
        check_literature=False,
        check_variable_catalogs=True,
        exclude_gaia_source_ids=[f"Gaia DR4 {sid}"],
    )
    assert rep_alert.is_known is True
    assert rep_alert.is_known_external is True
    assert len(rep_alert.gaia_nss_self_hits) == 1
    assert any(h.identifier == "Gaia19byg" for h in rep_alert.hits)

    # 4. End-to-end OpenAlex 429 -> Literature=UNAVAILABLE, n_failed=1, complete=False, status=INCOMPLETE
    monkeypatch.setattr(vet_mod, "_query_gaia_science_alerts", lambda *a, **k: ("CLEAR", [], None))
    monkeypatch.setattr(
        vet_mod, "_query_literature", lambda *a, **k: ("UNAVAILABLE", [], "OpenAlex HTTP 429")
    )
    rep_429 = check_known_catalogs(
        180.0, -30.0, check_literature=True, check_variable_catalogs=False
    )
    assert rep_429.services["Literature"] == "UNAVAILABLE"
    assert rep_429.n_failed == 1
    assert rep_429.complete is False
    assert rep_429.status == "INCOMPLETE"
    assert "OpenAlex HTTP 429" in rep_429.error_details["Literature"]


# ---------------------------------------------------------------------------
# 4. TESS-SPOC HLSP prefix/cache isolation & gaiadr4.nss_acceleration_astro
# ---------------------------------------------------------------------------


def test_v021_tess_spoc_hlsp_and_nss_acceleration_astro_schema(tmp_path: Path) -> None:
    assert skyvet.__version__ == "0.2.1"

    # stpubdata_tess_prefix supports pipeline="tess-spoc" (and alias "tess_spoc")
    expected = "mast/hlsp/tess-spoc/s0001/target/0000/0000/2515/5310/"
    assert stpubdata_tess_prefix(25155310, 1, pipeline="tess-spoc") == expected
    assert stpubdata_tess_prefix("TIC 25155310", 1, pipeline="tess_spoc") == expected
    assert get_schema("stpubdata.tess_spoc_hlsp").archive == "stpubdata_s3"

    # Pipeline-scoped offline cache check: spoc and tess-spoc cached files must NOT collide
    tess_dir = tmp_path / "tess_s3"
    tess_dir.mkdir(parents=True)
    spoc_f = tess_dir / "tess2018206045859-s0001-0000000025155310-0120-s_lc.fits"
    hlsp_f = tess_dir / "hlsp_tess-spoc_tess_phot_0000000025155310-s0001_tess_v1_lc.fits"
    fits.PrimaryHDU(np.zeros((2, 2), dtype=np.float32)).writeto(spoc_f)
    fits.PrimaryHDU(np.ones((2, 2), dtype=np.float32)).writeto(hlsp_f)

    assert fetch_tess_s3(25155310, 1, product="lc", pipeline="spoc", cache_dir=tmp_path) == spoc_f
    assert fetch_tess_s3(25155310, 1, product="lc", pipeline="tess-spoc", cache_dir=tmp_path) == hlsp_f

    # gaiadr4.nss_acceleration_astro schema registered with live-verified columns
    sch = get_schema("gaiadr4.nss_acceleration_astro")
    assert sch.archive == "gaia_dr4"
    assert sch.ra_col == "ra" and sch.dec_col == "dec" and sch.id_col == "source_id"
    assert len(sch.columns) == 62
    validate_columns(
        "gaiadr4.nss_acceleration_astro",
        ["source_id", "solution_type", "acceleration_ra", "acceleration_dec", "derivative_acceleration_ra", "blended"],
    )
    sql_cone = build_cone_adql("gaiadr4.nss_acceleration_astro", 180.0, -30.0, 10.0, top=5)
    assert "FROM gaiadr4.nss_acceleration_astro" in sql_cone
    sql_id = build_id_adql("gaiadr4.nss_acceleration_astro", [np.int64(123456)])
    assert "source_id IN (123456)" in sql_id
