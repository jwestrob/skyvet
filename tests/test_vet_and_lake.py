"""Offline unit tests for TESS centroid verification, Gaia NSS audit, SkyLake, skydex dedup, and CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path

from astropy.io import fits
import duckdb
import numpy as np
import pandas as pd
import pytest

from skyvet.cli import main as cli_main
from skyvet.lake import SkyLake
from skyvet.vet import (
    _check_skydex_local,
    audit_gaia_nss_orbit,
    verify_tess_centroid,
)


def _make_synthetic_tpf_bytes(
    *,
    n_cad: int = 120,
    shape: tuple[int, int] = (11, 11),
    star_rc: tuple[float, float] = (5.2, 5.3),
    dip_rc: tuple[float, float] = (5.2, 5.3),
    dip_depth: float = 0.08,
    bkg_spike: float = 0.0,
    seed: int = 42,
) -> tuple[bytes, np.ndarray, np.ndarray]:
    """Build a valid SPOC-like Target Pixel File in memory with Gaussian PSF."""
    rng = np.random.default_rng(seed)
    rr, cc = np.indices(shape, dtype=np.float64)
    psf_star = np.exp(-0.5 * (((rr - star_rc[0]) ** 2 + (cc - star_rc[1]) ** 2) / (1.05**2)))
    psf_dip = np.exp(-0.5 * (((rr - dip_rc[0]) ** 2 + (cc - dip_rc[1]) ** 2) / (1.05**2)))

    base_img = 10_000.0 * psf_star + 50.0
    cube = np.broadcast_to(base_img, (n_cad, shape[0], shape[1])).copy()
    cube += rng.normal(0.0, 2.0, size=cube.shape)

    in_mask = np.zeros(n_cad, dtype=bool)
    in_mask[50:62] = True
    out_mask = np.ones(n_cad, dtype=bool)
    out_mask[45:67] = False

    # Inject dip (either on target or shifted to dip_rc)
    dip_signal = dip_depth * 10_000.0 * psf_dip
    cube[in_mask] -= dip_signal

    bkg_cube = np.full_like(cube, 50.0) + rng.normal(0.0, 0.5, size=cube.shape)
    if bkg_spike > 0.0:
        # Simulate scattered-light background spike correlated with dip cadences
        bkg_cube[in_mask] += bkg_spike
        cube[in_mask] += 0.25 * bkg_spike

    # Aperture bitmask: bit 2 set in 3x3 around star center
    ap = np.ones(shape, dtype=np.int32)
    r0, c0 = int(round(star_rc[0])), int(round(star_rc[1]))
    ap[r0 - 1 : r0 + 2, c0 - 1 : c0 + 2] |= 2

    t_arr = np.linspace(2000.0, 2025.0, n_cad)
    q_arr = np.zeros(n_cad, dtype=np.int32)

    cols = [
        fits.Column(name="TIME", format="D", array=t_arr),
        fits.Column(name="QUALITY", format="J", array=q_arr),
        fits.Column(name="FLUX", format=f"{shape[0]*shape[1]}E", dim=f"({shape[1]},{shape[0]})", array=cube.astype(np.float32)),
        fits.Column(name="FLUX_BKG", format=f"{shape[0]*shape[1]}E", dim=f"({shape[1]},{shape[0]})", array=bkg_cube.astype(np.float32)),
    ]
    hdul = fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.BinTableHDU.from_columns(cols, name="TARGETTABLES"),
            fits.ImageHDU(data=ap, name="APERTURE"),
        ]
    )
    buf = io.BytesIO()
    hdul.writeto(buf)
    return buf.getvalue(), in_mask, out_mask


def test_verify_tess_centroid_on_target_recovery_sub_0p05px() -> None:
    raw, in_m, out_m = _make_synthetic_tpf_bytes(
        star_rc=(5.2, 5.3), dip_rc=(5.2, 5.3), dip_depth=0.06
    )
    res = verify_tess_centroid(raw, in_m, out_m)
    assert res.passed is True
    assert res.centroid_offset_px < 0.05, f"Centroid recovery {res.centroid_offset_px} px >= 0.05 px"
    assert res.diff_in_aperture is True
    assert res.diff_snr > 50.0
    assert res.bkg_artifact is False


def test_verify_tess_centroid_rejects_background_eb_and_bkg_artifact() -> None:
    # 1. Background eclipsing binary shifted 2.3 px away
    raw_eb, in_m, out_m = _make_synthetic_tpf_bytes(
        star_rc=(5.0, 5.0), dip_rc=(7.2, 5.8), dip_depth=0.08
    )
    res_eb = verify_tess_centroid(raw_eb, in_m, out_m)
    assert res_eb.passed is False
    assert res_eb.centroid_offset_px > 1.5
    assert any("centroid_offset" in fl for fl in res_eb.flags)

    # 2. Scattered-light background anti-correlation artifact
    raw_bg, in_m, out_m = _make_synthetic_tpf_bytes(
        star_rc=(5.0, 5.0), dip_rc=(5.0, 5.0), dip_depth=0.04, bkg_spike=25.0
    )
    res_bg = verify_tess_centroid(raw_bg, in_m, out_m)
    assert res_bg.passed is False
    assert res_bg.bkg_artifact is True
    assert res_bg.bkg_pearson_r < -0.5
    assert res_bg.bkg_jump_sigma > 10.0


def test_audit_gaia_nss_orbit_gates() -> None:
    clean_row = {
        "source_id": 123456789012345678,
        "solution_type": "AstroSpectroSB1",
        "rv_assumed_sb2": False,
        "highest_peaks_ratio": "(2.45, NaN)",
        "largest_gap_in_phase": 0.14,
        "gof": 1.1,
        "significance": 24.5,
        "period": 185.2,
    }
    ok = audit_gaia_nss_orbit(clean_row, companion_orbit_row={"period": 186.0})
    assert ok.passed is True
    assert ok.flags == []
    assert ok.metrics["highest_peaks_ratio_primary"] == pytest.approx(2.45)

    # Bad orbit tripping multiple gates
    bad_row = {
        "source_id": 987654321098765432,
        "solution_type": "SB1",
        "rv_assumed_sb2": "true",
        "highest_peaks_ratio": "(1.04, NaN)",
        "largest_gap_in_phase": 0.52,
        "gof": 9.8,
        "significance": 3.4,
        "period": 50.0,
    }
    bad = audit_gaia_nss_orbit(bad_row, companion_orbit_row={"period": 173.0})
    assert bad.passed is False
    assert len(bad.flags) == 6

    # 2x harmonic period difference emits a warning rather than hard failure
    harm = audit_gaia_nss_orbit(clean_row, companion_orbit_row={"period": 92.6})
    assert harm.passed is True
    assert harm.metrics["dual_orbit_harmonic_2x"] is True
    assert any("harmonic" in w for w in harm.warnings)


def test_skylake_duckdb_tables_cone_wrap_and_dedup(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "test_skylake.duckdb"
    pq_path = tmp_path / "extra_view.parquet"

    con = duckdb.connect(str(db_path))
    con.execute(
        """
        CREATE TABLE gaia_mock (source_id BIGINT, ra DOUBLE, dec DOUBLE, gmag DOUBLE);
        INSERT INTO gaia_mock VALUES
            (1001, 359.9990, 0.0005, 14.2),
            (1002, 0.0010, 0.0005, 15.1),
            (1003, 180.0000, -25.0000, 12.0),
            (1004, 49.42222, -5.46855, 19.06);
        """
    )
    # Also create a Parquet-backed VIEW to verify view introspection & cone search
    pd.DataFrame(
        {"name": ["V_OBJ_1", "V_OBJ_2"], "ra_deg": [49.4225, 120.0], "dec_deg": [-5.4685, 30.0]}
    ).to_parquet(pq_path, index=False)
    con.execute(f"CREATE VIEW lens_view AS SELECT * FROM read_parquet('{pq_path.as_posix()}')")
    con.close()

    with SkyLake(db_path, read_only=True) as lake:
        tbls = lake.tables()
        assert set(tbls["table_name"]) == {"gaia_mock", "lens_view"}
        assert int(tbls.loc[tbls["table_name"] == "gaia_mock", "row_count"].iloc[0]) == 4
        assert tbls.loc[tbls["table_name"] == "lens_view", "ra_col"].iloc[0] == "ra_deg"

        # RA=0/360 boundary wrap cone search at RA=359.9998 should find BOTH 1001 and 1002
        wrap = lake.cone_search("gaia_mock", 359.9998, 0.0005, radius_arcsec=10.0)
        assert set(wrap["source_id"]) == {1001, 1002}
        assert wrap["sep_arcsec"].is_monotonic_increasing

        # Small dedup (<32 rows -> SQL path) across both table and view
        cands_small = pd.DataFrame(
            {"cid": ["A", "B"], "ra": [49.42222, 10.0], "dec": [-5.46855, 10.0]}
        )
        m_small = lake.dedup(cands_small, radius_arcsec=10.0, id_col="cid")
        assert set(m_small["table"]) == {"gaia_mock", "lens_view"}
        ann = lake.dedup(cands_small, radius_arcsec=10.0, annotate=True)
        assert bool(ann.loc[0, "skylake_hit"]) is True
        assert bool(ann.loc[1, "skylake_hit"]) is False

        # Batch dedup (>32 rows -> Numba cone_crossmatch path)
        rng = np.random.default_rng(5)
        cands_big = pd.DataFrame(
            {
                "ra": np.concatenate([[49.42222, 359.9995], rng.uniform(10.0, 20.0, 50)]),
                "dec": np.concatenate([[-5.46855, 0.0005], rng.uniform(10.0, 20.0, 50)]),
            }
        )
        m_big = lake.dedup(cands_big, radius_arcsec=10.0)
        assert set(m_big["candidate_index"]) == {0, 1}

    # CLI smoke test on SkyLake
    rc = cli_main(["lake", str(db_path), "tables", "--json"])
    assert rc == 0
    out_tables = json.loads(capsys.readouterr().out)
    assert len(out_tables) == 2

    rc2 = cli_main(["lake", str(db_path), "cone", "gaia_mock", "359.9998", "0.0005", "--radius", "10", "--json"])
    assert rc2 == 0
    out_cone = json.loads(capsys.readouterr().out)
    assert len(out_cone) == 2


def test_skydex_local_dedup(tmp_path: Path) -> None:
    fdir = tmp_path / "findings"
    fdir.mkdir()
    (fdir / "test-obj.md").write_text(
        "---\n"
        "id: test-obj\n"
        "kind: strong-lens\n"
        "coords:\n"
        "  ra_deg: 49.42222\n"
        "  dec_deg: -5.46855\n"
        "identifiers:\n"
        "  - DESI 39627652809626439\n"
        "  - Gaia19byg\n"
        "---\n"
        "Body text.\n",
        encoding="utf-8",
    )
    status, hits = _check_skydex_local(tmp_path, 49.4223, -5.4685, 15.0, {"GAIA19BYG"})
    assert status == "MATCH_FOUND"
    assert len(hits) == 1
    assert hits[0]["finding_id"] == "test-obj"
    assert "cone" in hits[0]["reason"] and "id match" in hits[0]["reason"]

    status_clear, hits_clear = _check_skydex_local(tmp_path, 120.0, 40.0, 15.0, set())
    assert status_clear == "CLEAR"
    assert hits_clear == []
