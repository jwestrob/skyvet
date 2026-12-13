"""Rigorous mathematical accuracy tests for all Numba physics kernels."""

from __future__ import annotations

import astropy.units as u
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.timeseries import LombScargle
import numpy as np
import pytest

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


def test_cone_crossmatch_matches_astropy_sub_microarcsec() -> None:
    rng = np.random.default_rng(12345)
    n1, n2 = 2000, 3000
    ra1 = rng.uniform(0.0, 360.0, n1)
    dec1 = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n1)))
    ra2 = rng.uniform(0.0, 360.0, n2)
    dec2 = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n2)))

    # Inject edge cases: RA=0/360 wrap, near North Pole, near South Pole, exact duplicates
    special_ra1 = np.array([359.9995, 0.0002, 10.0, 190.0, 45.0])
    special_dec1 = np.array([0.0, -15.0, 89.998, -89.998, 25.0])
    special_ra2 = np.array([0.0005, 359.9998, 190.0, 10.0, 45.0])
    special_dec2 = np.array([0.0, -15.0, 89.998, -89.998, 25.0])

    ra1 = np.concatenate([ra1, special_ra1])
    dec1 = np.concatenate([dec1, special_dec1])
    ra2 = np.concatenate([ra2, special_ra2])
    dec2 = np.concatenate([dec2, special_dec2])
    # Also inject 150 random close pairs
    ra2[:150] = (ra1[:150] + rng.uniform(-0.002, 0.002, 150)) % 360.0
    dec2[:150] = np.clip(dec1[:150] + rng.uniform(-0.002, 0.002, 150), -89.99, 89.99)

    radius_as = 20.0
    i1, i2, sep = cone_crossmatch(ra1, dec1, ra2, dec2, radius_as)

    c1 = SkyCoord(ra=ra1 * u.deg, dec=dec1 * u.deg)
    c2 = SkyCoord(ra=ra2 * u.deg, dec=dec2 * u.deg)
    a1, a2, asep, _ = search_around_sky(c1, c2, radius_as * u.arcsec)

    numba_map = {(int(x), int(y)): float(s) for x, y, s in zip(i1, i2, sep)}
    astro_map = {(int(x), int(y)): float(s.to_value(u.arcsec)) for x, y, s in zip(a1, a2, asep)}

    assert set(numba_map.keys()) == set(astro_map.keys())
    assert len(numba_map) >= 155  # includes wrap and polar pairs
    max_err_as = max(abs(numba_map[k] - astro_map[k]) for k in numba_map)
    assert max_err_as < 1e-6, f"Angular separation max error {max_err_as:.3e} arcsec >= 1e-6"


def test_fast_lomb_scargle_matches_astropy_exact() -> None:
    rng = np.random.default_rng(77)
    n_obs = 400
    t = np.sort(rng.uniform(58000.0, 58120.0, n_obs))
    err = rng.uniform(0.005, 0.03, n_obs)
    true_period = 2.3456
    y = (
        14.2
        + 0.12 * np.sin(2.0 * np.pi * t / true_period + 0.7)
        + 0.04 * np.cos(4.0 * np.pi * t / true_period)
        + rng.normal(0.0, err)
    )
    freqs = np.linspace(0.05, 3.0, 600)

    p_numba = fast_lomb_scargle(t, y, err, freqs)
    p_astro = LombScargle(t, y, err, fit_mean=True, normalization="standard").power(
        freqs, method="cython"
    )

    max_diff = float(np.max(np.abs(p_numba - p_astro)))
    assert max_diff < 1e-9, f"Lomb-Scargle max diff {max_diff:.3e} exceeds 1e-9"
    best_period = 1.0 / freqs[int(np.argmax(p_numba))]
    assert abs(best_period - true_period) < 0.03


def test_asymmetric_dip_scan_separates_sharkfin_from_symmetric_transit() -> None:
    rng = np.random.default_rng(2026)
    t = np.linspace(0.0, 27.0, 12_000)
    flux = 1.0 + rng.normal(0.0, 0.001, t.size)

    # 1. Symmetric Gaussian transit at t = 7.0 d
    t_sym = 7.0
    flux -= 0.020 * np.exp(-0.5 * ((t - t_sym) / 0.08) ** 2)

    # 2. Shark-fin exocomet dip at t = 18.0 d (steep ingress 0.015 d, slow egress tail 0.25 d)
    t_comet = 18.0
    m_pre = (t >= t_comet - 0.06) & (t < t_comet)
    m_post = t >= t_comet
    flux[m_pre] -= 0.025 * np.exp(-((t_comet - t[m_pre]) / 0.015) ** 2)
    flux[m_post] -= 0.025 * np.exp(-(t[m_post] - t_comet) / 0.25)

    res = asymmetric_dip_scan(t, flux, widths_days=(0.05, 0.15, 0.35), min_snr=8.0)
    cands = res["candidates"]
    assert len(cands) >= 2

    # Identify each detected event by timestamp
    comet_ev = min(cands, key=lambda c: abs(c["t_min"] - t_comet))
    sym_ev = min(cands, key=lambda c: abs(c["t_min"] - t_sym))

    assert abs(comet_ev["t_min"] - t_comet) < 0.05
    assert abs(sym_ev["t_min"] - t_sym) < 0.05
    assert comet_ev["asymmetry_skew"] > 0.45, f"Expected strong positive shark-fin skew, got {comet_ev['asymmetry_skew']}"
    assert abs(sym_ev["asymmetry_skew"]) < 0.12, f"Expected near-zero symmetric skew, got {sym_ev['asymmetry_skew']}"

    # Pure white noise should produce zero false positives above 8 sigma
    white = 1.0 + rng.normal(0.0, 0.001, t.size)
    res_null = asymmetric_dip_scan(t, white, widths_days=(0.05, 0.15, 0.35), min_snr=8.0)
    assert len(res_null["candidates"]) == 0


def test_batch_pspl_fit_recovers_synthetic_paczynski_curves() -> None:
    rng = np.random.default_rng(99)
    t = np.sort(rng.uniform(58000.0, 59500.0, 450))
    err = np.full(t.size, 0.015)

    # Single unblended curve
    t0_true, tE_true, u0_true, m0_true = 58720.0, 48.0, 0.28, 17.4
    u_true = np.sqrt(u0_true**2 + ((t - t0_true) / tE_true) ** 2)
    A_true = (u_true**2 + 2.0) / (u_true * np.sqrt(u_true**2 + 4.0))
    m_obs = m0_true - 2.5 * np.log10(A_true) + rng.normal(0.0, err)

    t0_grid = np.linspace(58500.0, 59000.0, 26)
    tE_grid = np.linspace(15.0, 100.0, 18)
    fit = batch_pspl_fit(t, m_obs, err, t0_grid, tE_grid, allow_blend=False)

    assert abs(fit["t0"] - t0_true) < 0.5
    assert abs(fit["tE"] - tE_true) < 2.0
    assert abs(fit["u0"] - u0_true) < 0.02
    assert abs(fit["m0"] - m0_true) < 0.02
    assert fit["f_s"] == pytest.approx(1.0, abs=1e-6)
    assert fit["delta_chi2"] > 1e4

    # Batch of 2 blended curves (f_s = 0.65 and 0.80)
    truths = [(58640.0, 35.0, 0.22, 0.65, 16.8), (58880.0, 62.0, 0.40, 0.80, 18.1)]
    m_batch = []
    for t0_i, tE_i, u0_i, fs_i, m0_i in truths:
        ui = np.sqrt(u0_i**2 + ((t - t0_i) / tE_i) ** 2)
        Ai = (ui**2 + 2.0) / (ui * np.sqrt(ui**2 + 4.0))
        flux_ratio = fs_i * Ai + (1.0 - fs_i)
        m_batch.append(m0_i - 2.5 * np.log10(flux_ratio) + rng.normal(0.0, 0.008, t.size))

    bfit = batch_pspl_fit(
        np.vstack([t, t]),
        np.vstack(m_batch),
        np.vstack([np.full(t.size, 0.008), np.full(t.size, 0.008)]),
        t0_grid,
        tE_grid,
        allow_blend=True,
    )
    for k, (t0_i, tE_i, u0_i, fs_i, m0_i) in enumerate(truths):
        assert abs(bfit["t0"][k] - t0_i) < 1.0
        assert abs(bfit["m0"][k] - m0_i) < 0.02
        assert bfit["delta_chi2"][k] > 5000.0


def test_mw_orbit_conservation_reversibility_and_encounter_pvalue() -> None:
    # Check physical Milky Way circular & escape velocity at Solar circle
    phi_sun, acc_sun = mw_potential_and_acc(np.array([8.122, 0.0, 0.0]))
    v_circ = float(np.sqrt(-8.122 * acc_sun[0]))
    v_esc = float(np.sqrt(-2.0 * phi_sun))
    assert 215.0 < v_circ < 245.0
    assert 500.0 < v_esc < 600.0

    # Eccentric inclined 3D orbit over 200 Myr (2000 steps of -0.1 Myr)
    x0 = np.array([-8.122, 0.5, 0.8])
    v0 = np.array([65.0, 195.0, 55.0])
    times, pos, vel = integrate_mw_orbit_3d(x0, v0, dt_myr=-0.1, n_steps=2000)

    assert times[0] == 0.0
    assert times[-1] == pytest.approx(-200.0)

    energy, lz = mw_energy_and_lz(pos, vel)
    rel_dE = float(np.max(np.abs(energy - energy[0])) / abs(energy[0]))
    rel_dLz = float(np.max(np.abs(lz - lz[0])) / abs(lz[0]))
    assert rel_dE < 1e-6, f"Energy drift {rel_dE:.2e} >= 1e-6"
    assert rel_dLz < 1e-6, f"Lz drift {rel_dLz:.2e} >= 1e-6"

    # Time-reversibility check: integrate forward back to t = 0
    _, pos_fwd, vel_fwd = integrate_mw_orbit_3d(pos[-1], vel[-1], dt_myr=+0.1, n_steps=2000)
    assert np.linalg.norm(pos_fwd[-1] - x0) < 1e-6
    assert np.linalg.norm(vel_fwd[-1] - v0) < 1e-4

    # Construct a true past close encounter 25 Myr ago (separation 0.005 kpc)
    x_enc1 = np.array([-8.0, 0.0, 0.1])
    v_enc1 = np.array([15.0, 235.0, 12.0])
    x_enc2 = x_enc1 + np.array([0.003, -0.003, 0.002])
    v_enc2 = np.array([-30.0, 210.0, -25.0])

    # Evolve both forward by 25 Myr to obtain present-day coordinates
    _, p1_f, v1_f = integrate_mw_orbit_3d(x_enc1, v_enc1, dt_myr=+0.1, n_steps=250)
    _, p2_f, v2_f = integrate_mw_orbit_3d(x_enc2, v_enc2, dt_myr=+0.1, n_steps=250)

    mc_true = mc_encounter_pvalue(
        p1_f[-1], v1_f[-1], p2_f[-1], v2_f[-1],
        dt_myr=-0.1, n_steps=400, n_mc=500, seed=7,
    )
    assert mc_true["d_min_obs_kpc"] < 0.01
    assert abs(mc_true["t_min_obs_myr"] - (-25.0)) < 0.5
    assert mc_true["p_value"] < 0.01

    # Random unrelated pair should have non-significant encounter p-value
    mc_null = mc_encounter_pvalue(
        np.array([-8.1, 0.0, 0.02]), np.array([10.0, 230.0, 5.0]),
        np.array([-7.2, 0.9, -0.4]), np.array([40.0, 220.0, -15.0]),
        dt_myr=-0.1, n_steps=300, n_mc=300, seed=11,
    )
    assert mc_null["d_min_obs_kpc"] > 0.3
    assert mc_null["p_value"] > 0.05
