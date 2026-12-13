"""Live-verified public astronomical archive schema registry and ADQL builders.

Pins verified table names, column inventories, endpoint URLs, response formats,
and archive-specific gotchas across ESA Gaia DR4, HEASARC, DESI DR1 (iron),
SNAD ZTF v3, IRSA NEOWISE / AllWISE, and STScI AWS S3 (``s3://stpubdata``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numbers
import re
from typing import Any, Iterable, Sequence

# ---------------------------------------------------------------------------
# Public Archive Endpoints
# ---------------------------------------------------------------------------

GAIA_TAP_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_TAP_ASYNC = "https://gea.esac.esa.int/tap-server/tap/async"
HEASARC_TAP_SYNC = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync"
IRSA_TAP_SYNC = "https://irsa.ipac.caltech.edu/TAP/sync"
SNAD_ZTF_V3_CIRCLE = "https://db.ztf.snad.space/api/v3/data/latest/circle/full/json"
DESI_IRON_BASE = "https://data.desi.lbl.gov/public/dr1/spectro/redux/iron"
DESI_IRON_HEALPIX = f"{DESI_IRON_BASE}/healpix"
DESI_IRON_EXPOSURES = f"{DESI_IRON_BASE}/exposures"
STSCI_S3_BUCKET = "stpubdata"
STSCI_S3_HTTP_BASE = "https://stpubdata.s3.amazonaws.com"
LEGACY_CUTOUT_URL = "https://www.legacysurvey.org/viewer/cutout.jpg"
CDS_HIPS2FITS_URL = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"

SIMBAD_TAP_ENDPOINTS = (
    "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
)
NED_TAP_SYNC = "https://ned.ipac.caltech.edu/tap/sync"
VIZIER_ASU_ENDPOINTS = (
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
    "https://vizier.cds.unistra.fr/viz-bin/asu-tsv",
)
ALERCE_ZTF_OBJECTS = "https://api.alerce.online/ztf/v1/objects/"
OPENALEX_WORKS = "https://api.openalex.org/works"
ARXIV_API = "https://export.arxiv.org/api/query"
CDS_SESAME_URL = "https://cdsweb.u-strasbg.fr/cgi-bin/nph-sesame/-oI/SNV"


@dataclass(frozen=True)
class TableSchema:
    """Pinned schema metadata for a public astronomical archive table or layout."""

    archive: str
    table: str
    endpoint: str
    columns: frozenset[str]
    default_select: tuple[str, ...]
    ra_col: str | None = "ra"
    dec_col: str | None = "dec"
    id_col: str | None = "source_id"
    response_format: str = "csv"
    gotchas: tuple[str, ...] = field(default_factory=tuple)
    column_aliases: dict[str, str] = field(default_factory=dict)
    notes: str = ""


# ---------------------------------------------------------------------------
# Pinned Schema Registry (verified against live archive servers)
# ---------------------------------------------------------------------------

SCHEMAS: dict[str, TableSchema] = {
    # ===================== ESA Gaia DR4 =====================
    "gaiadr4.gaia_source": TableSchema(
        archive="gaia_dr4",
        table="gaiadr4.gaia_source",
        endpoint=GAIA_TAP_SYNC,
        id_col="source_id",
        ra_col="ra",
        dec_col="dec",
        response_format="csv",
        columns=frozenset(
            {
                "solution_id", "designation", "source_id", "winning_source_id_astro",
                "winning_source_id_phot", "random_index", "astrometry_origin",
                "unreliable_astrometry", "unreliable_g_photometry", "ref_epoch",
                "ra", "ra_error", "dec", "dec_error", "parallax", "parallax_error",
                "parallax_over_error", "pm", "pmra", "pmra_error", "pmdec",
                "pmdec_error", "pseudocolour", "pseudocolour_error",
                "astrometric_params", "tentative_parallax_bias", "blended",
                "ra_dec_corr", "ra_parallax_corr", "ra_pmra_corr", "ra_pmdec_corr",
                "dec_parallax_corr", "dec_pmra_corr", "dec_pmdec_corr",
                "parallax_pmra_corr", "parallax_pmdec_corr", "pmra_pmdec_corr",
                "ra_pseudocolour_corr", "dec_pseudocolour_corr",
                "parallax_pseudocolour_corr", "pmra_pseudocolour_corr",
                "pmdec_pseudocolour_corr", "astrometric_n_obs_al",
                "astrometric_n_obs_ac", "astrometric_n_good_obs_al",
                "astrometric_gof_al", "astrometric_chi2_al",
                "astrometric_excess_noise", "astrometric_primary_flag",
                "rv_used_in_astrometry", "nu_eff_used_in_astrometry",
                "astrometric_matched_transits", "visibility_periods_used",
                "astrometric_sigma5d_max", "ipd_gof_harmonic_amplitude",
                "ipd_gof_harmonic_phase", "ipd_frac_multi_peak",
                "ipd_frac_odd_win", "ipd_frac_high_gof", "ruwe",
                "g_photometry_origin", "phot_g_n_obs", "phot_g_mean_flux",
                "phot_g_mean_flux_error", "phot_g_mean_flux_over_error",
                "phot_g_mean_mag", "colour_origin", "phot_bp_n_obs",
                "phot_bp_mean_flux", "phot_bp_mean_flux_error",
                "phot_bp_mean_flux_over_error", "phot_bp_mean_mag",
                "phot_rp_n_obs", "phot_rp_mean_flux", "phot_rp_mean_flux_error",
                "phot_rp_mean_flux_over_error", "phot_rp_mean_mag",
                "phot_proc_flag", "bp_rp", "radial_velocity_origin",
                "radial_velocity", "radial_velocity_error", "rv_nb_transits",
                "rv_expected_sig_to_noise", "rv_renormalised_gof",
                "rv_invalid_reason", "rv_single_outlier_probability",
                "has_systemic_rv", "vbroad_origin", "vbroad", "vbroad_error",
                "vbroad_nb_transits", "vbroad_invalid_reason", "grvs_mag",
                "grvs_mag_error", "grvs_mag_nb_transits", "grvs_mag_invalid_reason",
                "rvs_spec_sig_to_noise", "rv_assumed_sb2", "fraction_double_lined",
                "fraction_emission_lines", "external_apparent_grvs",
                "external_apparent_grvs_origin", "phot_variable_flag",
                "phot_variable_score", "phot_variable_best_class",
                "classprob_dsc_combmod_quasar", "classprob_dsc_combmod_galaxy",
                "classprob_dsc_combmod_star", "distance_gspphot", "ap_origin",
                "teff", "logg", "mh", "extinction_origin", "ag", "ebpminrp",
                "l", "b", "ecl_lon", "ecl_lat", "healpix_id", "healpix29",
            }
        ),
        default_select=(
            "source_id", "ra", "dec", "parallax", "parallax_error",
            "pmra", "pmdec", "phot_g_mean_mag", "bp_rp", "ruwe",
            "tentative_parallax_bias", "rv_assumed_sb2",
            "phot_variable_best_class",
        ),
        gotchas=(
            "ESA TAP ADQL boolean predicates require string literals 'true'/'false' (use adql_bool()).",
            "Parallax bias is stored in tentative_parallax_bias (subtract from parallax).",
            "rv_assumed_sb2 lives on gaiadr4.gaia_source (and gaiadr4.all_source_rvs), not nss_two_body_orbit.",
            "non_single_star and has_epoch_* flags moved to gaiadr4.all_source_flags.",
        ),
        column_aliases={
            "teff_gspphot": "teff",
            "logg_gspphot": "logg",
            "mh_gspphot": "mh",
            "ag_gspphot": "ag",
            "pseudocolor": "pseudocolour",
        },
        notes="Main ESA Gaia DR4 astrometric, photometric, and RV catalog (ref_epoch J2017.5).",
    ),
    "gaiadr4.nss_two_body_orbit": TableSchema(
        archive="gaia_dr4",
        table="gaiadr4.nss_two_body_orbit",
        endpoint=GAIA_TAP_SYNC,
        id_col="source_id",
        ra_col="ra",
        dec_col="dec",
        response_format="csv",
        columns=frozenset(
            {
                "solution_id", "source_id", "solution_type",
                "original_solution_types", "subtype", "bit_index",
                "obj_func_value", "gof", "significance", "efficiency", "bic",
                "flags", "correlations", "astrometric_n_obs_al",
                "astrometric_n_good_obs_al", "ra", "ra_error", "dec", "dec_error",
                "parallax", "parallax_error", "pmra", "pmra_error", "pmdec",
                "pmdec_error", "period", "period_error", "t_periastron",
                "t_periastron_error", "eccentricity", "eccentricity_error",
                "inclination", "inclination_error", "arg_periastron",
                "arg_periastron_error", "pos_ascending_node",
                "pos_ascending_node_error", "semi_major_axis",
                "semi_major_axis_error", "a_thiele_innes", "a_thiele_innes_error",
                "b_thiele_innes", "b_thiele_innes_error", "f_thiele_innes",
                "f_thiele_innes_error", "g_thiele_innes", "g_thiele_innes_error",
                "astrometric_jitter", "astrometric_jitter_error", "ref_flux_g",
                "flux_factor_cms_vim", "flux_factor_cms_vim_error",
                "tuwe_uncertainty_rescaled", "tuwe", "rv_used",
                "rv_used_in_astrometry", "rv_n_obs_primary",
                "rv_n_good_obs_primary", "rv_n_obs_secondary",
                "rv_n_good_obs_secondary", "center_of_mass_velocity",
                "center_of_mass_velocity_error", "semi_amplitude_primary",
                "semi_amplitude_primary_error", "semi_amplitude_secondary",
                "semi_amplitude_secondary_error", "velocity_scan_angle_sine1",
                "velocity_scan_angle_sine1_error", "velocity_scan_angle_cosine1",
                "velocity_scan_angle_cosine1_error", "velocity_scan_angle_sine2",
                "velocity_scan_angle_sine2_error", "velocity_scan_angle_cosine2",
                "velocity_scan_angle_cosine2_error", "largest_gap_in_phase",
                "conf_spectro_period", "f_statistics", "mass_function",
                "sb2_orth_corr_coeff", "n_sucessive_empty_bins",
                "n_edge_observations", "n_significant_periods",
                "highest_peaks_ratio", "bootstrap_probability", "phot_g_n_obs",
                "phot_g_n_good_obs", "esinw", "esinw_error", "ecosw",
                "ecosw_error", "mass_ratio", "mass_ratio_error",
                "fill_factor_primary", "fill_factor_primary_error",
                "fill_factor_secondary", "fill_factor_secondary_error",
                "temperature_primary", "temperature_primary_error",
                "temperature_secondary", "temperature_secondary_error",
                "temperature_ratio", "temperature_ratio_error",
                "temperature_ratio_definition", "r_pole_sum", "r_l1_point_sum",
                "r_sphere_sum", "eclipse_time_primary", "eclipse_time_secondary",
                "eclipse_duration_primary", "eclipse_duration_secondary",
                "g_luminosity_ratio", "g_rank", "bp_rank", "rp_rank",
            }
        ),
        default_select=(
            "source_id", "solution_type", "period", "period_error",
            "eccentricity", "semi_major_axis", "semi_amplitude_primary",
            "significance", "gof", "largest_gap_in_phase",
            "highest_peaks_ratio", "bootstrap_probability",
        ),
        gotchas=(
            "Model column is solution_type (NOT nss_solution_type as in Gaia DR3).",
            "highest_peaks_ratio is returned in CSV as a stringified array/tuple such as '(1.956746, NaN)' — parse with parse_gaia_array().",
            "Note ESA spelling n_sucessive_empty_bins (single 'c').",
            "ADQL booleans (e.g. tuwe_uncertainty_rescaled) require string literals 'true'/'false'.",
            "Roughly 26% of rows (SB1, SB2, EclipsingBinary) have NULL ra/dec; cone-search gaiadr4.gaia_source and join on source_id.",
            "EclipsingBinary rows use significance = 0.0 as a placeholder; rv_assumed_sb2 lives on gaiadr4.gaia_source.",
        ),
        column_aliases={
            "nss_solution_type": "solution_type",
            "n_successive_empty_bins": "n_sucessive_empty_bins",
        },
        notes="Gaia DR4 Non-Single Star two-body orbital solutions.",
    ),
    "gaiadr4.nss_masses": TableSchema(
        archive="gaia_dr4",
        table="gaiadr4.nss_masses",
        endpoint=GAIA_TAP_SYNC,
        id_col="source_id",
        ra_col=None,
        dec_col=None,
        response_format="csv",
        columns=frozenset(
            {
                "solution_id", "source_id", "m1", "m1_lower", "m1_upper",
                "m2", "m2_lower", "m2_upper", "fluxratio", "fluxratio_lower",
                "fluxratio_upper", "combination_method", "m1_ref", "flag",
                "exoplanet_candidate_hrd_proba", "lowmass_candidate_hrd_proba",
                "correlations",
            }
        ),
        default_select=(
            "source_id", "m1", "m1_lower", "m1_upper", "m2", "m2_lower",
            "m2_upper", "fluxratio", "combination_method", "flag",
        ),
        gotchas=(
            "No ra/dec columns — join on source_id against gaiadr4.gaia_source or gaiadr4.nss_two_body_orbit.",
        ),
        notes="Gaia DR4 binary component masses and G-band flux ratios.",
    ),
    "gaiadr4.nss_vim_fl": TableSchema(
        archive="gaia_dr4",
        table="gaiadr4.nss_vim_fl",
        endpoint=GAIA_TAP_SYNC,
        id_col="source_id",
        ra_col="ra",
        dec_col="dec",
        response_format="csv",
        columns=frozenset(
            {
                "solution_id", "source_id", "solution_type", "correlations",
                "obj_func_value", "gof", "significance", "efficiency", "flags",
                "rv_used", "astrometric_jitter", "astrometric_n_obs_al",
                "astrometric_n_good_obs_al", "ra", "ra_error", "dec", "dec_error",
                "parallax", "parallax_error", "pmra", "pmra_error", "pmdec",
                "pmdec_error", "ref_flux_g", "vim_d_ra", "vim_d_ra_error",
                "vim_d_dec", "vim_d_dec_error", "derivative_vim_d_ra",
                "derivative_vim_d_ra_error", "derivative_vim_d_dec",
                "derivative_vim_d_dec_error", "tuwe", "tuwe_uncertainty_rescaled",
            }
        ),
        default_select=(
            "source_id", "solution_type", "ra", "dec", "significance", "gof",
            "vim_d_ra", "vim_d_dec", "tuwe",
        ),
        gotchas=(
            "ADQL booleans (tuwe_uncertainty_rescaled) require string literals 'true'/'false'.",
        ),
        notes="Gaia DR4 Variability-Induced Mover (fixed-linear) astrometric solutions.",
    ),
    "gaiadr4.nss_acceleration_astro": TableSchema(
        archive="gaia_dr4",
        table="gaiadr4.nss_acceleration_astro",
        endpoint=GAIA_TAP_SYNC,
        id_col="source_id",
        ra_col="ra",
        dec_col="dec",
        response_format="csv",
        columns=frozenset(
            {
                "solution_id", "source_id", "solution_type", "correlations",
                "obj_func_value", "gof", "significance", "efficiency", "flags",
                "rv_used", "astrometric_jitter", "rv_used_in_astrometry",
                "astrometric_n_obs_al", "astrometric_n_good_obs_al", "ra",
                "ra_error", "dec", "dec_error", "parallax", "parallax_error",
                "pmra", "pmra_error", "pmdec", "pmdec_error", "pseudocolour",
                "pseudocolour_error", "acceleration_ra", "acceleration_ra_error",
                "acceleration_dec", "acceleration_dec_error",
                "derivative_acceleration_ra", "derivative_acceleration_ra_error",
                "derivative_acceleration_dec", "derivative_acceleration_dec_error",
                "ref_flux_g", "flux_factor_cms_vim", "flux_factor_cms_vim_error",
                "d_ra_var_bary", "d_ra_var_bary_error", "d_dec_var_bary",
                "d_dec_var_bary_error", "pm_ra_var_bary", "pm_ra_var_bary_error",
                "pm_dec_var_bary", "pm_dec_var_bary_error",
                "derivative_acceleration_ra_var",
                "derivative_acceleration_ra_var_error",
                "derivative_acceleration_dec_var",
                "derivative_acceleration_dec_var_error", "acceleration_rho",
                "acceleration_rho_error", "ruwe", "astrometric_chi2_al",
                "astrometric_excess_noise", "matched_observations_used",
                "visibility_periods_available", "visibility_periods_used",
                "astrometric_sigma5d_max", "blended",
                "nu_eff_used_in_astrometry", "tuwe", "tuwe_uncertainty_rescaled",
            }
        ),
        default_select=(
            "source_id", "solution_type", "ra", "dec", "parallax",
            "acceleration_ra", "acceleration_ra_error",
            "acceleration_dec", "acceleration_dec_error",
            "significance", "gof", "ruwe",
        ),
        gotchas=(
            "ADQL booleans (blended, rv_used_in_astrometry, tuwe_uncertainty_rescaled) require string literals 'true'/'false'.",
            "solution_type is 'Acceleration7' (7-parameter constant acceleration) or 'Acceleration9' (9-parameter with jerk derivative).",
        ),
        column_aliases={
            "nss_solution_type": "solution_type",
            "pseudocolor": "pseudocolour",
        },
        notes="Gaia DR4 Non-Single Star astrometric acceleration (7- and 9-parameter) solutions.",
    ),
    "gaiadr4.vari_microlensing": TableSchema(
        archive="gaia_dr4",
        table="gaiadr4.vari_microlensing",
        endpoint=GAIA_TAP_SYNC,
        id_col="source_id",
        ra_col=None,
        dec_col=None,
        response_format="csv",
        columns=frozenset(
            {
                "solution_id", "source_id",
                "paczynski0_g0", "paczynski0_g0_error",
                "paczynski0_bp0", "paczynski0_bp0_error",
                "paczynski0_rp0", "paczynski0_rp0_error",
                "paczynski0_u0", "paczynski0_u0_error",
                "paczynski0_te", "paczynski0_te_error",
                "paczynski0_tmax", "paczynski0_tmax_error",
                "paczynski0_chi2", "paczynski0_chi2_dof",
                "paczynski1_g0", "paczynski1_g0_error",
                "paczynski1_bp0", "paczynski1_bp0_error",
                "paczynski1_rp0", "paczynski1_rp0_error",
                "paczynski1_u0", "paczynski1_u0_error",
                "paczynski1_te", "paczynski1_te_error",
                "paczynski1_tmax", "paczynski1_tmax_error",
                "paczynski1_fs_g", "paczynski1_fs_g_error",
                "paczynski1_fs_bp", "paczynski1_fs_bp_error",
                "paczynski1_fs_rp", "paczynski1_fs_rp_error",
                "paczynski1_chi2", "paczynski1_chi2_dof",
                "paczynski2_g0", "paczynski2_g0_error",
                "paczynski2_bp0", "paczynski2_bp0_error",
                "paczynski2_rp0", "paczynski2_rp0_error",
                "paczynski2_u0", "paczynski2_u0_error",
                "paczynski2_te", "paczynski2_te_error",
                "paczynski2_tmax", "paczynski2_tmax_error",
                "paczynski2_parallax_north", "paczynski2_parallax_north_error",
                "paczynski2_parallax_east", "paczynski2_parallax_east_error",
                "paczynski2_chi2", "paczynski2_chi2_dof",
                "paczynski2_t0_parallax",
                "paczynski3_chi2", "paczynski3_chi2_dof",
                "paczynski3_delta_ra_source", "paczynski3_delta_ra_source_error",
                "paczynski3_delta_dec_source", "paczynski3_delta_dec_source_error",
                "paczynski3_varpi_source", "paczynski3_varpi_source_error",
                "paczynski3_pmra_source", "paczynski3_pmra_source_error",
                "paczynski3_pmdec_source", "paczynski3_pmdec_source_error",
                "paczynski3_einstein_radius", "paczynski3_einstein_radius_error",
                "paczynski3_flag_negative",
            }
        ),
        default_select=(
            "source_id", "paczynski0_g0", "paczynski0_u0", "paczynski0_te",
            "paczynski0_tmax", "paczynski0_chi2_dof",
            "paczynski3_einstein_radius", "paczynski3_einstein_radius_error",
        ),
        gotchas=(
            "Peak epoch column is paczynski0_tmax (and paczynski1_tmax / paczynski2_tmax), NOT t0.",
            "Times are in Gaia BJD - 2455197.5 days (add 55197.0 to approximate MJD).",
            "No ra/dec columns — join on source_id with gaiadr4.gaia_source.",
        ),
        column_aliases={
            "t0": "paczynski0_tmax",
            "paczynski0_t0": "paczynski0_tmax",
            "te": "paczynski0_te",
            "u0": "paczynski0_u0",
        },
        notes="Gaia DR4 photometric and astrometric microlensing fits (Paczynski models 0-3).",
    ),
    "gaiadr4.vari_summary": TableSchema(
        archive="gaia_dr4",
        table="gaiadr4.vari_summary",
        endpoint=GAIA_TAP_SYNC,
        id_col="source_id",
        ra_col=None,
        dec_col=None,
        response_format="csv",
        columns=frozenset(
            {
                "solution_id", "source_id", "num_selected_g_fov",
                "mean_obs_time_g_fov", "time_duration_g_fov", "min_mag_g_fov",
                "max_mag_g_fov", "mean_mag_g_fov", "mean_flux_g_fov",
                "median_mag_g_fov", "median_flux_g_fov", "range_mag_g_fov",
                "trimmed_range_mag_g_fov", "std_dev_mag_g_fov",
                "std_dev_flux_g_fov", "skewness_mag_g_fov", "skewness_flux_g_fov",
                "kurtosis_mag_g_fov", "kurtosis_flux_g_fov", "mad_mag_g_fov",
                "abbe_mag_g_fov", "iqr_mag_g_fov", "stetson_mag_g_fov",
                "std_dev_over_rms_err_mag_g_fov", "outlier_median_g_fov",
                "num_selected_bp", "mean_obs_time_bp", "time_duration_bp",
                "min_mag_bp", "max_mag_bp", "mean_mag_bp", "mean_flux_bp",
                "median_mag_bp", "median_flux_bp", "range_mag_bp",
                "trimmed_range_mag_bp", "std_dev_mag_bp", "std_dev_flux_bp",
                "skewness_mag_bp", "skewness_flux_bp", "kurtosis_mag_bp",
                "kurtosis_flux_bp", "mad_mag_bp", "abbe_mag_bp", "iqr_mag_bp",
                "stetson_mag_bp", "std_dev_over_rms_err_mag_bp",
                "outlier_median_bp", "num_selected_rp", "mean_obs_time_rp",
                "time_duration_rp", "min_mag_rp", "max_mag_rp", "mean_mag_rp",
                "mean_flux_rp", "median_mag_rp", "median_flux_rp", "range_mag_rp",
                "trimmed_range_mag_rp", "std_dev_mag_rp", "std_dev_flux_rp",
                "skewness_mag_rp", "skewness_flux_rp", "kurtosis_mag_rp",
                "kurtosis_flux_rp", "mad_mag_rp", "abbe_mag_rp", "iqr_mag_rp",
                "stetson_mag_rp", "std_dev_over_rms_err_mag_rp",
                "outlier_median_rp", "num_selected_grvs", "mean_obs_time_grvs",
                "time_duration_grvs", "min_mag_grvs", "max_mag_grvs",
                "mean_mag_grvs", "median_mag_grvs", "range_mag_grvs",
                "trimmed_range_mag_grvs", "std_dev_mag_grvs",
                "skewness_mag_grvs", "kurtosis_mag_grvs", "mad_mag_grvs",
                "abbe_mag_grvs", "iqr_mag_grvs", "stetson_mag_grvs",
                "std_dev_over_rms_err_mag_grvs", "outlier_median_grvs",
                "num_selected_gccd", "mean_obs_time_gccd", "time_duration_gccd",
                "min_mag_gccd", "max_mag_gccd", "mean_mag_gccd",
                "median_mag_gccd", "range_mag_gccd", "trimmed_range_mag_gccd",
                "std_dev_mag_gccd", "skewness_mag_gccd", "kurtosis_mag_gccd",
                "mad_mag_gccd", "abbe_mag_gccd", "iqr_mag_gccd",
                "std_dev_over_rms_err_mag_gccd", "outlier_median_gccd",
                "stetson_mag_g_bp", "stetson_mag_g_rp", "stetson_mag_bp_rp",
                "pearson_mag_g_bp", "pearson_mag_g_rp", "pearson_mag_bp_rp",
                "spearman_g_bp", "spearman_g_rp", "spearman_bp_rp",
                "in_vari_classifier_result", "in_vari_classifier_feature",
                "in_vari_gvd_classifier_feature", "in_vari_unsupervised",
                "in_vari_rrlyrae", "in_vari_cepheid", "in_vari_planetary_transit",
                "in_vari_short_timescale", "in_vari_long_period_variable",
                "in_vari_eclipsing_binary", "in_vari_rotation_modulation",
                "in_vari_flaring_star", "in_vari_pms_oscillator", "in_vari_agn",
                "in_vari_yso", "in_vari_microlensing", "in_vari_compact_companion",
            }
        ),
        default_select=(
            "source_id", "num_selected_g_fov", "median_mag_g_fov",
            "range_mag_g_fov", "trimmed_range_mag_g_fov", "std_dev_mag_g_fov",
            "skewness_mag_g_fov", "abbe_mag_g_fov",
        ),
        gotchas=(
            "in_vari_* boolean flags require ADQL string literals 'true'/'false'.",
            "No ra/dec columns — join on source_id.",
        ),
        notes="Gaia DR4 photometric variability summary statistics across G, BP, RP, GRVS.",
    ),
    "gaiadr4.vari_classifier_result": TableSchema(
        archive="gaia_dr4",
        table="gaiadr4.vari_classifier_result",
        endpoint=GAIA_TAP_SYNC,
        id_col="source_id",
        ra_col=None,
        dec_col=None,
        response_format="csv",
        columns=frozenset(
            {
                "solution_id", "source_id", "classifier_name",
                "classifier_best_class_name", "classifier_best_class_prob",
                "used_in_training", "prob_acep", "prob_acv", "prob_acyg",
                "prob_agn", "prob_arrd", "prob_bcep", "prob_be_gcas", "prob_blap",
                "prob_blazar", "prob_cep", "prob_cp", "prob_cv", "prob_dcep",
                "prob_dsct_sxphe", "prob_ea_eb", "prob_ecl", "prob_ell",
                "prob_ep", "prob_ew", "prob_galaxy", "prob_gdor", "prob_hb",
                "prob_l", "prob_lpv", "prob_m", "prob_microlensing", "prob_n",
                "prob_other", "prob_rcb", "prob_rr", "prob_rrab", "prob_rrc",
                "prob_rrd", "prob_rs", "prob_rv", "prob_s", "prob_sdb",
                "prob_sdor", "prob_sn", "prob_solarlike", "prob_spb",
                "prob_sxari", "prob_syst", "prob_t2cep", "prob_wd", "prob_wr",
                "prob_yso", "prob_zzlep",
            }
        ),
        default_select=(
            "source_id", "classifier_best_class_name",
            "classifier_best_class_prob", "prob_cv", "prob_agn", "prob_ecl",
            "prob_microlensing",
        ),
        gotchas=(
            "Class name column is classifier_best_class_name (NOT best_class_name as in Gaia DR3).",
            "used_in_training requires ADQL string boolean 'true'/'false'.",
        ),
        column_aliases={
            "best_class_name": "classifier_best_class_name",
            "best_class_score": "classifier_best_class_prob",
        },
        notes="Gaia DR4 supervised variability classification probabilities.",
    ),
    "gaiadr4.grav_lens_component": TableSchema(
        archive="gaia_dr4",
        table="gaiadr4.grav_lens_component",
        endpoint=GAIA_TAP_SYNC,
        id_col="lens_source_id",
        ra_col="ra",
        dec_col="dec",
        response_format="csv",
        columns=frozenset(
            {
                "solution_id", "lens_source_id", "source_id", "designation",
                "name", "flag", "n_components", "component_id", "n_obs",
                "component_flag", "ra", "ra_std", "dec", "dec_std", "g_flux",
                "g_flux_error", "g_mag", "g_mag_std", "bp_flux", "bp_flux_error",
                "rp_flux", "rp_flux_error", "raw_g_flux", "raw_g_flux_error",
                "raw_g_mag", "matched_source_id", "matched_distance",
                "hesiod_score_mean", "hesiod_score_mode", "hesiod_score_std",
                "is_quasar",
            }
        ),
        default_select=(
            "lens_source_id", "component_id", "n_components", "ra", "dec",
            "g_mag", "matched_source_id", "matched_distance",
            "hesiod_score_mean", "is_quasar",
        ),
        gotchas=(
            "component_id is 1-indexed (1, 2, ..., n_components), NOT 0-indexed.",
            "System primary key is lens_source_id; matched_source_id links each resolved component to gaiadr4.gaia_source.",
            "is_quasar is a boolean column requiring ADQL 'true'/'false'.",
        ),
        notes="Per-component photometry and astrometry for Gaia DR4 gravitational lens candidates.",
    ),
    "gaiadr4.grav_lens_combination": TableSchema(
        archive="gaia_dr4",
        table="gaiadr4.grav_lens_combination",
        endpoint=GAIA_TAP_SYNC,
        id_col="lens_source_id",
        ra_col=None,
        dec_col=None,
        response_format="csv",
        columns=frozenset(
            {
                "solution_id", "name", "lens_source_id", "flag", "n_components",
                "components", "chi2r", "dof", "gof", "wasserstein_distance",
            }
        ),
        default_select=(
            "lens_source_id", "name", "n_components", "components",
            "chi2r", "dof", "gof", "wasserstein_distance",
        ),
        gotchas=(
            "Spectral similarity metrics are chi2r and wasserstein_distance (not chi2r_xp / wasserstein_xp).",
            "No ra/dec columns — join on lens_source_id with gaiadr4.grav_lens_component.",
        ),
        column_aliases={
            "chi2r_xp": "chi2r",
            "wasserstein_xp": "wasserstein_distance",
        },
        notes="Gaia DR4 pairwise/multiplet gravitational-lens spectral similarity metrics.",
    ),
    "gaiadr4.qso_candidates": TableSchema(
        archive="gaia_dr4",
        table="gaiadr4.qso_candidates",
        endpoint=GAIA_TAP_SYNC,
        id_col="source_id",
        ra_col=None,
        dec_col=None,
        response_format="csv",
        columns=frozenset(
            {
                "solution_id", "source_id", "gaia_crf_source",
                "vari_best_class_name", "vari_best_class_prob",
                "fractional_variability_g", "structure_function_index",
                "structure_function_index_scatter", "qso_variability",
                "non_qso_variability", "vari_agn_membership_score",
                "classprob_dsc_combmod_quasar", "classprob_dsc_combmod_galaxy",
                "classlabel_dsc", "classlabel_dsc_alpha", "classlabel_dsc_supp",
                "classlabel_dsc_allos", "classlabel_dsc_spec",
                "classlabel_dsc_spec_supp", "classlabel_dsc_joint", "flags_dsc",
                "classlabel_oa", "classlabel_uca", "redshift_qsoc",
                "redshift_qsoc_lower", "redshift_qsoc_upper",
                "redshiftalt_qsoc", "redshiftalt_qsoc_lower",
                "redshiftalt_qsoc_upper", "redshift_qsoc_logprob",
                "redshiftalt_qsoc_logprob", "redshift_qsoc_prob",
                "redshiftalt_qsoc_prob", "ccfratio_qsoc", "zscore_qsoc",
                "flags_qsoc", "gmag_qsoc", "gmag_qsoc_lower", "gmag_qsoc_upper",
                "n_transits_af", "n_transits_sm", "angular_coverage_af",
                "angular_coverage_sm", "intensity_quasar",
                "intensity_quasar_error", "intensity_hostgalaxy",
                "intensity_hostgalaxy_error", "radius_hostgalaxy",
                "radius_hostgalaxy_error", "n_sersic", "n_sersic_error",
                "ellipticity_hostgalaxy", "ellipticity_hostgalaxy_error",
                "posangle_hostgalaxy", "posangle_hostgalaxy_error",
                "host_galaxy_detected", "l2_norm", "host_galaxy_flag",
                "source_selection_flags",
            }
        ),
        default_select=(
            "source_id", "redshift_qsoc", "redshift_qsoc_prob",
            "classprob_dsc_combmod_quasar", "vari_agn_membership_score",
            "host_galaxy_detected",
        ),
        gotchas=(
            "No ra/dec columns — join on source_id with gaiadr4.gaia_source.",
            "gaia_crf_source and host_galaxy_detected require ADQL string booleans 'true'/'false'.",
        ),
        notes="Gaia DR4 quasar candidates, QSOC redshifts, and host morphology fits.",
    ),
    "gaiadr4.bh_two_body_orbit": TableSchema(
        archive="gaia_dr4",
        table="gaiadr4.bh_two_body_orbit",
        endpoint=GAIA_TAP_SYNC,
        id_col="source_id",
        ra_col="ra",
        dec_col="dec",
        response_format="csv",
        columns=frozenset(
            {
                "gaia_black_hole_candidate_id", "gaia_black_hole_name",
                "confidence_level", "refute_reason", "source_id",
                "special_solution_flag", "solution_type", "subtype", "bit_index",
                "obj_func_value", "gof", "significance", "correlations",
                "ra", "ra_error", "dec", "dec_error", "parallax",
                "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error",
                "period", "period_error", "t_periastron", "t_periastron_error",
                "eccentricity", "eccentricity_error", "inclination",
                "inclination_error", "arg_periastron", "arg_periastron_error",
                "pos_ascending_node", "pos_ascending_node_error",
                "semi_major_axis", "semi_major_axis_error",
                "center_of_mass_velocity", "center_of_mass_velocity_error",
                "semi_amplitude_primary", "semi_amplitude_primary_error",
                "astrometric_jitter", "tuwe_uncertainty_rescaled", "tuwe",
                "rv_used", "rv_used_in_astrometry", "mass_function_astro",
                "mass_function_astro_upper", "mass_function_astro_lower",
                "mass_function_spectro", "mass_function_spectro_upper",
                "mass_function_spectro_lower", "m1", "m1_lower", "m1_upper",
                "m2", "m2_lower", "m2_upper", "fluxratio", "fluxratio_lower",
                "fluxratio_upper", "combination_method", "m1_ref", "m2_ref",
                "phot_g_mean_mag", "bp_rp", "ag", "abp", "arp", "a0_ref",
                "abs_g_mag", "abs_g_mag_dereddened", "bp_rp_dereddened",
                "tentative_parallax_bias", "notes",
            }
        ),
        default_select=(
            "source_id", "gaia_black_hole_name", "gaia_black_hole_candidate_id",
            "confidence_level", "ra", "dec", "period", "m1", "m2", "fluxratio",
        ),
        gotchas=(
            "special_solution_flag and tuwe_uncertainty_rescaled require ADQL 'true'/'false'.",
        ),
        notes="Curated Gaia DR4 black-hole two-body orbital candidates.",
    ),
    "gaiadr4.gaia_exoplanet_candidates": TableSchema(
        archive="gaia_dr4",
        table="gaiadr4.gaia_exoplanet_candidates",
        endpoint=GAIA_TAP_SYNC,
        id_col="source_id",
        ra_col=None,
        dec_col=None,
        response_format="csv",
        columns=frozenset(
            {
                "source_id", "gaia_confirmed_id", "comments",
                "gaia_candidate_id", "known_system", "origin", "solution_type",
            }
        ),
        default_select=(
            "source_id", "gaia_candidate_id", "gaia_confirmed_id",
            "known_system", "solution_type", "origin",
        ),
        gotchas=(
            "No ra/dec columns — resolve nearby source_ids in gaiadr4.gaia_source first, then filter with source_id IN (...).",
            "known_system requires ADQL string boolean 'true'/'false'.",
        ),
        notes="Gaia DR4 astrometric and transit exoplanet candidates.",
    ),
    "gaiadr4.science_alerts": TableSchema(
        archive="gaia_dr4",
        table="gaiadr4.science_alerts",
        endpoint=GAIA_TAP_SYNC,
        id_col="source_id",
        ra_col=None,
        dec_col=None,
        response_format="csv",
        columns=frozenset({"source_id", "transit_id", "name", "solution_id"}),
        default_select=("source_id", "name", "transit_id"),
        gotchas=(
            "Only 4 columns (no ra/dec) — resolve source_id from gaiadr4.gaia_source before querying.",
        ),
        notes="Gaia Science Alerts cross-index linked to DR4 source_ids (e.g. Gaia19byg).",
    ),
    # ===================== HEASARC Xamin TAP =====================
    "erass1main": TableSchema(
        archive="heasarc",
        table="erass1main",
        endpoint=HEASARC_TAP_SYNC,
        id_col="name",
        ra_col="ra",
        dec_col="dec",
        response_format="votable",
        columns=frozenset(
            {
                "DataLinkID", "name", "detuid", "skyfield_number",
                "skyfield_source_number", "source_number", "hard_source_number",
                "cluster_id", "ra", "dec", "lii", "bii", "ra_raw", "dec_raw",
                "ra_neg_err", "ra_pos_err", "dec_neg_err", "dec_pos_err",
                "error_radius", "error_radius_raw", "time_onaxis", "time",
                "end_time", "source_extent", "source_extent_error",
                "extent_likelihood", "b0_detect_likelihood",
                "b1_counts", "b1_counts_error", "b1_count_rate",
                "b1_count_rate_error", "b1_flux", "b1_flux_error",
                "b1_bkg_counts", "b1_exposure", "b1_eef",
                "p1_detect_likelihood", "p1_counts", "p1_flux", "p1_flux_error",
                "p2_detect_likelihood", "p2_counts", "p2_flux", "p2_flux_error",
                "p3_detect_likelihood", "p3_counts", "p3_flux", "p3_flux_error",
                "p4_detect_likelihood", "p4_counts", "p4_flux", "p4_flux_error",
                "p5_detect_likelihood", "p5_counts", "p5_flux", "p5_flux_error",
                "optical_flag",
            }
        ),
        default_select=(
            "name", "detuid", "ra", "dec", "error_radius",
            "b0_detect_likelihood", "b1_counts", "b1_flux", "b1_flux_error",
            "b1_exposure", "extent_likelihood",
        ),
        gotchas=(
            "0.2-2.3 keV net counts column is b1_counts, NOT b0_counts (b0_counts only exists in erass1hard).",
            "Detection likelihood is b0_detect_likelihood (paired with b1_counts/b1_flux).",
            "HEASARC Xamin TAP rejects FORMAT=csv with Unsupported format: csv — use VOTable.",
        ),
        column_aliases={
            "b0_counts": "b1_counts",
            "b0_flux": "b1_flux",
            "b0_count_rate": "b1_count_rate",
        },
        notes="SRG/eROSITA eRASS1 Main 0.2-2.3 keV X-ray catalog on HEASARC.",
    ),
    "erass1hard": TableSchema(
        archive="heasarc",
        table="erass1hard",
        endpoint=HEASARC_TAP_SYNC,
        id_col="name",
        ra_col="ra",
        dec_col="dec",
        response_format="votable",
        columns=frozenset(
            {
                "DataLinkID", "name", "detuid", "skyfield_number",
                "skyfield_source_number", "source_number", "main_source_number",
                "cluster_id", "ra", "dec", "lii", "bii", "error_radius",
                "source_extent", "extent_likelihood",
                "b0_counts", "b0_counts_error", "b0_count_rate", "b0_flux",
                "b0_flux_error", "b0_detect_likelihood", "b0_bkg_counts",
                "b1_counts", "b1_counts_error", "b1_count_rate", "b1_flux",
                "b1_detect_likelihood", "b1_exposure",
                "b2_counts", "b2_counts_error", "b2_count_rate", "b2_flux",
                "b2_detect_likelihood", "b2_exposure",
                "b3_counts", "b3_counts_error", "b3_count_rate", "b3_flux",
                "b3_detect_likelihood", "b3_exposure",
            }
        ),
        default_select=(
            "name", "detuid", "ra", "dec", "error_radius",
            "b0_detect_likelihood", "b0_counts", "b0_flux",
            "b1_counts", "b2_counts", "b3_counts",
        ),
        gotchas=(
            "HEASARC Xamin TAP requires VOTable output (FORMAT=csv is unsupported).",
        ),
        notes="SRG/eROSITA eRASS1 Hard 2.3-5.0 keV X-ray catalog on HEASARC.",
    ),
    "swift2sxps": TableSchema(
        archive="heasarc",
        table="swift2sxps",
        endpoint=HEASARC_TAP_SYNC,
        id_col="name",
        ra_col="ra",
        dec_col="dec",
        response_format="votable",
        columns=frozenset(
            {
                "__row", "source_number", "name", "ra", "dec", "lii", "bii",
                "error_radius", "trackers_flag", "off_axis", "exposure",
                "time", "end_time", "num_obs", "detect_flag", "field_flag",
                "optical_load", "stray_flag", "bright_flag", "alias_flag",
                "alias_list", "count_rate_fb", "count_rate_fb_pos_err",
                "count_rate_fb_neg_err", "count_rate_sb", "count_rate_mb",
                "count_rate_hb", "hardness_ratio_1", "hardness_ratio_2",
                "count_fb", "count_sb", "count_mb", "count_hb",
                "pow_flux_a", "cat_allwise_flag", "cat_2mass_flag",
            }
        ),
        default_select=(
            "name", "ra", "dec", "error_radius", "exposure",
            "count_rate_fb", "count_rate_sb", "count_rate_hb",
            "hardness_ratio_1", "hardness_ratio_2", "detect_flag",
        ),
        gotchas=(
            "Hardness ratio columns are hardness_ratio_1 / hardness_ratio_2 (not hr1/hr2 in default schema).",
            "HEASARC Xamin TAP requires VOTable output.",
        ),
        column_aliases={
            "hr1": "hardness_ratio_1",
            "hr2": "hardness_ratio_2",
        },
        notes="Swift-XRT 2SXPS point-source X-ray catalog on HEASARC.",
    ),
    "atnfpulsar": TableSchema(
        archive="heasarc",
        table="atnfpulsar",
        endpoint=HEASARC_TAP_SYNC,
        id_col="name",
        ra_col="ra",
        dec_col="dec",
        response_format="votable",
        columns=frozenset(
            {
                "__row", "name", "alt_name", "ref_names", "ra", "ra_error",
                "dec", "dec_error", "pm_ra", "pm_ra_error", "pm_dec",
                "pm_dec_error", "parallax", "parallax_error", "position_epoch",
                "lii", "bii", "period", "period_error", "period_dot",
                "period_dot_error", "nu", "nu_error", "nu_dot", "nu_dot_error",
                "period_epoch", "dm", "dm_error", "rm", "rm_error",
                "pulse_width_50", "pulse_width_10", "flux_400_mhz",
                "flux_1400_mhz", "flux_2000_mhz", "spect_index",
                "binary_model", "t0", "t0_error",
            }
        ),
        default_select=(
            "name", "alt_name", "ra", "dec", "period", "period_dot",
            "dm", "flux_1400_mhz", "binary_model",
        ),
        gotchas=(
            "Proper motion columns use underscores: pm_ra, pm_dec (not pmra, pmdec).",
            "HEASARC Xamin TAP requires VOTable output.",
        ),
        column_aliases={"pmra": "pm_ra", "pmdec": "pm_dec"},
        notes="ATNF Pulsar Catalogue mirrored on HEASARC.",
    ),
    # ===================== IRSA NEOWISE & AllWISE =====================
    "neowiser_p1bs_psd": TableSchema(
        archive="irsa",
        table="neowiser_p1bs_psd",
        endpoint=IRSA_TAP_SYNC,
        id_col="source_id",
        ra_col="ra",
        dec_col="dec",
        response_format="csv",
        columns=frozenset(
            {
                "ra", "dec", "mjd", "w1mpro", "w1sigmpro", "w1snr",
                "w2mpro", "w2sigmpro", "w2snr", "qual_frame", "qi_fact",
                "saa_sep", "moon_masked", "cc_flags", "ph_qual",
                "nb", "na", "w1rchi2", "w2rchi2", "scan_id", "frame_num",
            }
        ),
        default_select=(
            "mjd", "ra", "dec", "w1mpro", "w1sigmpro", "w2mpro", "w2sigmpro",
            "qual_frame", "qi_fact", "saa_sep", "moon_masked",
        ),
        gotchas=(
            "Always apply quality gates: qual_frame > 0 AND qi_fact > 0 AND saa_sep > 0.",
            "Filter moon_masked = '00' (CHAR column, not integer) and w1sigmpro IS NOT NULL to reject moon-contaminated frames and upper limits.",
            "Keep cone radii small (<= 5 arcsec) on IRSA TAP because neowiser_p1bs_psd contains >180B single-exposure detections.",
            "IRSA Oracle TAP rejects DISTANCE(POINT(...)) (ORA-01722); build_cone_adql(include_distance=True) emits pure ADQL Haversine without ORDER BY.",
        ),
        notes="NASA NEOWISE-R Single Exposure (L1b) Source Table on IRSA TAP.",
    ),
    "allwise_p3as_psd": TableSchema(
        archive="irsa",
        table="allwise_p3as_psd",
        endpoint=IRSA_TAP_SYNC,
        id_col="designation",
        ra_col="ra",
        dec_col="dec",
        response_format="csv",
        columns=frozenset(
            {
                "designation", "ra", "dec", "sigra", "sigdec",
                "w1mpro", "w1sigmpro", "w1snr", "w2mpro", "w2sigmpro", "w2snr",
                "w3mpro", "w3sigmpro", "w3snr", "w4mpro", "w4sigmpro", "w4snr",
                "cc_flags", "ext_flg", "var_flg", "ph_qual",
                "j_m_2mass", "h_m_2mass", "k_m_2mass",
            }
        ),
        default_select=(
            "designation", "ra", "dec", "w1mpro", "w1sigmpro",
            "w2mpro", "w2sigmpro", "w3mpro", "w4mpro",
            "cc_flags", "ext_flg", "ph_qual",
        ),
        gotchas=(
            "Check cc_flags == '0000' and ext_flg == 0 for uncontaminated point-source photometry.",
            "IRSA Oracle TAP rejects DISTANCE(POINT(...)) (ORA-01722); build_cone_adql(include_distance=True) emits pure ADQL Haversine without ORDER BY.",
        ),
        notes="AllWISE Source Catalog on IRSA TAP.",
    ),
    # ===================== SNAD ZTF v3 =====================
    "snad.ztf_v3": TableSchema(
        archive="snad_ztf",
        table="snad.ztf_v3",
        endpoint=SNAD_ZTF_V3_CIRCLE,
        id_col="oid",
        ra_col="ra",
        dec_col="dec",
        response_format="json",
        columns=frozenset(
            {"oid", "filter", "mjd", "mag", "magerr", "clrcoeff", "catflags", "ra", "dec"}
        ),
        default_select=("oid", "filter", "mjd", "mag", "magerr", "catflags"),
        gotchas=(
            "SNAD ZTF v3 pre-filters catflags == 0 server-side and may omit the catflags field from per-point JSON records.",
            "Response is keyed by ZTF OID string with nested 'meta' and 'lc' arrays; group light curves by oid/filter because each band has its own OID.",
        ),
        notes="SNAD ZTF Data Release v3 cone-search light-curve REST API.",
    ),
    # ===================== DESI DR1 (iron) NERSC =====================
    "desi_dr1.coadd": TableSchema(
        archive="desi_dr1",
        table="desi_dr1.coadd",
        endpoint=DESI_IRON_HEALPIX,
        id_col="TARGETID",
        ra_col="TARGET_RA",
        dec_col="TARGET_DEC",
        response_format="fits-range",
        columns=frozenset(
            {
                "FIBERMAP", "EXP_FIBERMAP",
                "B_WAVELENGTH", "B_FLUX", "B_IVAR", "B_MASK",
                "R_WAVELENGTH", "R_FLUX", "R_IVAR", "R_MASK",
                "Z_WAVELENGTH", "Z_FLUX", "Z_IVAR", "Z_MASK",
            }
        ),
        default_select=(
            "FIBERMAP", "EXP_FIBERMAP",
            "B_WAVELENGTH", "B_FLUX", "B_IVAR", "B_MASK",
            "R_WAVELENGTH", "R_FLUX", "R_IVAR", "R_MASK",
            "Z_WAVELENGTH", "Z_FLUX", "Z_IVAR", "Z_MASK",
        ),
        gotchas=(
            "URL layout: {base}/{survey}/{program}/{hp//100}/{hp}/coadd-{survey}-{program}-{hp}.fits.",
            "Use HTTP Range requests on FIBERMAP/EXP_FIBERMAP and target row slices (~0.65 MB vs ~750 MB full file).",
        ),
        notes="DESI DR1 (iron) healpix coadd FITS layout on public NERSC HTTPS.",
    ),
    "desi_dr1.cframe": TableSchema(
        archive="desi_dr1",
        table="desi_dr1.cframe",
        endpoint=DESI_IRON_EXPOSURES,
        id_col="FIBER",
        ra_col="TARGET_RA",
        dec_col="TARGET_DEC",
        response_format="fits.gz",
        columns=frozenset({"WAVELENGTH", "FLUX", "IVAR", "MASK", "FIBERMAP"}),
        default_select=("WAVELENGTH", "FLUX", "IVAR", "MASK"),
        gotchas=(
            "URL layout: {base}/{night}/{expid:08d}/cframe-{arm}{petal}-{expid:08d}.fits.gz.",
            "petal = FIBER // 500 and row index within cframe is fib_in_petal = FIBER % 500.",
            "Arm split: b (<5750 A), r (5750-7600 A), z (>=7600 A).",
        ),
        notes="DESI DR1 (iron) individual-exposure calibrated frame files on NERSC HTTPS.",
    ),
    # ===================== STScI AWS S3 (s3://stpubdata) =====================
    "stpubdata.tess_spoc": TableSchema(
        archive="stpubdata_s3",
        table="stpubdata.tess_spoc",
        endpoint=f"s3://{STSCI_S3_BUCKET}/tess/public/tid",
        id_col="TICID",
        ra_col="RA_OBJ",
        dec_col="DEC_OBJ",
        response_format="fits",
        columns=frozenset(
            {
                "TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "SAP_FLUX",
                "SAP_FLUX_ERR", "SAP_BKG", "QUALITY", "MOM_CENTR1", "MOM_CENTR2",
                "FLUX", "FLUX_BKG",
            }
        ),
        default_select=("TIME", "PDCSAP_FLUX", "SAP_FLUX", "SAP_BKG", "QUALITY"),
        gotchas=(
            "Unsigned S3 prefix: tess/public/tid/s{sector:04d}/{tic16[0:4]}/{tic16[4:8]}/{tic16[8:12]}/{tic16[12:16]}/.",
            "Target Pixel Files share the same prefix and replace _lc.fits with _tp.fits.",
            "Filter cadences with QUALITY == 0.",
        ),
        notes="TESS SPOC 2-minute light curves (_lc.fits) and Target Pixel Files (_tp.fits) on s3://stpubdata.",
    ),
    "stpubdata.tess_spoc_hlsp": TableSchema(
        archive="stpubdata_s3",
        table="stpubdata.tess_spoc_hlsp",
        endpoint=f"s3://{STSCI_S3_BUCKET}/mast/hlsp/tess-spoc",
        id_col="TICID",
        ra_col="RA_OBJ",
        dec_col="DEC_OBJ",
        response_format="fits",
        columns=frozenset(
            {
                "TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "SAP_FLUX",
                "SAP_FLUX_ERR", "SAP_BKG", "QUALITY", "MOM_CENTR1", "MOM_CENTR2",
                "FLUX", "FLUX_BKG",
            }
        ),
        default_select=("TIME", "PDCSAP_FLUX", "SAP_FLUX", "SAP_BKG", "QUALITY"),
        gotchas=(
            "Unsigned S3 prefix is mast/hlsp/tess-spoc/s{sector:04d}/target/{tic16[0:4]}/{tic16[4:8]}/{tic16[8:12]}/{tic16[12:16]}/ (note leading mast/hlsp/ and /target/ segment).",
            "Provides both FFI light curves (_lc.fits) and Target Pixel Files (_tp.fits).",
            "Filter cadences with QUALITY == 0.",
        ),
        notes="HLSP TESS-SPOC FFI light curves (_lc.fits) and Target Pixel Files (_tp.fits) on s3://stpubdata.",
    ),
    "stpubdata.tess_qlp": TableSchema(
        archive="stpubdata_s3",
        table="stpubdata.tess_qlp",
        endpoint=f"s3://{STSCI_S3_BUCKET}/mast/hlsp/qlp",
        id_col="TICID",
        ra_col="RA_OBJ",
        dec_col="DEC_OBJ",
        response_format="fits",
        columns=frozenset(
            {"TIME", "KSPSAP_FLUX", "SAP_FLUX", "SAP_BKG", "QUALITY", "DET_FLUX"}
        ),
        default_select=("TIME", "KSPSAP_FLUX", "SAP_FLUX", "QUALITY"),
        gotchas=(
            "Unsigned S3 prefix is mast/hlsp/qlp/s{sector:04d}/{tic16[0:4]}/{tic16[4:8]}/{tic16[8:12]}/{tic16[12:16]}/ (note leading mast/ prefix).",
            "Files end with _llc.fits. QLP provides FFI light curves only (Target Pixel Files _tp.fits are SPOC-only).",
        ),
        notes="MIT Quick-Look Pipeline (QLP) TESS FFI light curves on s3://stpubdata.",
    ),
    "stpubdata.kepler": TableSchema(
        archive="stpubdata_s3",
        table="stpubdata.kepler",
        endpoint=f"s3://{STSCI_S3_BUCKET}/kepler/public",
        id_col="KEPLERID",
        ra_col="RA_OBJ",
        dec_col="DEC_OBJ",
        response_format="fits",
        columns=frozenset(
            {
                "TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "SAP_FLUX",
                "SAP_FLUX_ERR", "SAP_BKG", "SAP_QUALITY", "MOM_CENTR1", "MOM_CENTR2",
            }
        ),
        default_select=("TIME", "PDCSAP_FLUX", "SAP_FLUX", "SAP_QUALITY"),
        gotchas=(
            "Unsigned S3 prefix: kepler/public/lightcurves/{kic9[0:4]}/{kic9}/ and kepler/public/target_pixel_files/{kic9[0:4]}/{kic9}/.",
            "Kepler quality flag column is SAP_QUALITY (not QUALITY).",
        ),
        column_aliases={"QUALITY": "SAP_QUALITY"},
        notes="Kepler light curves (_llc.fits/_slc.fits) and TPFs on s3://stpubdata.",
    ),
}


# ---------------------------------------------------------------------------
# Schema Lookup, Validation, and Parsing Utilities
# ---------------------------------------------------------------------------


def get_schema(table: str) -> TableSchema:
    """Return the pinned ``TableSchema`` for ``table`` (case-insensitive)."""
    if table in SCHEMAS:
        return SCHEMAS[table]
    lower = table.lower()
    for key, schema in SCHEMAS.items():
        if key.lower() == lower:
            return schema
    known = ", ".join(sorted(SCHEMAS))
    raise KeyError(f"Unknown schema '{table}'. Registered schemas: {known}")


def list_schemas(archive: str | None = None) -> list[str]:
    """List registered schema names, optionally filtered by archive key."""
    if archive is None:
        return sorted(SCHEMAS)
    arch = archive.lower()
    return sorted(k for k, v in SCHEMAS.items() if v.archive.lower() == arch)


def adql_bool(value: bool) -> str:
    """Format a Python boolean as an ESA Gaia TAP-compatible ADQL string literal."""
    return "'true'" if bool(value) else "'false'"


_ARRAY_SPLIT_RE = re.compile(r"[\s,;]+")


def parse_gaia_array(value: Any) -> list[float]:
    """Parse Gaia DR4 CSV array/tuple values like ``'(1.956746, NaN)'`` into floats.

    Handles Python sequences, single scalars, NaN/None strings, and bracketed
    or parenthesized CSV literals emitted by ESA Gaia TAP.
    """
    if value is None:
        return []
    if isinstance(value, (int, float)) or (isinstance(value, numbers.Real) and not isinstance(value, bool)):
        v = float(value)
        return [] if math.isnan(v) else [v]
    if isinstance(value, (list, tuple)):
        out: list[float] = []
        for item in value:
            out.extend(parse_gaia_array(item))
        return out
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        return parse_gaia_array(value.tolist())

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "[]", "()", "{}"}:
        return []
    if (text[0], text[-1]) in {("(", ")"), ("[", "]"), ("{", "}")}:
        text = text[1:-1].strip()
    if not text:
        return []

    tokens = [tok for tok in _ARRAY_SPLIT_RE.split(text) if tok]
    result: list[float] = []
    for tok in tokens:
        low = tok.lower()
        if low in {"nan", "none", "null", "--", ""}:
            result.append(math.nan)
        else:
            result.append(float(tok))
    return result


def validate_columns(table: str, columns: Sequence[str]) -> None:
    """Validate requested column names against a pinned ``TableSchema``.

    Raises ``ValueError`` with targeted alias suggestions when a known gotcha
    column name (such as ``t0`` on ``gaiadr4.vari_microlensing`` or
    ``b0_counts`` on ``erass1main``) is supplied.
    """
    schema = get_schema(table)
    bad: list[str] = []
    for raw in columns:
        col = raw.strip()
        if col == "*" or " AS " in col.upper() or "(" in col:
            continue
        if col in schema.columns:
            continue
        # Match case-insensitively for convenience
        if col.lower() in {c.lower() for c in schema.columns}:
            continue
        suggestion = schema.column_aliases.get(col) or schema.column_aliases.get(col.lower())
        if suggestion:
            bad.append(f"'{col}' (did you mean '{suggestion}'?)")
        else:
            bad.append(f"'{col}'")
    if bad:
        raise ValueError(
            f"Invalid column(s) for {schema.table}: {', '.join(bad)}. "
            f"Gotchas: {' | '.join(schema.gotchas) if schema.gotchas else 'none'}"
        )


def validate_coordinates(
    ra: float,
    dec: float,
    radius_arcsec: float | None = None,
    *,
    allow_wrap_ra: bool = False,
    allow_zero_radius: bool = False,
) -> tuple[float, float]:
    """Validate sky coordinates (and optional cone radius), returning ``(ra, dec)``.

    Raises ``ValueError`` if ``ra``, ``dec``, or ``radius_arcsec`` is boolean,
    non-finite (``NaN``/``Inf``), out of physical range (``dec`` outside
    ``[-90, 90]``, ``ra`` outside ``[0, 360]`` unless ``allow_wrap_ra=True``),
    or non-positive radius.
    """
    if isinstance(ra, bool) or isinstance(dec, bool):
        raise ValueError(f"Coordinates must be numeric degrees, not bool: ra={ra!r}, dec={dec!r}")
    try:
        ra_f = float(ra)
        dec_f = float(dec)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Coordinates must be numeric degrees: ra={ra!r}, dec={dec!r}") from exc

    if not (math.isfinite(ra_f) and math.isfinite(dec_f)):
        raise ValueError(f"Coordinates must be finite: ra={ra_f}, dec={dec_f}")
    if not (-90.0 <= dec_f <= 90.0):
        raise ValueError(f"Declination out of range [-90, 90]: dec={dec_f}")
    if allow_wrap_ra:
        ra_f = ra_f % 360.0
    elif not (0.0 <= ra_f <= 360.0):
        raise ValueError(f"Right ascension out of range [0, 360]: ra={ra_f}")

    if radius_arcsec is not None:
        if isinstance(radius_arcsec, bool):
            raise ValueError(f"radius_arcsec must be numeric, not bool: {radius_arcsec!r}")
        try:
            rad_f = float(radius_arcsec)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"radius_arcsec must be numeric, got {radius_arcsec!r}") from exc
        if not math.isfinite(rad_f):
            raise ValueError(f"radius_arcsec must be finite, got {rad_f}")
        if allow_zero_radius:
            if rad_f < 0.0:
                raise ValueError(f"radius_arcsec must be non-negative, got {rad_f}")
        elif rad_f <= 0.0:
            raise ValueError(f"radius_arcsec must be positive, got {rad_f}")

    return ra_f, dec_f


def parse_tic_id(tic_id: int | str) -> int:
    """Parse an integer or prefixed string TIC identifier (e.g. ``'TIC 100100827'``)."""
    if isinstance(tic_id, bool):
        raise ValueError(f"Invalid TIC identifier: {tic_id!r}")
    if isinstance(tic_id, numbers.Integral):
        val = int(tic_id)
    elif isinstance(tic_id, str):
        cleaned = re.sub(r"^\s*TIC[\s_-]*", "", tic_id.strip(), flags=re.IGNORECASE)
        if not cleaned.isdigit():
            raise ValueError(f"Invalid TIC identifier: {tic_id!r}")
        val = int(cleaned)
    else:
        raise ValueError(f"Invalid TIC identifier: {tic_id!r}")
    if val <= 0:
        raise ValueError(f"TIC identifier must be positive, got {val}")
    return val


# ---------------------------------------------------------------------------
# ADQL & Archive URL Builders
# ---------------------------------------------------------------------------


def build_cone_adql(
    table: str,
    ra: float,
    dec: float,
    radius_arcsec: float,
    columns: Sequence[str] | None = None,
    where: str | None = None,
    top: int | None = None,
    order_by: str | None = None,
    include_distance: bool = False,
    validate: bool = True,
) -> str:
    """Build a schema-validated ADQL cone-search query for a TAP table.

    For IRSA Oracle TAP tables (``archive == 'irsa'``), ``include_distance=True``
    emits a pure ADQL Haversine expression instead of ``DISTANCE(POINT(...))``
    (which IRSA rejects with ``ORA-01722``) and omits automatic ``ORDER BY``
    unless ``order_by`` is explicitly supplied.
    """
    schema = get_schema(table)
    if not schema.ra_col or not schema.dec_col:
        raise ValueError(
            f"Table '{schema.table}' does not expose spatial ra/dec columns. "
            f"{' '.join(schema.gotchas)}"
        )
    ra_f, dec_f = validate_coordinates(ra, dec, radius_arcsec)

    cols = list(columns) if columns is not None else list(schema.default_select)
    if validate:
        validate_columns(schema.table, cols)

    select_items = list(cols)
    if include_distance:
        if schema.archive == "irsa":
            half_deg_rad = math.pi / 360.0
            deg_rad = math.pi / 180.0
            rad_to_arcsec = 206264.80624709636
            select_items.append(
                f"2.0 * ASIN(SQRT("
                f"POWER(SIN(({schema.dec_col} - ({dec_f:.7f})) * {half_deg_rad:.16f}), 2) + "
                f"COS({dec_f:.7f} * {deg_rad:.16f}) * COS({schema.dec_col} * {deg_rad:.16f}) * "
                f"POWER(SIN(({schema.ra_col} - ({ra_f:.7f})) * {half_deg_rad:.16f}), 2)"
                f")) * {rad_to_arcsec:.11f} AS sep_arcsec"
            )
        else:
            select_items.append(
                f"DISTANCE(POINT('ICRS', {schema.ra_col}, {schema.dec_col}), "
                f"POINT('ICRS', {ra_f:.7f}, {dec_f:.7f})) * 3600.0 AS sep_arcsec"
            )

    top_clause = f"TOP {int(top)} " if top is not None else ""
    rad_deg = float(radius_arcsec) / 3600.0
    cone = (
        f"1 = CONTAINS(POINT('ICRS', {schema.ra_col}, {schema.dec_col}), "
        f"CIRCLE('ICRS', {ra_f:.7f}, {dec_f:.7f}, {rad_deg:.7f}))"
    )
    where_clause = f"{cone} AND ({where})" if where else cone
    sql = f"SELECT {top_clause}{', '.join(select_items)} FROM {schema.table} WHERE {where_clause}"
    if order_by:
        sql += f" ORDER BY {order_by}"
    elif include_distance and schema.archive != "irsa":
        sql += " ORDER BY sep_arcsec ASC"
    return sql


def build_id_adql(
    table: str,
    ids: Iterable[int | str],
    id_col: str | None = None,
    columns: Sequence[str] | None = None,
    where: str | None = None,
    top: int | None = None,
    validate: bool = True,
) -> str:
    """Build a schema-validated ADQL ``IN (...)`` lookup query by identifier."""
    schema = get_schema(table)
    key_col = id_col or schema.id_col
    if not key_col:
        raise ValueError(f"Table '{schema.table}' has no default id_col; specify id_col.")

    id_list = list(ids)
    if not id_list:
        raise ValueError("ids must be non-empty.")

    cols = list(columns) if columns is not None else list(schema.default_select)
    if validate:
        validate_columns(schema.table, list(cols) + [key_col])

    formatted_ids: list[str] = []
    for item in id_list:
        if isinstance(item, bool):
            raise ValueError(f"Boolean value is not a valid table identifier: {item!r}")
        if isinstance(item, numbers.Integral):
            formatted_ids.append(str(int(item)))
        elif isinstance(item, numbers.Real):
            val = float(item)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite numeric identifier: {item!r}")
            formatted_ids.append(str(int(val)))
        else:
            escaped = str(item).replace("'", "''")
            formatted_ids.append(f"'{escaped}'")

    top_clause = f"TOP {int(top)} " if top is not None else ""
    pred = f"{key_col} IN ({', '.join(formatted_ids)})"
    where_clause = f"{pred} AND ({where})" if where else pred
    return f"SELECT {top_clause}{', '.join(cols)} FROM {schema.table} WHERE {where_clause}"


def desi_coadd_url(survey: str, program: str, healpix: int) -> str:
    """Return the public NERSC DESI DR1 (iron) healpix coadd FITS URL."""
    hp = int(healpix)
    return (
        f"{DESI_IRON_HEALPIX}/{survey.strip()}/{program.strip()}/"
        f"{hp // 100}/{hp}/coadd-{survey.strip()}-{program.strip()}-{hp}.fits"
    )


def desi_cframe_url(night: int, expid: int, arm: str, petal: int) -> str:
    """Return the public NERSC DESI DR1 (iron) individual-exposure cframe URL."""
    arm_c = arm.strip().lower()
    if arm_c not in {"b", "r", "z"}:
        raise ValueError(f"DESI arm must be 'b', 'r', or 'z', got '{arm}'")
    return (
        f"{DESI_IRON_EXPOSURES}/{int(night)}/{int(expid):08d}/"
        f"cframe-{arm_c}{int(petal)}-{int(expid):08d}.fits.gz"
    )


def desi_arm_for_wavelength(wavelength_angstrom: float) -> str:
    """Return the DESI spectrograph arm ('b', 'r', or 'z') covering a wavelength."""
    if wavelength_angstrom < 5750.0:
        return "b"
    if wavelength_angstrom < 7600.0:
        return "r"
    return "z"


def stpubdata_tess_prefix(tic_id: int | str, sector: int, pipeline: str = "spoc") -> str:
    """Return the S3 key prefix on ``s3://stpubdata`` for a TESS TIC/sector."""
    tic_num = parse_tic_id(tic_id)
    sec_num = int(sector)
    if sec_num <= 0:
        raise ValueError(f"TESS sector must be positive, got {sector}")
    tic16 = f"{tic_num:016d}"
    sec4 = f"s{sec_num:04d}"
    pipe = pipeline.strip().lower().replace("_", "-")
    if pipe == "spoc":
        return f"tess/public/tid/{sec4}/{tic16[0:4]}/{tic16[4:8]}/{tic16[8:12]}/{tic16[12:16]}/"
    if pipe == "tess-spoc":
        return f"mast/hlsp/tess-spoc/{sec4}/target/{tic16[0:4]}/{tic16[4:8]}/{tic16[8:12]}/{tic16[12:16]}/"
    if pipe == "qlp":
        return f"mast/hlsp/qlp/{sec4}/{tic16[0:4]}/{tic16[4:8]}/{tic16[8:12]}/{tic16[12:16]}/"
    raise ValueError(
        f"Unsupported TESS S3 pipeline '{pipeline}'; expected 'spoc', 'tess-spoc', or 'qlp'."
    )


def stpubdata_kepler_prefix(kic_id: int, product: str = "lightcurves") -> str:
    """Return the S3 key prefix on ``s3://stpubdata`` for a Kepler KIC target."""
    kic9 = f"{int(kic_id):09d}"
    prod = product.strip().lower()
    if prod in {"lc", "lightcurve", "lightcurves"}:
        return f"kepler/public/lightcurves/{kic9[0:4]}/{kic9}/"
    if prod in {"tp", "tpf", "target_pixel_files"}:
        return f"kepler/public/target_pixel_files/{kic9[0:4]}/{kic9}/"
    raise ValueError(
        f"Unsupported Kepler product '{product}'; expected 'lightcurves' or 'target_pixel_files'."
    )


__all__ = [
    "ALERCE_ZTF_OBJECTS",
    "ARXIV_API",
    "CDS_HIPS2FITS_URL",
    "CDS_SESAME_URL",
    "DESI_IRON_BASE",
    "DESI_IRON_EXPOSURES",
    "DESI_IRON_HEALPIX",
    "GAIA_TAP_ASYNC",
    "GAIA_TAP_SYNC",
    "HEASARC_TAP_SYNC",
    "IRSA_TAP_SYNC",
    "LEGACY_CUTOUT_URL",
    "NED_TAP_SYNC",
    "OPENALEX_WORKS",
    "SCHEMAS",
    "SIMBAD_TAP_ENDPOINTS",
    "SNAD_ZTF_V3_CIRCLE",
    "STSCI_S3_BUCKET",
    "STSCI_S3_HTTP_BASE",
    "TableSchema",
    "VIZIER_ASU_ENDPOINTS",
    "adql_bool",
    "build_cone_adql",
    "build_id_adql",
    "desi_arm_for_wavelength",
    "desi_cframe_url",
    "desi_coadd_url",
    "get_schema",
    "list_schemas",
    "parse_gaia_array",
    "parse_tic_id",
    "stpubdata_kepler_prefix",
    "stpubdata_tess_prefix",
    "validate_columns",
    "validate_coordinates",
]
