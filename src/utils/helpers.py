"""
MatRisk AI — Shared utility functions.
Covers logging, config loading, physics validation, and metrics.
"""
import yaml
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str = "configs/config.yaml") -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ── Physics constraint checkers ──────────────────────────────────────────────

def check_elastic_consistency(E: np.ndarray, K: np.ndarray,
                               G: np.ndarray, nu: np.ndarray,
                               tol: float = 0.10) -> np.ndarray:
    """
    Elastic consistency: E = 2G(1+ν) = 3K(1−2ν).
    Returns boolean mask — True where BOTH relations hold within tol.
    """
    E_from_G = 2 * G * (1 + nu)
    E_from_K = 3 * K * (1 - 2 * nu)
    rel_err_G = np.abs(E - E_from_G) / (np.abs(E) + 1e-9)
    rel_err_K = np.abs(E - E_from_K) / (np.abs(E) + 1e-9)
    return (rel_err_G < tol) & (rel_err_K < tol)


def check_poisson_bounds(nu: np.ndarray) -> np.ndarray:
    """Poisson's ratio must satisfy −1 < ν < 0.5."""
    return (nu > -1.0) & (nu < 0.5)


def check_positivity(K: np.ndarray, G: np.ndarray,
                     density: np.ndarray) -> np.ndarray:
    """Bulk modulus, shear modulus, and density must be positive."""
    return (K > 0) & (G > 0) & (density > 0)


def check_stability(formation_energy: np.ndarray,
                    is_stable: np.ndarray) -> np.ndarray:
    """Stable materials must have formation_energy < 0."""
    stable_mask = is_stable == 1
    valid = np.ones(len(formation_energy), dtype=bool)
    valid[stable_mask] = formation_energy[stable_mask] < 0
    return valid


def physics_compliance_report(df: pd.DataFrame) -> Dict:
    """
    Run all physics checks on a DataFrame of material predictions.
    Returns compliance rates and a combined valid mask.
    """
    K = df["bulk_modulus_GPa"].values
    G = df["shear_modulus_GPa"].values
    nu = df["poisson_ratio"].values
    rho = df["density_g_cm3"].values
    Ef = df["formation_energy_per_atom_eV"].values
    is_stable = df.get("is_stable", pd.Series(np.zeros(len(df)))).values

    # Compute E from G and nu for consistency check
    E = 2 * G * (1 + nu)

    elastic_ok = check_elastic_consistency(E, K, G, nu)
    poisson_ok = check_poisson_bounds(nu)
    positivity_ok = check_positivity(K, G, rho)
    stability_ok = check_stability(Ef, is_stable)

    all_ok = elastic_ok & poisson_ok & positivity_ok & stability_ok

    report = {
        "elastic_consistency_pct": elastic_ok.mean() * 100,
        "poisson_bounds_pct": poisson_ok.mean() * 100,
        "positivity_pct": positivity_ok.mean() * 100,
        "stability_pct": stability_ok.mean() * 100,
        "overall_compliance_pct": all_ok.mean() * 100,
        "n_samples": len(df),
        "n_valid": all_ok.sum(),
    }
    return report


# ── Financial metrics ─────────────────────────────────────────────────────────

def sharpe_ratio(returns: np.ndarray, rf: float = 0.0,
                 periods_per_year: int = 252) -> float:
    """Annualised Sharpe ratio."""
    excess = returns - rf / periods_per_year
    if excess.std() < 1e-9:
        return 0.0
    return float(excess.mean() / excess.std() * np.sqrt(periods_per_year))


def max_drawdown(equity_curve: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown."""
    peak = np.maximum.accumulate(equity_curve)
    dd = (equity_curve - peak) / (peak + 1e-9)
    return float(dd.min())


def tvar(losses: np.ndarray, confidence: float = 0.995) -> float:
    """Tail Value-at-Risk (Expected Shortfall) at given confidence."""
    var_threshold = np.percentile(losses, confidence * 100)
    tail_losses = losses[losses >= var_threshold]
    return float(tail_losses.mean()) if len(tail_losses) > 0 else float(var_threshold)


def pd_from_survival(survival_probs: np.ndarray) -> np.ndarray:
    """Convert survival probabilities S(t) to PD(t) = 1 − S(t)."""
    return 1.0 - survival_probs


def expected_loss(pd_t: float, lgd: float, ead: float) -> float:
    """EL = PD × LGD × EAD."""
    return pd_t * lgd * ead


# ── Data utilities ────────────────────────────────────────────────────────────

def load_datasets(data_dir: str = "data/raw") -> Dict[str, pd.DataFrame]:
    """Load all 6 MatRisk datasets."""
    p = Path(data_dir)
    datasets = {
        "materials": pd.read_csv(p / "DS1_material_properties_5500.csv"),
        "commodities": pd.read_csv(p / "DS2_commodity_prices_10yr.csv", parse_dates=["date"]),
        "bridges": pd.read_csv(p / "DS3_infrastructure_bridges_5000.csv"),
        "crossdomain": pd.read_csv(p / "DS4_crossdomain_features_daily.csv", parse_dates=["date"]),
        "elements": pd.read_csv(p / "DS5_element_prices_monthly.csv", parse_dates=["date"]),
        "failures": pd.read_csv(p / "DS6_historical_failures_2000.csv"),
    }
    logger.info("All 6 datasets loaded.")
    for k, v in datasets.items():
        logger.info(f"  {k}: {v.shape}")
    return datasets


def split_by_crystal_system(df: pd.DataFrame, test_frac: float = 0.15,
                              val_frac: float = 0.10,
                              seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Chemical-system-aware train/val/test split to prevent data leakage.
    All materials from the same crystal_system stay in the same fold.
    """
    rng = np.random.default_rng(seed)
    systems = df["crystal_system"].unique()
    rng.shuffle(systems)
    n = len(systems)
    n_test = max(1, int(n * test_frac))
    n_val = max(1, int(n * val_frac))
    test_sys = set(systems[:n_test])
    val_sys = set(systems[n_test:n_test + n_val])

    test_df = df[df["crystal_system"].isin(test_sys)].copy()
    val_df = df[df["crystal_system"].isin(val_sys)].copy()
    train_df = df[~df["crystal_system"].isin(test_sys | val_sys)].copy()
    logger.info(f"Split → train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")
    return train_df, val_df, test_df
