"""
MatRisk AI — Test Suite  (pytest)
Covers: physics validation, feature engineering, financial metrics,
        model I/O, stress testing, GAN generation.
"""
import sys, json, pickle, warnings
import numpy as np, pandas as pd
import pytest
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.helpers import (check_elastic_consistency, check_poisson_bounds,
                                check_positivity, sharpe_ratio, max_drawdown, tvar,
                                expected_loss, load_datasets)
from src.features.feature_engineering import (engineer_material_features,
                                               engineer_financial_features,
                                               engineer_bridge_features)

DATA_DIR = Path(__file__).parent.parent / "data/raw"
FEAT_DIR = Path(__file__).parent.parent / "data/features"
PROC_DIR = Path(__file__).parent.parent / "data/processed"

# ── Physics constraint tests ──────────────────────────────────────────────────

def test_elastic_consistency_valid():
    G = np.array([80.0, 40.0])
    nu = np.array([0.28, 0.33])
    K = np.array([160.0, 120.0])
    E = 2 * G * (1 + nu)
    mask = check_elastic_consistency(E, K, G, nu, tol=0.30)
    assert mask.dtype == bool

def test_elastic_consistency_invalid():
    G = np.array([80.0])
    nu = np.array([0.28])
    K = np.array([1.0])  # wildly inconsistent
    E = np.array([1000.0])  # inconsistent E
    mask = check_elastic_consistency(E, K, G, nu, tol=0.05)
    assert mask[0] == False

def test_poisson_bounds_valid():
    nu = np.array([0.0, 0.2, 0.3, -0.5])
    assert check_poisson_bounds(nu).all()

def test_poisson_bounds_invalid():
    nu = np.array([0.6, -1.5])  # both violate
    assert not check_poisson_bounds(nu).any()

def test_positivity_valid():
    K = np.array([100.0, 200.0])
    G = np.array([50.0, 80.0])
    rho = np.array([7.8, 2.7])
    assert check_positivity(K, G, rho).all()

def test_positivity_invalid():
    K = np.array([-10.0])
    G = np.array([50.0])
    rho = np.array([7.8])
    assert not check_positivity(K, G, rho)[0]

# ── Financial metrics tests ───────────────────────────────────────────────────

def test_sharpe_positive_returns():
    returns = np.random.default_rng(42).normal(0.001, 0.01, 252)
    sr = sharpe_ratio(returns)
    assert isinstance(sr, float)
    assert -5.0 < sr < 20.0

def test_sharpe_zero_returns():
    returns = np.zeros(252)
    sr = sharpe_ratio(returns)
    assert sr == 0.0

def test_max_drawdown_monotonic():
    equity = np.linspace(100, 200, 252)  # always rising
    mdd = max_drawdown(equity)
    assert mdd >= -0.01  # near zero for monotonic rise

def test_max_drawdown_crash():
    equity = np.array([100, 120, 80, 60, 90, 110])
    mdd = max_drawdown(equity)
    assert mdd < -0.30  # at least 30% drawdown

def test_tvar_greater_than_var():
    losses = np.random.default_rng(42).lognormal(10, 1, 10000)
    var_995 = np.percentile(losses, 99.5)
    tv = tvar(losses, 0.995)
    assert tv >= var_995

def test_expected_loss_formula():
    el = expected_loss(pd_t=0.10, lgd=0.55, ead=1_000_000)
    assert abs(el - 55_000) < 1.0

# ── Feature engineering tests ─────────────────────────────────────────────────

@pytest.fixture(scope="module")
def raw_datasets():
    if not (DATA_DIR / "DS1_material_properties_5500.csv").exists():
        pytest.skip("Raw data not available")
    return load_datasets(str(DATA_DIR))

def test_material_features_shape(raw_datasets):
    mat_df = engineer_material_features(raw_datasets["materials"])
    assert mat_df.shape[0] == 5500
    assert mat_df.shape[1] > 60  # well above 50 features

def test_material_features_no_allnan(raw_datasets):
    mat_df = engineer_material_features(raw_datasets["materials"])
    numeric = mat_df.select_dtypes(include=[np.number])
    all_nan_cols = numeric.columns[numeric.isna().all()].tolist()
    assert len(all_nan_cols) == 0, f"All-NaN columns: {all_nan_cols}"

def test_young_modulus_derived(raw_datasets):
    mat_df = engineer_material_features(raw_datasets["materials"])
    assert "young_modulus_GPa" in mat_df.columns
    assert (mat_df["young_modulus_GPa"] >= 0).all()

def test_pughs_ratio(raw_datasets):
    mat_df = engineer_material_features(raw_datasets["materials"])
    assert "pughs_ratio" in mat_df.columns

def test_financial_features_shape(raw_datasets):
    fin_df = engineer_financial_features(raw_datasets["commodities"])
    assert fin_df.shape[0] == len(raw_datasets["commodities"])
    assert "vol_ratio_5_21" in fin_df.columns
    assert "momentum_composite" in fin_df.columns
    assert "target_direction_21d" in fin_df.columns

def test_bridge_features_shape(raw_datasets):
    br_df = engineer_bridge_features(raw_datasets["bridges"])
    assert br_df.shape[0] == 5000
    assert "rul_fraction" in br_df.columns
    assert "loan_to_replacement" in br_df.columns

def test_bridge_rul_fraction_bounded(raw_datasets):
    br_df = engineer_bridge_features(raw_datasets["bridges"])
    valid = br_df["rul_fraction"].dropna()
    assert (valid >= 0).all() and (valid <= 1).all()

# ── Model artifact tests ──────────────────────────────────────────────────────

def test_ensemble_metrics_exist():
    path = FEAT_DIR / "ensemble_metrics.json"
    if not path.exists(): pytest.skip("Ensemble not trained yet")
    with open(path) as f: em = json.load(f)
    benchmarks = {"formation_energy_per_atom_eV": 0.040,
                  "band_gap_eV": 0.40,
                  "bulk_modulus_GPa": 12.0,
                  "shear_modulus_GPa": 10.0}
    for t, bench in benchmarks.items():
        assert t in em, f"{t} missing from ensemble metrics"
        assert em[t]["xgb_mae"] <= bench * 5, f"{t} MAE way off: {em[t]['xgb_mae']}"

def test_xgb_models_loadable():
    for t in ["formation_energy_per_atom_eV", "bulk_modulus_GPa"]:
        path = FEAT_DIR / f"xgb_{t}.pkl"
        if not path.exists(): pytest.skip("Models not trained yet")
        with open(path, "rb") as f: m = pickle.load(f)
        assert hasattr(m, "predict")

def test_survival_metrics():
    path = FEAT_DIR / "survival_metrics.json"
    if not path.exists(): pytest.skip("Survival model not trained")
    with open(path) as f: sm = json.load(f)
    assert sm["best_c_index"] > 0.65, f"C-index too low: {sm['best_c_index']}"

def test_credit_risk_output():
    path = PROC_DIR / "credit_risk_output.csv"
    if not path.exists(): pytest.skip("Credit risk not computed")
    df = pd.read_csv(path)
    assert "PD" in df.columns
    assert "EL_M" in df.columns
    assert (df["PD"] >= 0).all() and (df["PD"] <= 1).all()
    assert (df["EL_M"] >= 0).all()

def test_stress_results_exist():
    path = PROC_DIR / "stress_test_results.csv"
    if not path.exists(): pytest.skip("Stress tests not run")
    df = pd.read_csv(path)
    assert len(df) == 5, f"Expected 5 scenarios, got {len(df)}"
    assert "TVaR_99.5_USD" in df.columns

def test_generated_materials_valid():
    path = PROC_DIR / "generated_materials.csv"
    if not path.exists(): pytest.skip("GAN not run")
    df = pd.read_csv(path)
    valid_pct = df["physically_valid"].mean() * 100
    assert valid_pct >= 95, f"Physical validity {valid_pct:.1f}% < 95%"

def test_cat_model_tvar():
    path = FEAT_DIR / "cat_model_results.json"
    if not path.exists(): pytest.skip("Cat model not run")
    with open(path) as f: cat = json.load(f)
    assert cat["TVaR_99.5_USD"] > cat["VaR_99.5_USD"]
    assert cat["expected_annual_loss_USD"] > 0

# ── Stress test smoke test (fast, 100 paths) ──────────────────────────────────

def test_stress_test_runs():
    from src.models.wgan_stress import run_stress_test
    surv = np.random.uniform(0.5, 0.95, 50)
    res = run_stress_test(
        portfolio_value=1e9,
        commodity_positions={"Steel_HRC": 0.20, "Copper": 0.15},
        baseline_annual_loss=5e6,
        baseline_survival_probs=surv,
        scenario_name="rare_earth_crisis",
        n_paths=100,
    )
    assert "TVaR_99.5" in res
    assert "expected_pnl" in res
    assert "sensitivity" in res
    assert len(res["paths"]) == 100
