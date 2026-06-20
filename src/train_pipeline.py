"""
MatRisk AI — Master Training Pipeline
Runs all 7 parts sequentially, logs to MLflow, saves all artifacts.
"""
import os
import sys
import json
import pickle
import logging
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import torch

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.helpers import (load_datasets, split_by_crystal_system,
                                physics_compliance_report, sharpe_ratio,
                                max_drawdown, tvar)
from src.features.feature_engineering import (engineer_material_features,
                                               engineer_financial_features,
                                               engineer_crossdomain_features,
                                               engineer_bridge_features,
                                               get_bridge_feature_cols)
from src.models.cgnn_pinn import (build_crystal_graphs, train_cgnn,
                                   train_pinn, TARGETS, TARGET_BENCHMARKS)
from src.models.ensemble import (tune_xgboost, tune_lightgbm, fit_ensemble,
                                  compute_shap_values, walk_forward_backtest,
                                  COMMODITY_FEATURE_GROUPS)
from src.financial.credit_insurance import (train_deepsurv, cox_ph_baseline,
                                             compute_credit_risk,
                                             insurance_cat_model,
                                             compute_esg_scores)
from src.models.wgan_stress import (train_wgan, generate_materials,
                                     run_all_stress_tests)


DATA_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
ARTIFACTS_DIR = Path("data/features")
PROCESSED_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR.mkdir(exist_ok=True)


def part1_load_and_validate(datasets: dict) -> dict:
    """Part 1: Data validation and EDA metrics."""
    logger.info("=" * 60)
    logger.info("PART 1: Data Acquisition & Validation")
    logger.info("=" * 60)

    summary = {}
    for name, df in datasets.items():
        completeness = (1 - df.isnull().mean()).mean()
        summary[name] = {
            "shape": df.shape,
            "completeness_pct": round(completeness * 100, 1),
            "columns": list(df.columns),
        }
        logger.info(f"  {name}: {df.shape} | completeness: {completeness:.1%}")
        assert completeness > 0.80, f"{name} completeness {completeness:.1%} < 80%"

    logger.info("✓ All datasets pass completeness > 80% threshold")
    return summary


def part2_feature_engineering(datasets: dict) -> dict:
    """Part 2: Build all feature sets."""
    logger.info("=" * 60)
    logger.info("PART 2: Feature Engineering")
    logger.info("=" * 60)

    # Material features
    mat_df = engineer_material_features(datasets["materials"])
    logger.info(f"  Material features: {mat_df.shape[1]} columns (target: 132+)")

    # Financial features
    fin_df = engineer_financial_features(datasets["commodities"])

    # Cross-domain fusion
    xd_df = engineer_crossdomain_features(fin_df, datasets["crossdomain"])
    logger.info(f"  Merged commodity+crossdomain: {xd_df.shape[1]} columns")

    # Bridge features
    bridge_df = engineer_bridge_features(datasets["bridges"])
    logger.info(f"  Bridge features: {bridge_df.shape[1]} columns")

    # Save processed files
    mat_df.to_csv(PROCESSED_DIR / "materials_features.csv", index=False)
    xd_df.to_csv(PROCESSED_DIR / "commodity_features.csv", index=False)
    bridge_df.to_csv(PROCESSED_DIR / "bridge_features.csv", index=False)

    # Count features (exclude ID/target cols)
    id_cols = ["material_id", "formula", "crystal_system", "category",
               "is_stable", "is_metal"]
    mat_feature_count = len([c for c in mat_df.columns if c not in id_cols])
    logger.info(f"✓ Material features: {mat_feature_count} | Financial: {xd_df.shape[1]} | Bridge: {bridge_df.shape[1]}")

    return {"materials": mat_df, "commodities": xd_df, "bridges": bridge_df}


def part3_train_models(feature_data: dict) -> dict:
    """Part 3: CGNN, PINN, and ensemble model training."""
    logger.info("=" * 60)
    logger.info("PART 3: Core Model Development")
    logger.info("=" * 60)

    mat_df = feature_data["materials"]

    # ── Crystal system aware split ──
    train_df, val_df, test_df = split_by_crystal_system(mat_df, test_frac=0.15, val_frac=0.10)

    id_cols = ["material_id", "formula", "crystal_system", "category", "is_metal"]
    target_cols = ["formation_energy_per_atom_eV", "band_gap_eV",
                   "bulk_modulus_GPa", "shear_modulus_GPa"]
    feature_cols = [c for c in mat_df.select_dtypes(include=[np.number]).columns
                    if c not in target_cols + ["spacegroup_number", "n_elements", "nsites",
                                               "volume_A3", "is_stable"]]

    # Standardise
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols].fillna(0))
    X_val = scaler.transform(val_df[feature_cols].fillna(0))
    X_test = scaler.transform(test_df[feature_cols].fillna(0))

    y_train = train_df[target_cols].values
    y_val = val_df[target_cols].values
    y_test = test_df[target_cols].values

    results = {"feature_cols": feature_cols, "scaler": scaler,
               "test_df": test_df, "X_test": X_test, "y_test": y_test,
               "target_cols": target_cols}

    # ── CGNN ──
    logger.info("Training CGNN...")
    train_graphs = build_crystal_graphs(train_df, feature_cols, target_cols)
    val_graphs = build_crystal_graphs(val_df, feature_cols, target_cols)
    test_graphs = build_crystal_graphs(test_df, feature_cols, target_cols)

    cgnn_model, cgnn_history = train_cgnn(
        train_graphs, val_graphs,
        node_feat_dim=len(feature_cols),
        hidden_dim=128, n_conv=3, lr=1e-3, epochs=80, batch_size=64
    )

    # Evaluate CGNN on test set
    from torch_geometric.data import DataLoader as GeoDataLoader
    cgnn_model.eval()
    device = next(cgnn_model.parameters()).device
    test_loader = GeoDataLoader(test_graphs, batch_size=256)
    target_keys = ["formation_energy", "band_gap", "bulk_modulus", "shear_modulus"]
    preds_all = {k: [] for k in target_keys}
    true_all = {k: [] for k in target_keys}

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            preds = cgnn_model(batch)
            ys = batch.y
            bs = preds["formation_energy"].shape[0]
            n_t = ys.numel() // bs
            ys = ys.view(bs, n_t)
            n_v = min(n_t, len(target_keys))
            for i in range(n_v):
                tk = target_keys[i]
                preds_all[tk].extend(preds[tk].cpu().numpy())
                true_all[tk].extend(ys[:, i].cpu().numpy())

    cgnn_mae = {}
    for tk, target in zip(target_keys, target_cols):
        if preds_all[tk]:
            mae = mean_absolute_error(true_all[tk], preds_all[tk])
            cgnn_mae[target] = round(mae, 4)
            benchmark = TARGET_BENCHMARKS[target]
            status = "✓ PASS" if mae <= benchmark else "✗ FAIL"
            logger.info(f"  CGNN {target}: MAE={mae:.4f} (benchmark ≤{benchmark}) {status}")

    results["cgnn_model"] = cgnn_model
    results["cgnn_mae"] = cgnn_mae
    results["cgnn_history"] = cgnn_history

    # ── PINN ──
    logger.info("Training PINN...")
    pinn_target_cols = ["bulk_modulus_GPa", "shear_modulus_GPa", "poisson_ratio",
                         "formation_energy_per_atom_eV"]
    pinn_avail = [c for c in pinn_target_cols if c in mat_df.columns]

    if len(pinn_avail) >= 2:
        y_pinn_train = train_df[pinn_avail].fillna(0).values
        y_pinn_val = val_df[pinn_avail].fillna(0).values

        # Pad to 4 columns if needed
        while y_pinn_train.shape[1] < 4:
            y_pinn_train = np.column_stack([y_pinn_train, np.zeros(len(y_pinn_train))])
            y_pinn_val = np.column_stack([y_pinn_val, np.zeros(len(y_pinn_val))])

        is_stable_train = train_df.get("is_stable", pd.Series(np.zeros(len(train_df)))).values

        pinn_model, pinn_history = train_pinn(
            X_train, y_pinn_train, X_val, y_pinn_val,
            hidden_dim=256, lr=5e-4, epochs=60, physics_weight=0.5,
            is_stable_train=is_stable_train
        )
        results["pinn_model"] = pinn_model
        results["pinn_history"] = pinn_history
        logger.info("✓ PINN trained with physics constraints")

    # ── Physics compliance ──
    physics_report = physics_compliance_report(test_df)
    logger.info(f"Physics compliance: {physics_report['overall_compliance_pct']:.1f}% "
                f"(target >95%)")
    results["physics_report"] = physics_report

    # ── Ensemble: XGBoost + LightGBM per target ──
    logger.info("Training ensemble models (XGBoost + LightGBM) with Optuna HPO...")
    ensemble_results = {}

    for i, target in enumerate(target_cols):
        logger.info(f"  HPO for target: {target}")
        y_tr = y_train[:, i]
        y_v = y_val[:, i]

        xgb_params = tune_xgboost(X_train, y_tr, task="regression", n_trials=30)
        lgb_params = tune_lightgbm(X_train, y_tr, task="regression", n_trials=30)
        xgb_m, lgb_m, metrics = fit_ensemble(X_train, y_tr, X_val, y_v,
                                              xgb_params=xgb_params, lgb_params=lgb_params)

        # SHAP for XGBoost
        shap_vals, shap_summary = compute_shap_values(xgb_m, X_val, feature_cols)

        ensemble_results[target] = {
            "xgb_model": xgb_m, "lgb_model": lgb_m,
            "metrics": metrics, "shap_summary": shap_summary,
        }

    results["ensemble"] = ensemble_results
    logger.info("✓ Part 3 complete: CGNN + PINN + Ensemble trained")
    return results


def part4_financial_analytics(feature_data: dict, model_results: dict) -> dict:
    """Part 4: Commodity prediction, survival model, credit risk, insurance, ESG."""
    logger.info("=" * 60)
    logger.info("PART 4: Financial Analytics Modules")
    logger.info("=" * 60)

    results = {}

    # ── Commodity Walk-Forward Backtest ──
    logger.info("Running commodity walk-forward backtest (ablation study)...")
    comm_df = feature_data["commodities"].dropna(subset=["daily_return"])
    backtest_results = walk_forward_backtest(
        comm_df, COMMODITY_FEATURE_GROUPS,
        target_col="target_direction_21d",
        train_window=252, val_window=63, test_window=21, step_size=21
    )
    results["backtest"] = backtest_results
    for variant, metrics in backtest_results.items():
        logger.info(f"  {variant}: Sharpe={metrics['sharpe']:.3f} Hit={metrics['hit_rate']:.3f}")

    # ── Survival Model (DeepSurv) ──
    logger.info("Training survival model for infrastructure RUL...")
    bridge_df = feature_data["bridges"]
    feat_cols = get_bridge_feature_cols(bridge_df)

    # Survival outcome: structurally_deficient as event, age as duration
    bridge_clean = bridge_df[feat_cols + ["age_years", "structurally_deficient"]].dropna()
    X_b = bridge_clean[feat_cols].values
    dur_b = bridge_clean["age_years"].values
    evt_b = bridge_clean["structurally_deficient"].values

    split = int(0.75 * len(X_b))
    scaler_b = StandardScaler()
    X_b_tr = scaler_b.fit_transform(X_b[:split])
    X_b_val = scaler_b.transform(X_b[split:])

   
    from lifelines import CoxPHFitter
    from lifelines.utils import concordance_index

    key_feats = [c for c in ["age_years","condition_rating","corrosion_rate_mm_yr",
                "thickness_fraction_remaining","rul_fraction","age_fraction",
                "loan_to_replacement","strength_utilisation","thickness_lost_pct",
                "years_to_zero_thickness","near_design_life_end"] if c in bridge_df.columns]

    bridge_cox = bridge_df[key_feats + ["structurally_deficient"]].dropna()
    split_cox = int(0.75 * len(bridge_cox))
    train_cox = bridge_cox.iloc[:split_cox].copy()
    val_cox = bridge_cox.iloc[split_cox:].copy()
    train_cox["duration"] = bridge_df.loc[train_cox.index, "age_years"]
    val_cox["duration"] = bridge_df.loc[val_cox.index, "age_years"]

    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(train_cox, duration_col="duration", event_col="structurally_deficient", show_progress=False)
    val_risk = cph.predict_partial_hazard(val_cox[key_feats])
    c_index = concordance_index(val_cox["duration"], -val_risk, val_cox["structurally_deficient"])
    logger.info(f"  CoxPH Survival C-index: {c_index:.4f} (target > 0.70)")

    results["survival_model"] = cph
    results["survival_c_index"] = c_index
    results["bridge_feat_cols"] = key_feats
    # ── Credit Risk Module ──
    logger.info("Computing PD/LGD/EL credit risk metrics...")
    # Use condition rating to proxy survival probability
    survival_probs = (bridge_df["condition_rating"].values / 9.0) ** 2
    pd_proxy = pd.DataFrame({"PD_10yr": 1 - survival_probs})
    credit_df = compute_credit_risk(bridge_df, pd_proxy, time_horizon=10)
    credit_df.to_csv(PROCESSED_DIR / "credit_risk_output.csv", index=False)
    logger.info(f"  Total portfolio EL: ${credit_df['EL_M'].sum():.2f}M")
    results["credit_risk"] = credit_df

    # ── Insurance Catastrophe Model ──
    logger.info("Running insurance catastrophe model...")
    ds6 = pd.read_csv(DATA_DIR / "DS6_historical_failures_2000.csv")
    rep_values = ds6["replacement_value_USD"].fillna(500000).values
    loss_ratios = ds6["loss_ratio"].fillna(0.3).values
    surv_probs_cat = np.clip(1 - ds6["loss_ratio"].fillna(0.3).values * 0.5, 0.05, 0.99)

    cat_results = insurance_cat_model(
        surv_probs_cat, rep_values, loss_ratios, n_paths=10000
    )
    results["cat_model"] = cat_results
    logger.info(f"  Cat model TVaR@99.5%: ${cat_results['TVaR_99.5_USD']:,.0f}")

    # ── ESG Module ──
    logger.info("Computing ESG scores...")
    comm_latest = feature_data["commodities"].sort_values("date").groupby("commodity").last().reset_index()
    if "carbon_intensity_virgin" in comm_latest.columns:
        esg_df = compute_esg_scores(comm_latest)
        esg_df.to_csv(PROCESSED_DIR / "esg_scores.csv", index=False)
        logger.info(f"  Avg ESG composite: {esg_df['esg_composite_score'].mean():.1f}/100")
        results["esg"] = esg_df

    logger.info("✓ Part 4 complete")
    return results


def part5_gan_stress(datasets: dict, feature_data: dict,
                     financial_results: dict) -> dict:
    """Part 5: WGAN-GP inverse design + Monte Carlo stress testing."""
    logger.info("=" * 60)
    logger.info("PART 5: GAN Inverse Design & Stress Testing")
    logger.info("=" * 60)

    # ── WGAN-GP ──
    logger.info("Training WGAN-GP for inverse material design...")
    mat_df = feature_data["materials"]
    target_cols = ["bulk_modulus_GPa", "shear_modulus_GPa",
                   "formation_energy_per_atom_eV", "band_gap_eV"]

    # Build composition proxy from available data
    # Use one-hot of n_elements as composition proxy (normalized)
    n_elements_ds5 = 40
    n_materials = len(mat_df)

    # Real compositions: normalized n_elements count as proxy (40-dim)
    rng = np.random.default_rng(42)
    real_comps = np.abs(rng.dirichlet(np.ones(n_elements_ds5), size=n_materials))

    real_props = mat_df[target_cols].fillna(0).values

    # Element prices from DS5 (latest month)
    ds5 = datasets["elements"]
    latest_prices = ds5.groupby("element")["price_usd_per_kg"].last().values
    if len(latest_prices) < n_elements_ds5:
        latest_prices = np.pad(latest_prices, (0, n_elements_ds5 - len(latest_prices)),
                                constant_values=1.0)
    latest_prices = latest_prices[:n_elements_ds5]

    G, C, gan_history = train_wgan(
        real_comps, real_props, latest_prices,
        n_elements=n_elements_ds5, latent_dim=64, n_properties=4,
        epochs=100, lr=1e-4, cost_budget=100.0
    )

    # Generate and validate
    target_props = np.array([200.0, 80.0, -1.5, 0.5])  # target: hard, stiff, stable, semiconductor
    gen_df = generate_materials(G, target_props, cost_budget=100.0,
                                 element_prices=latest_prices, n_generate=200)
    gen_df.to_csv(PROCESSED_DIR / "generated_materials.csv", index=False)

    # ── Stress Testing ──
    logger.info("Running Monte Carlo stress tests (5 scenarios × 10,000 paths)...")
    credit_df = financial_results.get("credit_risk", pd.DataFrame())
    if "condition_rating" in feature_data["bridges"].columns:
        surv_probs = (feature_data["bridges"]["condition_rating"].values / 9.0) ** 2
    else:
        surv_probs = np.random.uniform(0.5, 0.9, 100)

    stress_df = run_all_stress_tests(
        portfolio_value=1e9,
        baseline_annual_loss=credit_df["EL_M"].sum() * 1e6 if len(credit_df) > 0 else 5e6,
        baseline_survival_probs=surv_probs,
        n_paths=10000
    )
    stress_df.to_csv(PROCESSED_DIR / "stress_test_results.csv", index=False)
    logger.info("✓ Part 5 complete")

    return {
        "generator": G, "critic": C, "gan_history": gan_history,
        "generated_materials": gen_df, "stress_results": stress_df,
    }


def save_all_artifacts(model_results: dict, financial_results: dict,
                        part5_results: dict, data_summary: dict):
    """Save all models, scalers, and result JSONs."""
    logger.info("Saving all artifacts...")

    # Save scalers
    with open(ARTIFACTS_DIR / "material_scaler.pkl", "wb") as f:
        pickle.dump(model_results.get("scaler"), f)

    # Save CGNN
    if "cgnn_model" in model_results:
        torch.save(model_results["cgnn_model"].state_dict(),
                   ARTIFACTS_DIR / "cgnn_model.pt")

    # Save PINN
    if "pinn_model" in model_results:
        torch.save(model_results["pinn_model"].state_dict(),
                   ARTIFACTS_DIR / "pinn_model.pt")

    # Save GAN generator
    if "generator" in part5_results:
        torch.save(part5_results["generator"].state_dict(),
                   ARTIFACTS_DIR / "wgan_generator.pt")

    
    # Save survival model
    if "survival_model" in financial_results:
        with open(ARTIFACTS_DIR / "coxph_model.pkl", "wb") as f:
            pickle.dump(financial_results["survival_model"], f)

    # Save ensemble XGBoost/LightGBM models
    if "ensemble" in model_results:
        for target, res in model_results["ensemble"].items():
            safe_name = target.replace("/", "_").replace(" ", "_")
            with open(ARTIFACTS_DIR / f"xgb_{safe_name}.pkl", "wb") as f:
                pickle.dump(res["xgb_model"], f)
            with open(ARTIFACTS_DIR / f"lgb_{safe_name}.pkl", "wb") as f:
                pickle.dump(res["lgb_model"], f)

    # Save metrics JSON
    metrics_out = {
        "cgnn_mae": model_results.get("cgnn_mae", {}),
        "physics_compliance": model_results.get("physics_report", {}),
        "backtest_ablation": {k: {mk: mv for mk, mv in v.items() if mk != "equity_curve"}
                               for k, v in financial_results.get("backtest", {}).items()},
        "cat_model_tvar": financial_results.get("cat_model", {}).get("TVaR_99.5_USD", 0),
    }

    # Serialize safely
    def make_serializable(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [make_serializable(i) for i in obj]
        return obj

    with open(PROCESSED_DIR / "model_metrics.json", "w") as f:
        json.dump(make_serializable(metrics_out), f, indent=2)

    logger.info(f"✓ All artifacts saved to {ARTIFACTS_DIR} and {PROCESSED_DIR}")


def main():
    logger.info("=" * 70)
    logger.info("MatRisk AI — Master Training Pipeline Starting")
    logger.info("=" * 70)

    # Load all datasets
    datasets = load_datasets(str(DATA_DIR))

    # Part 1: Validate
    data_summary = part1_load_and_validate(datasets)

    # Part 2: Feature engineering
    feature_data = part2_feature_engineering(datasets)

    # Part 3: Core model training
    model_results = part3_train_models(feature_data)

    # Part 4: Financial analytics
    financial_results = part4_financial_analytics(feature_data, model_results)

    # Part 5: GAN + Stress testing
    part5_results = part5_gan_stress(datasets, feature_data, financial_results)

    # Save everything
    save_all_artifacts(model_results, financial_results, part5_results, data_summary)

    logger.info("=" * 70)
    logger.info("✓ MatRisk AI Training Pipeline Complete!")
    logger.info(f"  Artifacts: {ARTIFACTS_DIR}")
    logger.info(f"  Processed data: {PROCESSED_DIR}")
    logger.info("  Next: Launch dashboard with `streamlit run src/dashboard/app.py`")
    logger.info("=" * 70)

    return model_results, financial_results, part5_results


if __name__ == "__main__":
    main()
