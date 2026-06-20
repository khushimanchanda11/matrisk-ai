"""
MatRisk AI — Ensemble Models: XGBoost + LightGBM with Optuna HPO and SHAP explainability
Part 3: Tabular baselines for material property prediction
Part 4: Commodity prediction with material science signal alpha
"""
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
import shap
import optuna
import logging
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.preprocessing import StandardScaler
from typing import Dict, Tuple, List, Optional

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)


# ── XGBoost with Optuna HPO ───────────────────────────────────────────────────

def tune_xgboost(X_train: np.ndarray, y_train: np.ndarray,
                 task: str = "regression", n_trials: int = 50,
                 cv_folds: int = 5, seed: int = 42) -> Dict:
    """Optuna HPO for XGBoost. task: 'regression' or 'classification'."""

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "random_state": seed,
            "n_jobs": -1,
        }
        if task == "regression":
            model = xgb.XGBRegressor(**params, objective="reg:squarederror", verbosity=0)
            scores = cross_val_score(model, X_train, y_train,
                                     cv=KFold(cv_folds, shuffle=True, random_state=seed),
                                     scoring="neg_mean_absolute_error")
            return -scores.mean()
        else:
            model = xgb.XGBClassifier(**params, eval_metric="logloss", verbosity=0)
            scores = cross_val_score(model, X_train, y_train,
                                     cv=KFold(cv_folds, shuffle=True, random_state=seed),
                                     scoring="roc_auc")
            return scores.mean()

    direction = "minimize" if task == "regression" else "maximize"
    study = optuna.create_study(direction=direction,
                                 sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    logger.info(f"XGBoost HPO ({n_trials} trials) best: {study.best_value:.4f}")
    return study.best_params


def tune_lightgbm(X_train: np.ndarray, y_train: np.ndarray,
                  task: str = "regression", n_trials: int = 50,
                  cv_folds: int = 5, seed: int = 42) -> Dict:
    """Optuna HPO for LightGBM."""

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800),
            "num_leaves": trial.suggest_int("num_leaves", 20, 150),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        if task == "regression":
            model = lgb.LGBMRegressor(**params)
            scores = cross_val_score(model, X_train, y_train,
                                     cv=KFold(cv_folds, shuffle=True, random_state=seed),
                                     scoring="neg_mean_absolute_error")
            return -scores.mean()
        else:
            model = lgb.LGBMClassifier(**params)
            scores = cross_val_score(model, X_train, y_train,
                                     cv=KFold(cv_folds, shuffle=True, random_state=seed),
                                     scoring="roc_auc")
            return scores.mean()

    direction = "minimize" if task == "regression" else "maximize"
    study = optuna.create_study(direction=direction,
                                 sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    logger.info(f"LightGBM HPO ({n_trials} trials) best: {study.best_value:.4f}")
    return study.best_params


def fit_ensemble(X_train: np.ndarray, y_train: np.ndarray,
                 X_val: np.ndarray, y_val: np.ndarray,
                 task: str = "regression",
                 xgb_params: Dict = None, lgb_params: Dict = None,
                 seed: int = 42) -> Tuple[xgb.XGBRegressor, lgb.LGBMRegressor, Dict]:
    """Fit both XGBoost and LightGBM and report val metrics."""

    if xgb_params is None:
        xgb_params = {}
    if lgb_params is None:
        lgb_params = {}

    if task == "regression":
        xgb_model = xgb.XGBRegressor(**xgb_params, random_state=seed, verbosity=0)
        lgb_model = lgb.LGBMRegressor(**lgb_params, random_state=seed, verbose=-1)
        xgb_model.fit(X_train, y_train)
        lgb_model.fit(X_train, y_train)
        xgb_mae = mean_absolute_error(y_val, xgb_model.predict(X_val))
        lgb_mae = mean_absolute_error(y_val, lgb_model.predict(X_val))
        metrics = {"xgb_mae": xgb_mae, "lgb_mae": lgb_mae}
        logger.info(f"Ensemble val MAE — XGB: {xgb_mae:.4f}, LGB: {lgb_mae:.4f}")
    else:
        xgb_model = xgb.XGBClassifier(**xgb_params, random_state=seed, eval_metric="logloss", verbosity=0)
        lgb_model = lgb.LGBMClassifier(**lgb_params, random_state=seed, verbose=-1)
        xgb_model.fit(X_train, y_train)
        lgb_model.fit(X_train, y_train)
        xgb_auc = roc_auc_score(y_val, xgb_model.predict_proba(X_val)[:, 1])
        lgb_auc = roc_auc_score(y_val, lgb_model.predict_proba(X_val)[:, 1])
        metrics = {"xgb_auc": xgb_auc, "lgb_auc": lgb_auc}
        logger.info(f"Ensemble val AUC — XGB: {xgb_auc:.4f}, LGB: {lgb_auc:.4f}")

    return xgb_model, lgb_model, metrics


# ── SHAP Explainability ────────────────────────────────────────────────────────

def compute_shap_values(model, X: np.ndarray, feature_names: List[str],
                         n_samples: int = 500) -> Tuple[np.ndarray, Dict]:
    """
    Compute SHAP values using TreeExplainer.
    Returns shap_values array and summary dict with top 20 features.
    """
    X_sample = X[:n_samples]
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_sample)

    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]  # For classifiers take class-1 SHAP

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:20]
    top_features = {feature_names[i]: float(mean_abs_shap[i]) for i in top_idx}

    logger.info(f"SHAP computed. Top 3 features: {list(top_features.keys())[:3]}")
    return shap_vals, {"top_20_features": top_features, "mean_abs_shap": mean_abs_shap}


# ── Commodity Prediction (Walk-Forward Backtest) ──────────────────────────────

COMMODITY_FEATURE_GROUPS = {
    "A_technicals": [
        "daily_return", "return_5d", "return_21d",
        "volatility_5d_ann", "volatility_21d_ann", "volatility_63d_ann",
        "bollinger_z", "rsi_14", "macd", "macd_signal",
        "momentum_10d", "momentum_21d", "term_spread",
        "vol_ratio_5_21", "vol_ratio_21_63", "price_vs_sma21", "price_vs_sma63",
        "rsi_normalised", "boll_width", "hl_range_pct", "term_spread_z",
        "momentum_composite", "log_return", "log_return_5d",
    ],
    "B_material": [
        "mqi", "mqi_5d_trend", "mqi_21d_trend", "mqi_63d_trend",
        "supply_disruption_prob", "substitution_elasticity",
        "green_premium_per_kg", "herfindahl_index",
    ],
    "C_crossdomain": [
        "mqi_momentum", "supply_vol_interaction", "mqi_bollinger_signal",
        "green_premium_trend", "concentration_risk",
        "carbon_reduction_potential", "substitution_pressure", "esg_financial_score",
    ],
}


def walk_forward_backtest(df: pd.DataFrame,
                           feature_groups: Dict[str, List[str]],
                           target_col: str = "target_direction_21d",
                           train_window: int = 252,
                           val_window: int = 63,
                           test_window: int = 21,
                           step_size: int = 21,
                           transaction_cost_bps: float = 10,
                           seed: int = 42) -> Dict:
    """
    Walk-forward backtesting for commodity direction prediction.
    Ablation: tests feature group combinations A, A+B, A+B+C.
    """
    df = df.dropna(subset=[target_col]).copy()
    df = df.sort_values("date").reset_index(drop=True)
    dates = df["date"].values
    results = {}

    for variant_name, feat_cols in [
        ("A_traditional", feature_groups["A_technicals"]),
        ("AB_with_material", feature_groups["A_technicals"] + feature_groups["B_material"]),
        ("ABC_full", (feature_groups["A_technicals"] + feature_groups["B_material"] +
                      feature_groups["C_crossdomain"])),
    ]:
        available_cols = [c for c in feat_cols if c in df.columns]
        if not available_cols:
            logger.warning(f"No columns available for {variant_name}")
            continue

        all_returns = []
        n = len(df)
        start = train_window + val_window

        while start + test_window <= n:
            train_idx = range(start - train_window - val_window, start - val_window)
            val_idx = range(start - val_window, start)
            test_idx = range(start, min(start + test_window, n))

            X_tr = df.iloc[train_idx][available_cols].fillna(0).values
            y_tr = df.iloc[train_idx][target_col].values
            X_val = df.iloc[val_idx][available_cols].fillna(0).values
            y_val = df.iloc[val_idx][target_col].values
            X_te = df.iloc[test_idx][available_cols].fillna(0).values
            y_te = df.iloc[test_idx][target_col].values

            model = lgb.LGBMClassifier(n_estimators=200, random_state=seed, verbose=-1)
            model.fit(X_tr, y_tr)

            preds = model.predict(X_te)
            signals = np.where(preds == 1, 1, -1)

            if "daily_return" in df.columns:
                raw_returns = df.iloc[test_idx]["daily_return"].fillna(0).values
            else:
                raw_returns = np.zeros(len(test_idx))

            strategy_returns = signals * raw_returns
            tc = transaction_cost_bps / 10000 * np.abs(np.diff(signals, prepend=signals[0]))
            net_returns = strategy_returns - tc
            all_returns.extend(net_returns.tolist())

            start += step_size

        if all_returns:
            ret_arr = np.array(all_returns)
            sharpe = (ret_arr.mean() / (ret_arr.std() + 1e-9)) * np.sqrt(252)
            hit_rate = (ret_arr > 0).mean()
            cum = np.cumprod(1 + ret_arr)
            mdd = ((cum - np.maximum.accumulate(cum)) / (np.maximum.accumulate(cum) + 1e-9)).min()

            results[variant_name] = {
                "sharpe": round(sharpe, 3),
                "hit_rate": round(hit_rate, 3),
                "max_drawdown": round(float(mdd), 3),
                "n_periods": len(all_returns),
                "equity_curve": cum.tolist(),
            }
            logger.info(f"{variant_name} | Sharpe: {sharpe:.3f} | Hit: {hit_rate:.3f} | MDD: {mdd:.3f}")

    return results
