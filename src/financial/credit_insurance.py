"""
MatRisk AI — Financial Analytics Modules
Part 4:
  - Deep Survival Network for infrastructure RUL (concordance > 0.70)
  - PD / LGD / EL credit risk module
  - Insurance catastrophe model (compound Poisson + TVaR)
  - ESG module
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss
import logging
from typing import Dict, Tuple, Optional, List

logger = logging.getLogger(__name__)


# ── Deep Survival Network ─────────────────────────────────────────────────────

class DeepSurvNet(nn.Module):
    """
    DeepSurv-style network: outputs log hazard ratio h(x).
    Loss: negative log partial likelihood (Cox loss).
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64,
                 n_layers: int = 3, dropout: float = 0.2):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.BatchNorm1d(hidden_dim)]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                       nn.BatchNorm1d(hidden_dim), nn.Dropout(dropout)]
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def cox_partial_loss(log_h: torch.Tensor, duration: torch.Tensor,
                     event: torch.Tensor) -> torch.Tensor:
    """Breslow approximation of Cox partial likelihood loss."""
    # Ensure 1D tensors
    log_h = log_h.view(-1)
    duration = duration.view(-1)
    event = event.view(-1)
    sort_idx = torch.argsort(duration)
    log_h = log_h.gather(0, sort_idx)
    event = event.gather(0, sort_idx)
    max_h = log_h.max().detach()
    log_cumsum = torch.log(torch.cumsum(torch.exp(log_h - max_h), dim=0) + 1e-9) + max_h
    neg_ll = -((log_h - log_cumsum) * event).sum() / (event.sum() + 1e-9)
    return neg_ll


def train_deepsurv(X_train: np.ndarray, duration_train: np.ndarray,
                   event_train: np.ndarray,
                   X_val: np.ndarray, duration_val: np.ndarray,
                   event_val: np.ndarray,
                   hidden_dim: int = 64, n_layers: int = 3,
                   lr: float = 1e-3, epochs: int = 100,
                   batch_size: int = 256, seed: int = 42) -> Tuple[DeepSurvNet, Dict]:
    """Train DeepSurv model. Returns model and training history."""

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DeepSurvNet(X_train.shape[1], hidden_dim=hidden_dim, n_layers=n_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    Xt = torch.tensor(X_train, dtype=torch.float32).to(device)
    dt = torch.tensor(duration_train, dtype=torch.float32).to(device)
    et = torch.tensor(event_train, dtype=torch.float32).to(device)

    Xv = torch.tensor(X_val, dtype=torch.float32).to(device)
    dv = torch.tensor(duration_val, dtype=torch.float32).to(device)
    ev = torch.tensor(event_val, dtype=torch.float32).to(device)

    history = {"train_loss": [], "val_c_index": []}
    best_c = 0.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        # Mini-batch
        perm = torch.randperm(len(Xt))
        losses = []
        for i in range(0, len(Xt), batch_size):
            idx = perm[i:i + batch_size]
            log_h = model(Xt[idx])
            loss = cox_partial_loss(log_h, dt[idx], et[idx])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        avg_loss = np.mean(losses)
        history["train_loss"].append(avg_loss)

        # Validation concordance
        model.eval()
        with torch.no_grad():
            log_h_v = model(Xv).cpu().numpy()
        c_idx = concordance_index(duration_val, -log_h_v, event_val)
        history["val_c_index"].append(c_idx)
        scheduler.step(1 - c_idx)

        if c_idx > best_c:
            best_c = c_idx
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 20 == 0:
            logger.info(f"DeepSurv Epoch {epoch+1}/{epochs} | loss: {avg_loss:.4f} | C-index: {c_idx:.4f}")

    if best_state:
        model.load_state_dict(best_state)
    logger.info(f"Best DeepSurv C-index: {best_c:.4f} (target > 0.70)")
    return model, history


def cox_ph_baseline(df_train: pd.DataFrame, df_val: pd.DataFrame,
                    feature_cols: List[str],
                    duration_col: str = "age_years",
                    event_col: str = "structurally_deficient") -> Dict:
    """Cox PH baseline using lifelines for comparison."""
    cph = CoxPHFitter(penalizer=0.1)
    train_data = df_train[feature_cols + [duration_col, event_col]].dropna()
    val_data = df_val[feature_cols + [duration_col, event_col]].dropna()
    cph.fit(train_data, duration_col=duration_col, event_col=event_col, show_progress=False)

    val_risk = cph.predict_partial_hazard(val_data[feature_cols])
    c_idx = concordance_index(val_data[duration_col], -val_risk, val_data[event_col])
    logger.info(f"Cox PH baseline C-index: {c_idx:.4f}")
    return {"cox_c_index": c_idx, "model": cph}


# ── PD / LGD / EL Module ─────────────────────────────────────────────────────

def survival_to_pd(model: DeepSurvNet, X: np.ndarray,
                   baseline_hazard: np.ndarray,
                   time_horizons: List[int] = [5, 10, 20]) -> pd.DataFrame:
    """
    Convert DeepSurv predictions to PD(t) using Breslow estimator.
    PD(t) = 1 − exp(−H0(t) × exp(log_h(x)))
    S(t)  = exp(−H0(t) × exp(log_h(x)))
    """
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        log_h = model(torch.tensor(X, dtype=torch.float32).to(device)).cpu().numpy()

    exp_h = np.exp(log_h)
    results = {}
    for t in time_horizons:
        # Approximate H0(t): use baseline_hazard[t] if available, else scale
        H0_t = baseline_hazard[min(t, len(baseline_hazard) - 1)]
        S_t = np.exp(-H0_t * exp_h)
        PD_t = 1 - S_t
        results[f"PD_{t}yr"] = PD_t
        results[f"S_{t}yr"] = S_t

    return pd.DataFrame(results)


def compute_lgd(failure_mode: pd.Series, material: pd.Series = None) -> np.ndarray:
    """
    Loss Given Default estimates by failure mode.
    Based on DS6 historical repair_cost / replacement_value ratios.
    """
    lgd_map = {
        "Fatigue crack": 0.35,
        "Corrosion": 0.55,
        "Buckling": 0.70,
        "Overload": 0.80,
        "Seismic": 0.90,
        "Flood scour": 0.85,
        "Settlement": 0.45,
        "Unknown": 0.50,
    }
    lgd = failure_mode.map(lgd_map).fillna(0.50).values
    return lgd


def compute_credit_risk(df_bridges: pd.DataFrame,
                         pd_df: pd.DataFrame,
                         time_horizon: int = 10) -> pd.DataFrame:
    """Compute PD, LGD, EAD, and EL for each bridge."""
    result = df_bridges[["bridge_id", "loan_outstanding_M",
                          "replacement_cost_M", "condition_rating"]].copy()

    pd_col = f"PD_{time_horizon}yr"
    if pd_col in pd_df.columns:
        result["PD"] = pd_df[pd_col].values
    else:
        result["PD"] = 0.15  # fallback

    # EAD = loan outstanding
    result["EAD_M"] = df_bridges["loan_outstanding_M"].values

    # LGD from condition_rating (proxy for failure mode risk)
    result["LGD"] = np.where(df_bridges["condition_rating"] <= 3, 0.80,
                    np.where(df_bridges["condition_rating"] <= 5, 0.55,
                    np.where(df_bridges["condition_rating"] <= 7, 0.35, 0.20)))

    result["EL_M"] = result["PD"] * result["LGD"] * result["EAD_M"]

    # Risk category
    result["risk_category"] = pd.cut(result["PD"],
                                      bins=[0, 0.05, 0.15, 0.30, 1.0],
                                      labels=["Green", "Yellow", "Orange", "Red"])

    logger.info(f"Credit risk computed for {len(result)} bridges. "
                f"Total EL: ${result['EL_M'].sum():.2f}M")
    return result


# ── Insurance Catastrophe Model ───────────────────────────────────────────────

def insurance_cat_model(survival_probs: np.ndarray,
                         replacement_values: np.ndarray,
                         loss_ratios: np.ndarray,
                         n_paths: int = 10000,
                         tvar_confidence: float = 0.995,
                         seed: int = 42) -> Dict:
    """
    Compound Poisson aggregate loss model.

    Severity: log-normal calibrated from DS6 loss_ratio distribution.
    Frequency: Poisson with lambda = average annual failure probability.
    Aggregate loss = sum of individual losses (Monte Carlo).
    """
    rng = np.random.default_rng(seed)
    n_assets = len(survival_probs)

    # Calibrate log-normal severity from DS6
    positive_lr = loss_ratios[loss_ratios > 0]
    log_lr = np.log(positive_lr + 1e-9)
    mu_sev = log_lr.mean()
    sigma_sev = log_lr.std() + 0.3  # add extra uncertainty

    # Annual failure probability = 1 - S(1yr) proxy
    annual_pd = 1 - survival_probs
    lam_total = annual_pd.sum()

    # Monte Carlo aggregate loss
    aggregate_losses = []
    for _ in range(n_paths):
        n_events = rng.poisson(lam_total)
        if n_events == 0:
            aggregate_losses.append(0.0)
            continue
        # Sample severity for each event
        event_assets = rng.choice(n_assets, size=n_events, replace=True, p=annual_pd / (annual_pd.sum() + 1e-9))
        severities = rng.lognormal(mu_sev, sigma_sev, size=n_events)
        losses = severities * replacement_values[event_assets]
        aggregate_losses.append(losses.sum())

    losses_arr = np.array(aggregate_losses)
    var_95 = np.percentile(losses_arr, 95)
    var_99 = np.percentile(losses_arr, 99)
    var_995 = np.percentile(losses_arr, 99.5)
    tvar_995 = losses_arr[losses_arr >= var_995].mean()
    expected_loss = losses_arr.mean()

    result = {
        "expected_annual_loss_USD": round(expected_loss, 0),
        "VaR_95_USD": round(var_95, 0),
        "VaR_99_USD": round(var_99, 0),
        "VaR_99.5_USD": round(var_995, 0),
        "TVaR_99.5_USD": round(tvar_995, 0),
        "loss_distribution": losses_arr,
        "lambda_annual": round(lam_total, 4),
        "n_paths": n_paths,
    }
    logger.info(f"Cat model: E[L]=${expected_loss:,.0f} | TVaR@99.5%=${tvar_995:,.0f}")
    return result


# ── ESG Module ────────────────────────────────────────────────────────────────

def compute_esg_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    ESG scoring for materials/commodities.
    Inputs from DS4 crossdomain features.
    """
    out = df.copy()

    # Carbon intensity score (lower is better)
    max_ci = out["carbon_intensity_virgin"].max()
    out["carbon_score"] = 1 - out["carbon_intensity_virgin"] / (max_ci + 1e-9)

    # Recyclability score
    out["recyclability_score"] = out["carbon_reduction_potential"] if "carbon_reduction_potential" in out.columns else (
        (out["carbon_intensity_virgin"] - out["carbon_intensity_recycled"]) /
        (out["carbon_intensity_virgin"] + 1e-9)
    )

    # Supply chain concentration (lower HHI = better)
    out["supply_concentration_score"] = 1 - out["herfindahl_index"]

    # Green premium indicates market ESG recognition
    max_gp = out["green_premium_per_kg"].max()
    out["green_premium_score"] = out["green_premium_per_kg"] / (max_gp + 1e-9)

    # Composite ESG score (0–100)
    out["esg_composite_score"] = (
        out["carbon_score"] * 35 +
        out["recyclability_score"].clip(0, 1) * 30 +
        out["supply_concentration_score"] * 20 +
        out["green_premium_score"] * 15
    )

    # Green bond eligibility (score > 65 AND carbon score > 0.5)
    out["green_bond_eligible"] = (
        (out["esg_composite_score"] > 65) &
        (out["carbon_score"] > 0.5)
    ).astype(int)

    logger.info(f"ESG scores computed. Avg composite: {out['esg_composite_score'].mean():.1f}/100")
    return out
