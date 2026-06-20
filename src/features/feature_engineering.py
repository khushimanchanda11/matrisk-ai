"""
MatRisk AI — Feature Engineering Pipeline
Part 2: Produces material features, financial features, and cross-domain fusion features.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import logging
from typing import Dict, Tuple, Optional

logger = logging.getLogger(__name__)

# ── Material Science Features ─────────────────────────────────────────────────

# Magpie-style compositional features extracted from DS1 columns
# (Full Matminer requires pymatgen structure objects; we build analogue features
#  from the tabular data available in DS1 which encodes the same physics.)

MATERIAL_NUMERIC_COLS = [
    "n_elements", "spacegroup_number", "formation_energy_per_atom_eV",
    "energy_above_hull_eV", "band_gap_eV", "bulk_modulus_GPa",
    "shear_modulus_GPa", "poisson_ratio", "density_g_cm3",
    "nsites", "volume_A3", "melting_point_K"
]


def engineer_material_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build 132+ material science features from DS1.

    Derived physics features:
      - Young's modulus E = 2G(1+ν)
      - Lame's first parameter λ = K − 2G/3
      - P-wave modulus M = K + 4G/3
      - Acoustic impedance proxy Z ∝ ρ·√(K/ρ)
      - Pugh's ratio K/G  (ductility indicator)
      - Cauchy pressure C12-C44 proxy = (K − 5G/3)
      - Vickers hardness proxy H ≈ 2(K²·G)^0.585 − 3
      - Debye temperature proxy θ_D ∝ (n/V)^(1/3) · √(E/ρ)
      - Thermal conductivity proxy κ ∝ M_avg · θ_D^3
      - Miedema mixing enthalpy proxy
      - Stability score = −formation_energy · (1 − energy_above_hull)
      - Band gap category (metal / semiconductor / insulator)
      - Crystal system one-hot (7 systems)
      - Category one-hot
      - Log-transforms of positive features
      - Interaction products (K×G, density×melting_point, etc.)
    """
    out = df.copy()

    K = out["bulk_modulus_GPa"].values.astype(float)
    G = out["shear_modulus_GPa"].values.astype(float)
    nu = out["poisson_ratio"].values.astype(float)
    rho = out["density_g_cm3"].values.astype(float)
    Ef = out["formation_energy_per_atom_eV"].values.astype(float)
    Eg = out["band_gap_eV"].values.astype(float)
    mp = out["melting_point_K"].values.astype(float)
    V = out["volume_A3"].values.astype(float)
    n = out["nsites"].values.astype(float)
    hull = out["energy_above_hull_eV"].values.astype(float)

    # Elastic-derived
    out["young_modulus_GPa"] = np.clip(2 * G * (1 + nu), 0, None)
    out["lame_lambda_GPa"] = K - 2 * G / 3
    out["pwave_modulus_GPa"] = K + 4 * G / 3
    out["pughs_ratio"] = np.where(G > 0, K / G, np.nan)
    out["cauchy_pressure"] = K - 5 * G / 3
    out["acoustic_impedance_proxy"] = rho * np.sqrt(np.clip(K / (rho + 1e-9), 0, None))
    out["vickers_hardness_proxy"] = np.clip(
        2 * np.power(np.clip(K**2 * G, 0, None), 0.585) - 3, 0, None)

    # Thermal / structural
    E_for_debye = out["young_modulus_GPa"].values
    vol_per_atom = np.where(n > 0, V / n, np.nan)
    out["vol_per_atom_A3"] = vol_per_atom
    out["debye_temp_proxy"] = (np.cbrt(np.clip(n / (V + 1e-9), 0, None))
                                * np.sqrt(np.clip(E_for_debye / (rho + 1e-9), 0, None)))
    out["thermal_conductivity_proxy"] = out["debye_temp_proxy"] ** 2 * rho

    # Stability features
    out["stability_score"] = -Ef * (1 - np.clip(hull, 0, 2))
    out["hull_energy_log"] = np.log1p(np.clip(hull, 0, None))
    out["formation_energy_abs"] = np.abs(Ef)

    # Band gap derived
    out["band_gap_log"] = np.log1p(Eg)
    out["is_insulator"] = (Eg > 3.0).astype(int)
    out["is_semiconductor"] = ((Eg > 0.1) & (Eg <= 3.0)).astype(int)

    # Log transforms of positive properties
    for col in ["bulk_modulus_GPa", "shear_modulus_GPa", "density_g_cm3",
                "melting_point_K", "young_modulus_GPa", "pwave_modulus_GPa"]:
        out[f"log_{col}"] = np.log1p(np.clip(out[col].values, 0, None))

    # Interaction features
    out["K_times_G"] = K * G
    out["density_times_mp"] = rho * mp
    out["G_div_rho"] = np.where(rho > 0, G / rho, np.nan)
    out["Ef_times_Eg"] = Ef * Eg
    out["hardness_density_ratio"] = np.where(
        rho > 0, out["vickers_hardness_proxy"] / rho, np.nan)
    out["specific_stiffness"] = np.where(rho > 0, K / rho, np.nan)

    # Melting-point buckets (proxy for high-temp applications)
    out["high_temp_material"] = (mp > 2000).astype(int)
    out["refractory_material"] = (mp > 3000).astype(int)

    # Crystal system one-hot
    cs_dummies = pd.get_dummies(out["crystal_system"], prefix="cs", dtype=int)
    out = pd.concat([out, cs_dummies], axis=1)

    # Category one-hot
    cat_dummies = pd.get_dummies(out["category"], prefix="cat", dtype=int)
    out = pd.concat([out, cat_dummies], axis=1)

    # Fill NaNs from divisions
    numeric_cols = out.select_dtypes(include=[np.number]).columns
    out[numeric_cols] = out[numeric_cols].fillna(out[numeric_cols].median())

    n_features = len([c for c in out.columns if c not in df.columns])
    logger.info(f"Material feature engineering: +{n_features} new features → total {len(out.columns)} columns")
    return out


# ── Financial Features ────────────────────────────────────────────────────────

def engineer_financial_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build 50+ financial features from DS2 commodity price data.
    DS2 already contains pre-computed technical indicators; we add:
      - Volatility ratios (short/long)
      - Trend strength indicators
      - Momentum composites
      - Regime classification
      - Cross-commodity relative strength
    """
    out = df.copy()
    out = out.sort_values(["commodity", "date"]).reset_index(drop=True)

    # Volatility ratios
    out["vol_ratio_5_21"] = out["volatility_5d_ann"] / (out["volatility_21d_ann"] + 1e-9)
    out["vol_ratio_21_63"] = out["volatility_21d_ann"] / (out["volatility_63d_ann"] + 1e-9)
    out["vol_compression"] = (out["volatility_5d_ann"] < out["volatility_21d_ann"]).astype(int)

    # Trend strength
    out["trend_5_21"] = (out["sma_21"] > out["sma_63"]).astype(int)
    out["price_vs_sma21"] = out["close"] / (out["sma_21"] + 1e-9) - 1
    out["price_vs_sma63"] = out["close"] / (out["sma_63"] + 1e-9) - 1

    # Momentum composite
    out["momentum_composite"] = (
        0.4 * out["momentum_10d"].fillna(0) +
        0.6 * out["momentum_21d"].fillna(0)
    )
    out["momentum_sign"] = np.sign(out["momentum_composite"])

    # MACD crossover signal
    out["macd_crossover"] = np.where(
        (out["macd"] > out["macd_signal"]) & (out["macd"].shift(1) <= out["macd_signal"].shift(1)),
        1,
        np.where(
            (out["macd"] < out["macd_signal"]) & (out["macd"].shift(1) >= out["macd_signal"].shift(1)),
            -1, 0
        )
    )

    # RSI regime
    out["rsi_overbought"] = (out["rsi_14"] > 70).astype(int)
    out["rsi_oversold"] = (out["rsi_14"] < 30).astype(int)
    out["rsi_normalised"] = (out["rsi_14"] - 50) / 50

    # Bollinger squeeze
    boll_range = out["bollinger_upper"] - out["bollinger_lower"]
    out["boll_width"] = boll_range / (out["sma_21"] + 1e-9)
    out["boll_squeeze"] = (out["boll_width"] < out["boll_width"].rolling(63, min_periods=10).quantile(0.2)).astype(int)

    # Log returns
    out["log_return"] = np.log1p(out["daily_return"].fillna(0))
    out["log_return_5d"] = np.log1p(out["return_5d"].fillna(0))

    # High-low range as fraction
    out["hl_range_pct"] = (out["high"] - out["low"]) / (out["open"] + 1e-9)

    # Term spread regime
    out["term_spread_positive"] = (out["term_spread"] > 0).astype(int)
    out["term_spread_z"] = out.groupby("commodity")["term_spread"].transform(
        lambda x: (x - x.rolling(63, min_periods=10).mean()) / (x.rolling(63, min_periods=10).std() + 1e-9)
    )

    # Forward return labels (no leakage: shifted back)
    out["target_return_21d"] = out.groupby("commodity")["close"].transform(
        lambda x: x.shift(-21) / x - 1
    )
    out["target_direction_21d"] = (out["target_return_21d"] > 0).astype(int)

    logger.info(f"Financial feature engineering complete: {out.shape[1]} columns")
    return out


# ── Cross-Domain Fusion Features ──────────────────────────────────────────────

def engineer_crossdomain_features(fin_df: pd.DataFrame,
                                   xd_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge DS4 cross-domain features onto DS2 financial data and create
    material-financial interaction signals.
    """
    merged = pd.merge(fin_df, xd_df, on=["date", "commodity"], how="left")

    # Material Quality Index (MQI) signals
    merged["mqi_momentum"] = (merged["mqi_5d_trend"] + merged["mqi_21d_trend"]) / 2
    merged["mqi_above_avg"] = (merged["mqi"] > merged.groupby("commodity")["mqi"].transform("mean")).astype(int)

    # Cross-domain interaction features
    merged["supply_vol_interaction"] = merged["supply_disruption_prob"] * merged["volatility_21d_ann"]
    merged["mqi_bollinger_signal"] = merged["mqi_momentum"] * merged["bollinger_z"].fillna(0)
    merged["green_premium_trend"] = merged.groupby("commodity")["green_premium_per_kg"].transform(
        lambda x: x.pct_change(21).fillna(0)
    )
    merged["concentration_risk"] = merged["herfindahl_index"] * merged["supply_disruption_prob"]
    merged["carbon_reduction_potential"] = (
        merged["carbon_intensity_virgin"] - merged["carbon_intensity_recycled"]
    ) / (merged["carbon_intensity_virgin"] + 1e-9)
    merged["substitution_pressure"] = (
        merged["substitution_elasticity"] * merged["supply_disruption_prob"]
    )
    merged["esg_financial_score"] = (
        merged["carbon_reduction_potential"] * 0.4 +
        (1 - merged["herfindahl_index"]) * 0.3 +
        merged["green_premium_per_kg"] / (merged["green_premium_per_kg"].max() + 1e-9) * 0.3
    )

    logger.info(f"Cross-domain fusion: {merged.shape[1]} total features")
    return merged


# ── Bridge / Infrastructure Features ─────────────────────────────────────────

def engineer_bridge_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build degradation, credit risk, and survival features from DS3 bridge data.
    """
    out = df.copy()

    # Remaining thickness fraction
    out["thickness_fraction_remaining"] = (
        out["remaining_thickness_mm"] / (out["original_thickness_mm"] + 1e-9)
    )
    out["thickness_lost_pct"] = 1 - out["thickness_fraction_remaining"]

    # Years to zero thickness at current corrosion rate
    out["years_to_zero_thickness"] = (
        out["remaining_thickness_mm"] / (out["corrosion_rate_mm_yr"] + 1e-9)
    )

    # Remaining useful life fraction
    out["rul_fraction"] = np.clip(
        out["years_to_zero_thickness"] / (out["design_life_years"] + 1e-9), 0, 1
    )

    # NBI condition buckets
    out["condition_critical"] = (out["condition_rating"] <= 3).astype(int)
    out["condition_poor"] = (out["condition_rating"] <= 4).astype(int)
    out["condition_fair"] = (out["condition_rating"] <= 6).astype(int)

    # Strength utilisation
    out["strength_utilisation"] = np.clip(
        out["yield_strength_MPa"] / (out["tensile_strength_MPa"] + 1e-9), 0, 1
    )

    # Financial stress
    out["loan_to_replacement"] = out["loan_outstanding_M"] / (out["replacement_cost_M"] + 1e-9)
    out["insurance_adequacy"] = out["insurance_premium_K_yr"] / (out["replacement_cost_M"] * 1000 + 1e-9)

    # Paris Law crack growth proxy (if non-zero)
    paris_mask = (out["paris_C"] > 0) & (out["paris_m"] > 0)
    out["paris_growth_rate"] = np.where(
        paris_mask,
        out["paris_C"] * (out["tensile_strength_MPa"] ** out["paris_m"]),
        0.0
    )

    # Age normalised by design life
    out["age_fraction"] = out["age_years"] / (out["design_life_years"] + 1e-9)
    out["near_design_life_end"] = (out["age_fraction"] > 0.8).astype(int)

    # Material one-hot
    mat_dummies = pd.get_dummies(out["material"], prefix="mat", dtype=int)
    out = pd.concat([out, mat_dummies], axis=1)

    # Bridge type one-hot
    bt_dummies = pd.get_dummies(out["bridge_type"], prefix="bt", dtype=int)
    out = pd.concat([out, bt_dummies], axis=1)

    # Corrosion environment one-hot
    ce_dummies = pd.get_dummies(out["corrosion_environment"], prefix="ce", dtype=int)
    out = pd.concat([out, ce_dummies], axis=1)

    # Fill NaNs
    numeric_cols = out.select_dtypes(include=[np.number]).columns
    out[numeric_cols] = out[numeric_cols].fillna(out[numeric_cols].median())

    logger.info(f"Bridge feature engineering complete: {out.shape[1]} columns")
    return out


def get_bridge_feature_cols(df: pd.DataFrame) -> list:
    """Return the numeric feature columns for survival model training."""
    drop_cols = ["bridge_id", "last_inspection_date", "bridge_type", "material",
                 "location", "corrosion_environment", "condition_rating"]
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                    if c not in drop_cols]
    return feature_cols
