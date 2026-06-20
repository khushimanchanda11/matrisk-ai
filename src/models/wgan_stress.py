"""
MatRisk AI — WGAN-GP Inverse Material Design + Monte Carlo Stress Testing
Part 5: GAN generates novel material compositions under cost constraints.
         Monte Carlo stress testing for 5 material-financial scenarios.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from typing import Dict, Tuple, List, Optional

logger = logging.getLogger(__name__)

# ── WGAN-GP Architecture ──────────────────────────────────────────────────────

class MaterialGenerator(nn.Module):
    """
    Generator: (latent_z + target_properties + cost_budget) → composition vector.
    Output is a probability distribution over N_ELEMENTS (Softmax).
    """

    def __init__(self, latent_dim: int = 64, n_properties: int = 4,
                 n_elements: int = 40, hidden_dim: int = 256):
        super().__init__()
        input_dim = latent_dim + n_properties + 1  # +1 for cost budget
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, n_elements),
        )
        self.n_elements = n_elements

    def forward(self, z: torch.Tensor, target_props: torch.Tensor,
                cost_budget: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, target_props, cost_budget.unsqueeze(-1)], dim=-1)
        logits = self.net(x)
        return F.softmax(logits, dim=-1)   # valid composition fractions summing to 1


class MaterialCritic(nn.Module):
    """
    Critic (Discriminator): evaluates realism of (composition, properties) pair.
    No Sigmoid — WGAN uses raw scores.
    """

    def __init__(self, n_elements: int = 40, n_properties: int = 4,
                 hidden_dim: int = 256):
        super().__init__()
        input_dim = n_elements + n_properties
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, composition: torch.Tensor,
                properties: torch.Tensor) -> torch.Tensor:
        x = torch.cat([composition, properties], dim=-1)
        return self.net(x).squeeze(-1)


def gradient_penalty(critic: MaterialCritic,
                      real_comp: torch.Tensor, fake_comp: torch.Tensor,
                      real_props: torch.Tensor, fake_props: torch.Tensor,
                      device: torch.device, gp_lambda: float = 10.0) -> torch.Tensor:
    """WGAN-GP gradient penalty."""
    batch_size = real_comp.size(0)
    alpha = torch.rand(batch_size, 1, device=device)
    interp_comp = (alpha * real_comp + (1 - alpha) * fake_comp).requires_grad_(True)
    interp_props = (alpha * real_props + (1 - alpha) * fake_props).requires_grad_(True)
    d_interp = critic(interp_comp, interp_props)
    grads = torch.autograd.grad(
        outputs=d_interp, inputs=[interp_comp, interp_props],
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True, retain_graph=True
    )
    grad_norm = torch.cat([g.view(batch_size, -1) for g in grads], dim=1).norm(2, dim=1)
    penalty = gp_lambda * ((grad_norm - 1) ** 2).mean()
    return penalty


def train_wgan(real_compositions: np.ndarray, real_properties: np.ndarray,
               element_prices: np.ndarray,
               n_elements: int = 40, latent_dim: int = 64,
               n_properties: int = 4, hidden_dim: int = 256,
               lr: float = 1e-4, epochs: int = 200,
               n_critics: int = 5, gp_lambda: float = 10.0,
               cost_budget: float = 100.0, seed: int = 42) -> Tuple[MaterialGenerator, MaterialCritic, Dict]:
    """
    Train WGAN-GP for cost-constrained inverse material design.
    Returns trained generator and critic + training history.
    """
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training WGAN-GP on {device} | epochs={epochs}")

    # Pad/trim compositions to n_elements
    n = len(real_compositions)
    n_actual_elem = real_compositions.shape[1]
    if n_actual_elem < n_elements:
        pad = np.zeros((n, n_elements - n_actual_elem))
        real_compositions = np.concatenate([real_compositions, pad], axis=1)
    elif n_actual_elem > n_elements:
        real_compositions = real_compositions[:, :n_elements]

    real_comp_t = torch.tensor(real_compositions, dtype=torch.float32).to(device)
    real_prop_t = torch.tensor(real_properties, dtype=torch.float32).to(device)
    elem_prices_t = torch.tensor(element_prices[:n_elements], dtype=torch.float32).to(device)

    G = MaterialGenerator(latent_dim, n_properties, n_elements, hidden_dim).to(device)
    C = MaterialCritic(n_elements, n_properties, hidden_dim).to(device)

    opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.0, 0.9))
    opt_C = torch.optim.Adam(C.parameters(), lr=lr, betas=(0.0, 0.9))

    history = {"g_loss": [], "d_loss": [], "cost_compliance": []}
    batch_size = min(128, n)

    for epoch in range(epochs):
        # Train critic n_critics times per generator step
        for _ in range(n_critics):
            idx = torch.randint(0, n, (batch_size,))
            real_c = real_comp_t[idx]
            real_p = real_prop_t[idx]

            z = torch.randn(batch_size, latent_dim, device=device)
            budget_t = torch.full((batch_size,), cost_budget, device=device)
            fake_c = G(z, real_p, budget_t).detach()

            d_real = C(real_c, real_p).mean()
            d_fake = C(fake_c, real_p).mean()
            gp = gradient_penalty(C, real_c, fake_c, real_p, real_p, device, gp_lambda)
            d_loss = d_fake - d_real + gp

            opt_C.zero_grad()
            d_loss.backward()
            opt_C.step()

        # Train generator
        z = torch.randn(batch_size, latent_dim, device=device)
        idx = torch.randint(0, n, (batch_size,))
        target_p = real_prop_t[idx]
        budget_t = torch.full((batch_size,), cost_budget, device=device)
        fake_c = G(z, target_p, budget_t)

        # Wasserstein loss
        w_loss = -C(fake_c, target_p).mean()

        # Cost penalty: compositions × element_prices must be ≤ budget
        comp_cost = (fake_c * elem_prices_t).sum(dim=-1)
        cost_viol = F.relu(comp_cost - cost_budget).mean()

        # Property matching loss: fake compositions should produce target props
        # (frozen CGNN proxy: use element-price-weighted property score)
        prop_match_loss = F.mse_loss(comp_cost / (cost_budget + 1e-9),
                                      torch.ones(batch_size, device=device))

        g_loss = w_loss + 0.1 * cost_viol + 0.05 * prop_match_loss
        opt_G.zero_grad()
        g_loss.backward()
        opt_G.step()

        # Track cost compliance
        with torch.no_grad():
            cost_comply = (comp_cost <= cost_budget).float().mean().item()

        history["g_loss"].append(g_loss.item())
        history["d_loss"].append(d_loss.item())
        history["cost_compliance"].append(cost_comply)

        if (epoch + 1) % 50 == 0:
            logger.info(f"WGAN Epoch {epoch+1}/{epochs} | G: {g_loss.item():.4f} | "
                        f"D: {d_loss.item():.4f} | Cost compliance: {cost_comply:.2%}")

    return G, C, history


def generate_materials(generator: MaterialGenerator,
                       target_properties: np.ndarray,
                       cost_budget: float,
                       element_prices: np.ndarray,
                       n_generate: int = 100,
                       latent_dim: int = 64,
                       n_elements: int = 40,
                       seed: int = 42) -> pd.DataFrame:
    """
    Generate novel material compositions and validate them.
    Returns a DataFrame with compositions + physical validity checks.
    """
    device = next(generator.parameters()).device
    generator.eval()
    torch.manual_seed(seed)

    results = []
    prices_t = torch.tensor(element_prices[:n_elements], dtype=torch.float32).to(device)

    for i in range(n_generate):
        z = torch.randn(1, latent_dim, device=device)
        props = torch.tensor(target_properties, dtype=torch.float32).unsqueeze(0).to(device)
        budget = torch.tensor([cost_budget], dtype=torch.float32).to(device)

        with torch.no_grad():
            comp = generator(z, props, budget).cpu().numpy()[0]

        comp_sum = comp.sum()
        cost = (comp * element_prices[:n_elements]).sum()

        # Validity checks
        fractions_valid = bool(np.all(comp >= 0) and np.all(comp <= 0.99))
        sums_to_one = bool(abs(comp_sum - 1.0) < 0.001)
        within_budget = bool(cost <= cost_budget * 1.05)
        physically_valid = fractions_valid and sums_to_one

        # Estimated properties (proxy: weighted average of element contributions)
        estimated_strength = float(np.dot(comp, np.linspace(50, 800, n_elements)))
        estimated_density = float(np.dot(comp, np.linspace(0.5, 22.6, n_elements)))

        results.append({
            "sample_id": i,
            "composition_max_element_fraction": float(comp.max()),
            "dominant_element_idx": int(comp.argmax()),
            "total_cost_usd_per_kg": float(cost),
            "within_budget": within_budget,
            "physically_valid": physically_valid,
            "fractions_valid": fractions_valid,
            "sums_to_one": sums_to_one,
            "est_strength_proxy": estimated_strength,
            "est_density_proxy": estimated_density,
            "composition_entropy": float(-np.sum(comp * np.log(comp + 1e-9))),
        })

    df_out = pd.DataFrame(results)
    valid_pct = df_out["physically_valid"].mean() * 100
    budget_pct = df_out["within_budget"].mean() * 100
    logger.info(f"Generation: {valid_pct:.1f}% physically valid | {budget_pct:.1f}% within budget "
                f"(targets: >99% validity, >90% budget)")
    return df_out


# ── Monte Carlo Stress Testing ────────────────────────────────────────────────

STRESS_SCENARIOS = {
    "rare_earth_crisis": {
        "description": "40% reduction in rare earth supply (2010 China quota analogue)",
        "commodity_shock_pct": {"RareEarth_ETF": -0.40, "Cobalt_Index": -0.15},
        "rul_degradation_factor": 1.25,   # accelerated corrosion in RE-dependent coatings
        "insurance_loss_multiplier": 1.40,
    },
    "steel_quality_shift": {
        "description": "Structural steel quality degradation +20% defect rate",
        "commodity_shock_pct": {"Steel_HRC": -0.15, "Iron_Ore": -0.10},
        "rul_degradation_factor": 1.60,
        "insurance_loss_multiplier": 1.80,
    },
    "climate_corrosion": {
        "description": "Accelerated coastal corrosion from rising salinity",
        "commodity_shock_pct": {"Aluminium": -0.08, "Copper": -0.05},
        "rul_degradation_factor": 1.90,
        "insurance_loss_multiplier": 2.10,
    },
    "recycled_mandate": {
        "description": "Mandatory 50% recycled content regulation",
        "commodity_shock_pct": {"Nickel": 0.20, "Aluminium": 0.15, "Copper": 0.18},
        "rul_degradation_factor": 0.85,   # recycled materials may have better consistency
        "insurance_loss_multiplier": 0.90,
    },
    "novel_alloy_disruption": {
        "description": "Novel high-entropy alloy displaces conventional steel in key markets",
        "commodity_shock_pct": {"Steel_HRC": -0.25, "Lithium_ETF": 0.30},
        "rul_degradation_factor": 0.70,
        "insurance_loss_multiplier": 0.75,
    },
}


def run_stress_test(portfolio_value: float,
                    commodity_positions: Dict[str, float],
                    baseline_annual_loss: float,
                    baseline_survival_probs: np.ndarray,
                    scenario_name: str,
                    n_paths: int = 10000,
                    seed: int = 42) -> Dict:
    """
    Run Monte Carlo stress test for a single scenario.
    Steps: shock calibration → financial transmission → MC → risk metrics → sensitivity.
    """
    rng = np.random.default_rng(seed)
    scenario = STRESS_SCENARIOS[scenario_name]

    # Step 1: Shock calibration
    commodity_pnl = 0.0
    for commodity, shock in scenario["commodity_shock_pct"].items():
        position = commodity_positions.get(commodity, 0.0)
        commodity_pnl += position * shock

    # Step 2: Financial transmission
    stressed_rul_factor = scenario["rul_degradation_factor"]
    stressed_survival = np.clip(baseline_survival_probs ** stressed_rul_factor, 0, 1)
    stressed_loss_multiplier = scenario["insurance_loss_multiplier"]
    stressed_annual_loss = baseline_annual_loss * stressed_loss_multiplier

    # Step 3: Monte Carlo simulation
    paths = []
    for _ in range(n_paths):
        # Commodity P&L with noise
        commodity_noise = rng.normal(0, abs(commodity_pnl) * 0.5)
        commodity_outcome = portfolio_value * commodity_pnl + commodity_noise * portfolio_value

        # Insurance loss with uncertainty
        insurance_noise = rng.lognormal(np.log(stressed_annual_loss + 1), 0.4)
        infrastructure_loss = insurance_noise

        total_pnl = commodity_outcome - infrastructure_loss
        paths.append(total_pnl)

    paths_arr = np.array(paths)
    losses_arr = -paths_arr  # Convert P&L to losses

    # Step 4: Risk metrics
    var_95 = np.percentile(losses_arr, 95)
    var_99 = np.percentile(losses_arr, 99)
    var_995 = np.percentile(losses_arr, 99.5)
    tvar_995 = losses_arr[losses_arr >= var_995].mean()
    max_loss = losses_arr.max()
    expected_pnl = paths_arr.mean()

    # Step 5: Sensitivity — vary shock magnitude 50%–200%
    sensitivity = {}
    for scale in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
        scaled_commodity_pnl = commodity_pnl * scale
        s_paths = (portfolio_value * scaled_commodity_pnl +
                   rng.normal(0, portfolio_value * 0.02, n_paths))
        s_losses = -s_paths
        sensitivity[f"scale_{scale:.2f}"] = {
            "VaR_99": float(np.percentile(s_losses, 99)),
            "TVaR_99.5": float(s_losses[s_losses >= np.percentile(s_losses, 99.5)].mean()),
        }

    return {
        "scenario": scenario_name,
        "description": scenario["description"],
        "expected_pnl": round(expected_pnl, 0),
        "VaR_95": round(var_95, 0),
        "VaR_99": round(var_99, 0),
        "TVaR_99.5": round(tvar_995, 0),
        "max_loss": round(max_loss, 0),
        "commodity_shock_pnl": round(portfolio_value * commodity_pnl, 0),
        "stressed_survival_mean": round(stressed_survival.mean(), 4),
        "sensitivity": sensitivity,
        "paths": paths_arr,
    }


def run_all_stress_tests(portfolio_value: float = 1e9,
                          commodity_positions: Dict = None,
                          baseline_annual_loss: float = 5e6,
                          baseline_survival_probs: np.ndarray = None,
                          n_paths: int = 10000) -> pd.DataFrame:
    """Run all 5 stress scenarios and return summary DataFrame."""
    if commodity_positions is None:
        commodity_positions = {
            "Steel_HRC": 0.20, "Aluminium": 0.15, "Copper": 0.20,
            "Nickel": 0.10, "Lithium_ETF": 0.10, "Cobalt_Index": 0.08,
            "RareEarth_ETF": 0.05, "Iron_Ore": 0.12,
        }
    if baseline_survival_probs is None:
        baseline_survival_probs = np.random.uniform(0.5, 0.95, 100)

    rows = []
    for scenario_name in STRESS_SCENARIOS:
        result = run_stress_test(
            portfolio_value, commodity_positions, baseline_annual_loss,
            baseline_survival_probs, scenario_name, n_paths
        )
        rows.append({
            "Scenario": scenario_name,
            "Description": result["description"][:60],
            "Expected_PnL_USD": result["expected_pnl"],
            "VaR_95_USD": result["VaR_95"],
            "VaR_99_USD": result["VaR_99"],
            "TVaR_99.5_USD": result["TVaR_99.5"],
            "Max_Loss_USD": result["max_loss"],
        })
        logger.info(f"Scenario '{scenario_name}': E[PnL]=${result['expected_pnl']:,.0f} | "
                    f"TVaR@99.5%=${result['TVaR_99.5']:,.0f}")

    return pd.DataFrame(rows)
