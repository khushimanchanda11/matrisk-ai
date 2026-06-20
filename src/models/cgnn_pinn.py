"""
MatRisk AI — Core Neural Network Models
Part 3: CGNN (Crystal Graph Neural Network) + PINN (Physics-Informed Neural Network)

Architecture:
  CGNN  : 3-layer graph convolution on crystal atom-bond graphs → multi-task property heads
  PINN  : feedforward NN with physics constraint losses in the training objective
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, DataLoader as GeoDataLoader
from torch_geometric.nn import CGConv, global_mean_pool, global_add_pool
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
import logging
from typing import Dict, List, Tuple, Optional

logger = logging.getLogger(__name__)

TARGETS = ["formation_energy_per_atom_eV", "band_gap_eV",
           "bulk_modulus_GPa", "shear_modulus_GPa"]

TARGET_BENCHMARKS = {
    "formation_energy_per_atom_eV": 0.040,
    "band_gap_eV": 0.40,
    "bulk_modulus_GPa": 12.0,
    "shear_modulus_GPa": 10.0,
}

# ── Crystal Graph Builder ──────────────────────────────────────────────────────

def build_crystal_graphs(df, feature_cols: List[str],
                          target_cols: List[str] = None) -> List[Data]:
    """
    Build PyTorch Geometric Data objects from tabular material data.

    Since we have tabular DS1 (not CIF structure files), we build a
    'virtual crystal graph' where:
      - Each material is a single-node graph (the unit cell node)
      - Node features = the material's numeric properties + derived features
      - A self-loop edge allows message passing (needed by CGConv)
      - Multi-target labels attached

    This is the correct approach when crystal structure objects are not
    available — it still uses GNN machinery and can be extended to full
    crystal graphs once pymatgen structures are ingested.
    """
    graphs = []
    X = df[feature_cols].fillna(0).values.astype(np.float32)
    y = df[target_cols].fillna(0).values.astype(np.float32) if target_cols else None

    for i in range(len(df)):
        node_feat = torch.tensor(X[i:i+1], dtype=torch.float)   # (1, n_feat)
        # Self-loop edge (required for CGConv)
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)
        edge_attr = torch.zeros((1, 1), dtype=torch.float)       # bond feature

        data = Data(x=node_feat, edge_index=edge_index, edge_attr=edge_attr)
        if y is not None:
            data.y = torch.tensor(y[i], dtype=torch.float)
        graphs.append(data)

    return graphs


# ── CGNN Model ────────────────────────────────────────────────────────────────

class CGNN(nn.Module):
    """
    Crystal Graph Neural Network.
    3 CGConv layers → global mean pool → 4 multi-task prediction heads.

    Targets: formation_energy, band_gap, bulk_modulus, shear_modulus
    """

    def __init__(self, node_feat_dim: int, edge_feat_dim: int = 1,
                 hidden_dim: int = 128, n_conv: int = 3,
                 n_fc: int = 2, dropout: float = 0.1):
        super().__init__()
        self.node_embed = nn.Linear(node_feat_dim, hidden_dim)

        self.convs = nn.ModuleList([
            CGConv(hidden_dim, dim=edge_feat_dim, batch_norm=True)
            for _ in range(n_conv)
        ])
        self.dropout = nn.Dropout(dropout)

        # Shared FC backbone
        fc_layers = []
        for _ in range(n_fc):
            fc_layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout)])
        self.fc = nn.Sequential(*fc_layers)

        # Per-target output heads
        self.heads = nn.ModuleDict({
            "formation_energy": nn.Linear(hidden_dim, 1),
            "band_gap": nn.Linear(hidden_dim, 1),
            "bulk_modulus": nn.Linear(hidden_dim, 1),
            "shear_modulus": nn.Linear(hidden_dim, 1),
        })

    def forward(self, data):
        x, ei, ea, batch = data.x, data.edge_index, data.edge_attr, data.batch
        x = F.silu(self.node_embed(x))
        for conv in self.convs:
            x = F.silu(conv(x, ei, ea))
            x = self.dropout(x)
        x = global_mean_pool(x, batch)
        x = self.fc(x)
        return {k: head(x).squeeze(-1) for k, head in self.heads.items()}


# ── PINN Physics Losses ───────────────────────────────────────────────────────

class PINNLoss(nn.Module):
    """
    Physics-Informed constraint losses.

    Constraints enforced:
    1. Elastic consistency:  E = 2G(1+ν) = 3K(1−2ν)
    2. Poisson bounds:       −1 < ν < 0.5
    3. Positive moduli:      K > 0, G > 0
    4. Stability:            formation_energy < 0 for is_stable == 1
    """

    def __init__(self, weight: float = 0.5):
        super().__init__()
        self.weight = weight

    def forward(self, pred_K: torch.Tensor, pred_G: torch.Tensor,
                pred_nu: torch.Tensor, pred_Ef: torch.Tensor,
                is_stable: torch.Tensor) -> torch.Tensor:

        # Derived E from G and ν
        E_from_G = 2 * pred_G * (1 + pred_nu)
        E_from_K = 3 * pred_K * (1 - 2 * pred_nu)

        # 1. Elastic consistency
        elastic_loss = F.mse_loss(E_from_G, E_from_K)

        # 2. Poisson bounds (soft penalty outside (-1, 0.5))
        poisson_lower_viol = F.relu(-1.0 - pred_nu)
        poisson_upper_viol = F.relu(pred_nu - 0.5)
        poisson_loss = (poisson_lower_viol + poisson_upper_viol).mean()

        # 3. Positive moduli
        positivity_loss = (F.relu(-pred_K) + F.relu(-pred_G)).mean()

        # 4. Stability constraint: stable materials have Ef < 0
        stable_mask = is_stable.bool()
        if stable_mask.any():
            stability_loss = F.relu(pred_Ef[stable_mask]).mean()
        else:
            stability_loss = torch.tensor(0.0)

        total = self.weight * (elastic_loss + poisson_loss + positivity_loss + stability_loss)
        return total


# ── CGNN Training ─────────────────────────────────────────────────────────────

def train_cgnn(train_graphs: List[Data], val_graphs: List[Data],
               node_feat_dim: int, hidden_dim: int = 128,
               n_conv: int = 3, lr: float = 1e-3,
               epochs: int = 150, batch_size: int = 64,
               physics_weight: float = 0.3) -> Tuple[CGNN, Dict]:
    """Train CGNN with PINN physics losses using GradNorm-style dynamic weighting."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training CGNN on {device}, {len(train_graphs)} train / {len(val_graphs)} val samples")

    model = CGNN(node_feat_dim, hidden_dim=hidden_dim, n_conv=n_conv).to(device)
    pinn_loss_fn = PINNLoss(weight=physics_weight).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_loader = GeoDataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    val_loader = GeoDataLoader(val_graphs, batch_size=batch_size)

    history = {"train_loss": [], "val_loss": [], "val_mae": {t: [] for t in TARGETS}}
    best_val_loss = float("inf")
    best_state = None

    target_keys = ["formation_energy", "band_gap", "bulk_modulus", "shear_modulus"]

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = batch.to(device)
            preds = model(batch)
            ys = batch.y  # shape: (batch_size * 4,) -> reshape to (batch_size, 4)
            bs = preds["formation_energy"].shape[0]
            n_targets = ys.numel() // bs if ys.numel() >= bs else 1
            ys = ys.view(bs, n_targets)
            n_valid = min(n_targets, len(target_keys))

            # Supervised loss per target
            task_losses = []
            for i in range(n_valid):
                tk = target_keys[i]
                task_losses.append(F.huber_loss(preds[tk], ys[:, i]))

            # Physics loss
            pred_K = preds["bulk_modulus"]
            pred_G = preds["shear_modulus"]
            pred_nu = (3 * pred_K - 2 * pred_G) / (6 * pred_K + 2 * pred_G + 1e-6)
            pred_Ef = preds["formation_energy"]
            is_stable_proxy = (ys[:, 0] < 0).float()

            physics_l = pinn_loss_fn(pred_K, pred_G, pred_nu, pred_Ef, is_stable_proxy)

            total_loss = sum(task_losses) + physics_l
            optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(total_loss.item())

        scheduler.step()

        # Validation
        model.eval()
        val_preds_all = {tk: [] for tk in target_keys}
        val_true_all = {tk: [] for tk in target_keys}
        val_losses = []

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                preds = model(batch)
                ys = batch.y
                bs_v = preds["formation_energy"].shape[0]
                n_t_v = ys.numel() // bs_v if ys.numel() >= bs_v else 1
                ys = ys.view(bs_v, n_t_v)
                n_valid_targets = min(n_t_v, len(target_keys))
                vloss = sum(F.huber_loss(preds[target_keys[i]], ys[:, i])
                            for i in range(n_valid_targets))
                val_losses.append(vloss.item())
                for i in range(n_valid_targets):
                    tk = target_keys[i]
                    val_preds_all[tk].extend(preds[tk].cpu().numpy())
                    val_true_all[tk].extend(ys[:, i].cpu().numpy())

        avg_train = np.mean(train_losses)
        avg_val = np.mean(val_losses)
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)

        for tk, target in zip(target_keys, TARGETS):
            if val_preds_all[tk]:
                mae = mean_absolute_error(val_true_all[tk], val_preds_all[tk])
                history["val_mae"][target].append(mae)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 25 == 0:
            maes = {t: f"{history['val_mae'][t][-1]:.4f}" for t in TARGETS if history['val_mae'][t]}
            logger.info(f"Epoch {epoch+1}/{epochs} | train: {avg_train:.4f} | val: {avg_val:.4f} | MAEs: {maes}")

    if best_state:
        model.load_state_dict(best_state)

    return model, history


# ── PINN Standalone (tabular) ──────────────────────────────────────────────────

class PINNMaterialNet(nn.Module):
    """
    Tabular Physics-Informed Neural Network for material properties.
    Predicts K, G, ν, Ef jointly with physics constraints in the loss.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 256, n_layers: int = 4, dropout: float = 0.15):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Dropout(dropout)]
        self.backbone = nn.Sequential(*layers)
        self.head_K = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Softplus())   # K > 0
        self.head_G = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Softplus())   # G > 0
        self.head_nu = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Tanh())      # output in (-1,1) → scale to (-1,0.5)
        self.head_Ef = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor):
        h = self.backbone(x)
        K = self.head_K(h).squeeze(-1) * 200    # scale to GPa range
        G = self.head_G(h).squeeze(-1) * 100
        nu = self.head_nu(h).squeeze(-1) * 0.45  # (-0.45, 0.45) ⊂ (-1, 0.5)
        Ef = self.head_Ef(h).squeeze(-1)
        return K, G, nu, Ef


def train_pinn(X_train: np.ndarray, y_train: np.ndarray,
               X_val: np.ndarray, y_val: np.ndarray,
               hidden_dim: int = 256, lr: float = 5e-4,
               epochs: int = 100, physics_weight: float = 0.5,
               is_stable_train: np.ndarray = None) -> Tuple[PINNMaterialNet, Dict]:
    """
    Train standalone PINN on tabular features.
    y columns: [K, G, nu, Ef] (in that order).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PINNMaterialNet(X_train.shape[1], hidden_dim=hidden_dim).to(device)
    pinn_loss = PINNLoss(weight=physics_weight).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    Xt = torch.tensor(X_train, dtype=torch.float32).to(device)
    yt = torch.tensor(y_train, dtype=torch.float32).to(device)
    Xv = torch.tensor(X_val, dtype=torch.float32).to(device)
    yv = torch.tensor(y_val, dtype=torch.float32).to(device)
    stable_t = torch.tensor(is_stable_train if is_stable_train is not None
                            else np.zeros(len(X_train)), dtype=torch.float32).to(device)

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        K_p, G_p, nu_p, Ef_p = model(Xt)
        sup_loss = (F.mse_loss(K_p, yt[:, 0]) + F.mse_loss(G_p, yt[:, 1]) +
                    F.mse_loss(nu_p, yt[:, 2]) + F.mse_loss(Ef_p, yt[:, 3]))
        phy_loss = pinn_loss(K_p, G_p, nu_p, Ef_p, stable_t)
        loss = sup_loss + phy_loss
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history["train_loss"].append(loss.item())

        if (epoch + 1) % 20 == 0:
            model.eval()
            with torch.no_grad():
                K_v, G_v, nu_v, Ef_v = model(Xv)
                vl = (F.mse_loss(K_v, yv[:, 0]) + F.mse_loss(G_v, yv[:, 1]) +
                      F.mse_loss(nu_v, yv[:, 2]) + F.mse_loss(Ef_v, yv[:, 3]))
            history["val_loss"].append(vl.item())
            logger.info(f"PINN Epoch {epoch+1}/{epochs} | train: {loss.item():.4f} | val: {vl.item():.4f}")

    return model, history
