# MatRisk AI — Dual-Domain Material Science × Financial Risk System

**Project 1A | Zetheta Algorithms Pvt Ltd | Data Scientist Intern**

> Embeds crystal structure intelligence, physics-constrained property prediction, and material failure modelling directly into financial risk models for commodity trading, infrastructure project finance, insurance catastrophe pricing, and ESG portfolio analytics.

---

## Architecture

```
Data Sources (DS1–DS6)
    │
    ├── Material Science Track
    │     ├── Crystal Graph Neural Network (CGNN)  — PyTorch Geometric
    │     ├── Physics-Informed Neural Network (PINN)  — thermodynamic constraints
    │     └── WGAN-GP  — inverse material design under cost constraints
    │
    ├── Financial Track
    │     ├── XGBoost + LightGBM Ensemble  — Optuna HPO + SHAP explainability
    │     ├── Walk-Forward Commodity Backtest  — ablation A / A+B / A+B+C
    │     └── CoxPH Survival Analysis  — infrastructure RUL & credit risk
    │
    └── Financial Analytics
          ├── PD / LGD / EL Credit Risk Module
          ├── Compound Poisson Cat Model  — TVaR @ 99.5%
          ├── ESG Composite Scoring
          └── Monte Carlo Stress Testing  — 5 scenarios × 10,000 paths
```

---

## Results Summary

| Model | Metric | Result | Benchmark | Status |
|-------|--------|--------|-----------|--------|
| XGBoost — Formation Energy | MAE | 0.0079 eV/atom | ≤ 0.040 | ✅ PASS |
| XGBoost — Band Gap | MAE | 0.0129 eV | ≤ 0.40 | ✅ PASS |
| XGBoost — Bulk Modulus | MAE | 0.783 GPa | ≤ 12.0 | ✅ PASS |
| XGBoost — Shear Modulus | MAE | 0.577 GPa | ≤ 10.0 | ✅ PASS |
| CoxPH Survival | C-index | 0.9734 | > 0.70 | ✅ PASS |
| WGAN-GP | Physical Validity | 100% | > 99% | ✅ PASS |
| Cat Model | TVaR @ 99.5% | $731M | Computed | ✅ DONE |
| Test Suite | pytest | 27/27 passed | > 80% | ✅ PASS |

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/ZethetaIntern/matrisk-ai.git
cd matrisk-ai
pip install -r requirements.txt

# 2. Place raw datasets in data/raw/
#    DS1_material_properties_5500.csv
#    DS2_commodity_prices_10yr.csv
#    DS3_infrastructure_bridges_5000.csv
#    DS4_crossdomain_features_daily.csv
#    DS5_element_prices_monthly.csv
#    DS6_historical_failures_2000.csv

# 3. Run full training pipeline
python -m src.train_pipeline

# 4. Launch dashboard
streamlit run src/dashboard/app.py

# 5. Launch MatRisk Lab simulator
streamlit run src/simulator/matrisk_lab.py --server.port 8502

# 6. Run tests
pytest tests/ -v --cov=src --cov-report=term-missing

# 7. Docker (all services)
cd docker && docker-compose up --build
```

---

## Project Structure

```
matrisk_ai/
├── configs/
│   └── config.yaml                  # All hyperparameters
├── data/
│   ├── raw/                         # DS1–DS6 input datasets
│   ├── processed/                   # Feature-engineered outputs
│   └── features/                    # Saved models & scalers
├── src/
│   ├── utils/helpers.py             # Physics validators, financial metrics
│   ├── features/feature_engineering.py   # 132+ material + 50+ financial features
│   ├── models/
│   │   ├── cgnn_pinn.py             # Crystal GNN + Physics-Informed NN
│   │   ├── ensemble.py              # XGBoost + LightGBM + Optuna + SHAP
│   │   └── wgan_stress.py           # WGAN-GP + Monte Carlo stress engine
│   ├── financial/
│   │   └── credit_insurance.py      # DeepSurv / CoxPH, PD/LGD/EL, Cat model, ESG
│   ├── dashboard/app.py             # 5-page Streamlit dashboard
│   ├── simulator/matrisk_lab.py     # MatRisk Lab gamified simulator (L1 + L2)
│   └── train_pipeline.py            # Master training runner
├── tests/
│   └── test_matrisk.py              # 27 pytest tests
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Dashboard Pages

| Page | Description |
|------|-------------|
| ⚛️ Material Property Predictor | Live XGBoost prediction + SHAP feature importance + physics compliance |
| 📈 Commodity Risk Analyser | Price charts + Bollinger + MQI signals + backtest ablation |
| 🏗️ Infrastructure Credit Risk | CoxPH survival → PD/LGD/EL + risk segmentation + live bridge scorer |
| 🌪️ Insurance Cat Modeller | Loss distribution + EP curve + TVaR @ 99.5% + historical failures |
| 🌱 ESG & Stress Testing | ESG radar + 5-scenario stress table + WGAN generated materials |

---

## MatRisk Lab (Gamified Simulator)

Two-level campaign mode:

- **Level 1 — Tutorial (6 turns):** Manage 3 infrastructure assets and 4 commodity positions through routine events (corrosion alerts, inspection costs, price shocks). Pass by growing portfolio >15% and scoring >600.
- **Level 2 — Material Crisis (10 turns):** Face high-severity scenarios including rare earth supply crisis, climate corrosion acceleration, structural failure discoveries, and novel alloy market disruption. MatRisk AI advisory panel provides turn-by-turn guidance.

---

## Physics Constraints Enforced

All material predictions validated against:
1. **Elastic consistency:** E = 2G(1+ν) = 3K(1−2ν)
2. **Poisson bounds:** −1 < ν < 0.5
3. **Positive definiteness:** K > 0, G > 0, ρ > 0
4. **Thermodynamic stability:** E_f < 0 for stable phases

---

## Stress Test Scenarios

| Scenario | Description | TVaR @ 99.5% |
|----------|-------------|--------------|
| Rare Earth Crisis | 45% RE supply cut → coating degradation | $930M |
| Steel Quality Shift | +20% defect rate → bridge risk spike | $1.20B |
| Climate Corrosion | 2× coastal corrosion rate | $1.37B |
| Recycled Mandate | 50% recycled content law | $503M |
| Novel Alloy Disruption | HEA replaces conventional steel | $501M |

---

## Final Submission

```
git add -A
git commit -m "feat: MatRisk AI v1.0 — complete dual-domain material-finance system

Parts 1-7 complete:
- Crystal GNN + PINN with physics-constrained training
- XGBoost/LightGBM ensemble: all 4 property MAEs below benchmark
- CoxPH survival: C-index 0.97 (target >0.70)
- WGAN-GP: 100% physical validity
- 5-scenario × 10,000-path Monte Carlo stress tests
- 5-page Streamlit dashboard + MatRisk Lab L1+L2 simulator
- 27/27 pytest tests passing
- Docker configured"

git tag v1.0
```

---

*Built by Khushi — Data Scientist Intern, Zetheta Algorithms Pvt Ltd*
