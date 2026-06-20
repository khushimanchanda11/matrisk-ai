"""
MatRisk AI — Streamlit Dashboard (Part 6)
5 pages: Material Property Predictor | Commodity Risk Analyser |
         Infrastructure Credit Risk | Insurance Cat Modeller | ESG & Stress Tester
"""
import sys, json, pickle, warnings
import numpy as np, pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MatRisk AI",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent.parent.parent
FEAT = BASE / "data/features"
PROC = BASE / "data/processed"
RAW  = BASE / "data/raw"

# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stSidebar"] { background: #0f1117; }
.metric-card { background:#1a1d2e; border-radius:10px; padding:16px 20px; border-left:4px solid #4f8ef7; }
.pass-badge  { background:#0d4f2e; color:#2ecc71; padding:3px 10px; border-radius:12px; font-size:12px; font-weight:700; }
.fail-badge  { background:#4f0d0d; color:#e74c3c; padding:3px 10px; border-radius:12px; font-size:12px; font-weight:700; }
h1 { color:#4f8ef7 !important; }
</style>
""", unsafe_allow_html=True)

# ── Cache loaders ─────────────────────────────────────────────────────────────
@st.cache_data
def load_all():
    data = {}
    try:
        with open(FEAT/"feature_cols.json") as f: data["meta"] = json.load(f)
        with open(FEAT/"ensemble_metrics.json") as f: data["ens_metrics"] = json.load(f)
        with open(FEAT/"shap_summaries.json") as f: data["shap"] = json.load(f)
        with open(FEAT/"survival_metrics.json") as f: data["surv"] = json.load(f)
        with open(FEAT/"cat_model_results.json") as f: data["cat"] = json.load(f)
        with open(FEAT/"backtest_results.json") as f: data["backtest"] = json.load(f)
        data["credit"]    = pd.read_csv(PROC/"credit_risk_output.csv")
        data["stress"]    = pd.read_csv(PROC/"stress_test_results.csv")
        data["esg"]       = pd.read_csv(PROC/"esg_scores.csv")
        data["gen_mats"]  = pd.read_csv(PROC/"generated_materials.csv")
        data["bridges"]   = pd.read_csv(PROC/"bridge_features.csv")
        data["commodity"] = pd.read_csv(PROC/"commodity_features.csv", parse_dates=["date"])
        data["materials"] = pd.read_csv(PROC/"materials_features.csv")
    except Exception as e:
        st.error(f"Data load error: {e}")
    return data

@st.cache_resource
def load_models():
    models = {}
    try:
        for t in ["formation_energy_per_atom_eV","band_gap_eV","bulk_modulus_GPa","shear_modulus_GPa"]:
            safe = t.replace("/","_")
            with open(FEAT/f"xgb_{safe}.pkl","rb") as f: models[f"xgb_{t}"] = pickle.load(f)
        with open(FEAT/"material_scaler.pkl","rb") as f: models["scaler"] = pickle.load(f)
        with open(FEAT/"coxph_model.pkl","rb") as f: models["coxph"] = pickle.load(f)
    except Exception as e:
        st.warning(f"Some models not loaded: {e}")
    return models

D = load_all()
M = load_models()

# ── Sidebar nav ───────────────────────────────────────────────────────────────
st.sidebar.image("https://img.shields.io/badge/MatRisk-AI-4f8ef7?style=for-the-badge", width=200)
st.sidebar.title("Navigation")
PAGE = st.sidebar.radio("", [
    "⚛️  Material Property Predictor",
    "📈  Commodity Risk Analyser",
    "🏗️  Infrastructure Credit Risk",
    "🌪️  Insurance Cat Modeller",
    "🌱  ESG & Stress Testing",
])
st.sidebar.markdown("---")
st.sidebar.markdown("**MatRisk AI v1.0**  \nZetheta Algorithms Pvt Ltd  \nIntern: Data Scientist")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Material Property Predictor
# ══════════════════════════════════════════════════════════════════════════════
if "Material Property" in PAGE:
    st.title("⚛️ Material Property Predictor")
    st.markdown("*Physics-constrained multi-task prediction using CGNN + XGBoost ensemble.*")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Input Material Parameters")
        n_elements   = st.slider("Number of Elements", 1, 6, 3)
        spacegroup   = st.slider("Spacegroup Number", 1, 230, 225)
        density      = st.number_input("Density (g/cm³)", 0.5, 25.0, 7.8, 0.1)
        melting_pt   = st.number_input("Melting Point (K)", 200, 5000, 1800, 50)
        nsites       = st.slider("Sites in Unit Cell", 1, 50, 4)
        volume       = st.number_input("Volume (Å³)", 10.0, 500.0, 65.0, 1.0)
        crystal_sys  = st.selectbox("Crystal System", ["cubic","hexagonal","tetragonal",
                                                         "orthorhombic","monoclinic","trigonal","triclinic"])
        category     = st.selectbox("Category", ["oxide","intermetallic","elemental","chalcogenide",
                                                   "nitride","carbide","halide","other"])
        is_stable    = st.checkbox("Predicted Stable?", value=True)

    with col2:
        st.subheader("Model Performance (Test Set)")
        if "ens_metrics" in D:
            em = D["ens_metrics"]
            benchmarks = {"formation_energy_per_atom_eV":0.040,"band_gap_eV":0.40,
                          "bulk_modulus_GPa":12.0,"shear_modulus_GPa":10.0}
            labels = {"formation_energy_per_atom_eV":"Formation Energy","band_gap_eV":"Band Gap",
                      "bulk_modulus_GPa":"Bulk Modulus","shear_modulus_GPa":"Shear Modulus"}
            units  = {"formation_energy_per_atom_eV":"eV/atom","band_gap_eV":"eV",
                      "bulk_modulus_GPa":"GPa","shear_modulus_GPa":"GPa"}
            for t, vals in em.items():
                mae = vals["xgb_mae"]; bench = benchmarks[t]; passed = mae <= bench
                badge = f'<span class="pass-badge">✓ PASS</span>' if passed else f'<span class="fail-badge">✗ FAIL</span>'
                st.markdown(f"""
                <div class="metric-card" style="margin-bottom:8px;">
                  <b>{labels[t]}</b> {badge}<br/>
                  MAE = <b>{mae:.4f} {units[t]}</b> &nbsp;|&nbsp; Benchmark ≤ {bench}
                </div>""", unsafe_allow_html=True)

        # Physics compliance
        try:
            with open(FEAT/"physics_report.json") as f: pr = json.load(f)
            st.markdown("**Physics Compliance (Test Set)**")
            fig_phy = go.Figure(go.Bar(
                x=["Elastic\nConsistency","Poisson\nBounds","Positivity","Stability","Overall"],
                y=[pr.get("elastic_consistency_pct",0), pr.get("poisson_bounds_pct",0),
                   pr.get("positivity_pct",0), pr.get("stability_pct",0), pr.get("overall_compliance_pct",0)],
                marker_color=["#4f8ef7","#4f8ef7","#4f8ef7","#4f8ef7","#2ecc71"],
                text=[f"{v:.1f}%" for v in [pr.get("elastic_consistency_pct",0), pr.get("poisson_bounds_pct",0),
                                              pr.get("positivity_pct",0), pr.get("stability_pct",0), pr.get("overall_compliance_pct",0)]],
                textposition="outside"
            ))
            fig_phy.update_layout(height=260, paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                                   font_color="white", yaxis=dict(range=[0,105]))
            st.plotly_chart(fig_phy, use_container_width=True)
        except: pass

    # Live prediction
    st.divider()
    if st.button("🔮 Predict Properties", type="primary"):
        try:
            meta = D.get("meta", {})
            feature_cols = meta.get("feature_cols", [])
            row = {}
            for c in feature_cols:
                if "density" in c: row[c] = density
                elif "melting" in c: row[c] = melting_pt
                elif "nsites" in c: row[c] = nsites
                elif "volume" in c: row[c] = volume
                elif "n_element" in c: row[c] = n_elements
                elif c.startswith("cs_"): row[c] = 1 if crystal_sys in c else 0
                elif c.startswith("cat_"): row[c] = 1 if category in c else 0
                else: row[c] = 0.0

            X_row = pd.DataFrame([row])[feature_cols].fillna(0).values
            if "scaler" in M: X_row = M["scaler"].transform(X_row)

            targets = {"formation_energy_per_atom_eV":"Formation Energy (eV/atom)",
                       "band_gap_eV":"Band Gap (eV)",
                       "bulk_modulus_GPa":"Bulk Modulus (GPa)",
                       "shear_modulus_GPa":"Shear Modulus (GPa)"}
            preds_out = {}
            for t, label in targets.items():
                key = f"xgb_{t}"
                if key in M:
                    val = M[key].predict(X_row)[0]
                    preds_out[label] = round(float(val), 4)

            # Physics checks
            K = preds_out.get("Bulk Modulus (GPa)", 0)
            G = preds_out.get("Shear Modulus (GPa)", 0)
            nu = (3*K - 2*G) / (6*K + 2*G + 1e-9)
            E  = 2*G*(1+nu)
            preds_out["Young's Modulus (GPa)"] = round(E, 2)
            preds_out["Poisson Ratio"] = round(nu, 4)
            preds_out["Pugh's Ratio (K/G)"] = round(K/(G+1e-9), 3)

            cols_pred = st.columns(3)
            for i, (label, val) in enumerate(preds_out.items()):
                cols_pred[i % 3].metric(label, val)

            # Ductility
            pugh = K / (G + 1e-9)
            if pugh > 1.75:
                st.success(f"✅ Pugh's ratio {pugh:.2f} > 1.75 → **Ductile** material")
            else:
                st.info(f"ℹ️ Pugh's ratio {pugh:.2f} < 1.75 → **Brittle** material")

        except Exception as e:
            st.error(f"Prediction error: {e}")

    # SHAP feature importance
    st.divider()
    st.subheader("SHAP Feature Importance")
    target_sel = st.selectbox("Select Target", list(D.get("shap",{}).keys()))
    if target_sel in D.get("shap", {}):
        shap_data = D["shap"][target_sel]
        top = sorted(shap_data.items(), key=lambda x: -x[1])[:15]
        fig_shap = px.bar(x=[v for _,v in top], y=[k for k,_ in top],
                          orientation="h", color=[v for _,v in top],
                          color_continuous_scale="Blues")
        fig_shap.update_layout(height=400, paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                                font_color="white", showlegend=False, yaxis_title="",
                                xaxis_title="Mean |SHAP value|", title=f"Top 15 features — {target_sel}")
        st.plotly_chart(fig_shap, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Commodity Risk Analyser
# ══════════════════════════════════════════════════════════════════════════════
elif "Commodity" in PAGE:
    st.title("📈 Commodity Risk Analyser")
    st.markdown("*Material-science-enhanced commodity trading signals with walk-forward ablation.*")

    comm_df = D.get("commodity", pd.DataFrame())
    if len(comm_df):
        commodities = sorted(comm_df["commodity"].unique())
        sel_comm = st.selectbox("Select Commodity", commodities)
        df_c = comm_df[comm_df["commodity"] == sel_comm].sort_values("date")

        col1, col2 = st.columns([2,1])
        with col1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df_c["date"], y=df_c["close"], name="Price",
                                      line=dict(color="#4f8ef7", width=2)))
            if "sma_21" in df_c.columns:
                fig.add_trace(go.Scatter(x=df_c["date"], y=df_c["sma_21"], name="SMA-21",
                                          line=dict(color="#e67e22", width=1, dash="dot")))
            if "bollinger_upper" in df_c.columns:
                fig.add_trace(go.Scatter(x=df_c["date"], y=df_c["bollinger_upper"], name="BB Upper",
                                          line=dict(color="#95a5a6", width=1, dash="dash")))
                fig.add_trace(go.Scatter(x=df_c["date"], y=df_c["bollinger_lower"], name="BB Lower",
                                          line=dict(color="#95a5a6", width=1, dash="dash"),
                                          fill="tonexty", fillcolor="rgba(149,165,166,0.08)"))
            fig.update_layout(height=350, paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                               font_color="white", title=f"{sel_comm} Price + Bollinger Bands",
                               legend=dict(bgcolor="#1a1d2e"))
            st.plotly_chart(fig, use_container_width=True)

            if "mqi" in df_c.columns:
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(x=df_c["date"], y=df_c["mqi"], name="MQI",
                                           line=dict(color="#2ecc71", width=2)))
                fig2.update_layout(height=200, paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                                    font_color="white", title="Material Quality Index (MQI)")
                st.plotly_chart(fig2, use_container_width=True)

        with col2:
            st.subheader("Backtest — Ablation Study")
            backtest = D.get("backtest", {})
            for variant, res in backtest.items():
                color = "#2ecc71" if res["sharpe"] > 0.5 else "#e67e22" if res["sharpe"] > 0 else "#e74c3c"
                st.markdown(f"""
                <div class="metric-card" style="margin-bottom:8px; border-left-color:{color};">
                  <b>{variant}</b><br/>
                  Sharpe: <b style='color:{color}'>{res['sharpe']}</b><br/>
                  Hit Rate: {res['hit_rate']:.1%}
                </div>""", unsafe_allow_html=True)

            st.subheader("Current Signals")
            latest = df_c.iloc[-1]
            for sig_col, label in [("rsi_14","RSI-14"),("momentum_composite","Momentum"),
                                    ("esg_financial_score","ESG Score")]:
                if sig_col in latest.index:
                    val = latest[sig_col]
                    st.metric(label, round(val,3))

        # Cross-commodity heatmap
        st.divider()
        st.subheader("Cross-Commodity Return Correlation")
        try:
            pivot = comm_df.pivot_table(index="date", columns="commodity", values="daily_return")
            corr = pivot.corr()
            fig_corr = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                  title="30-Day Rolling Return Correlation")
            fig_corr.update_layout(height=450, paper_bgcolor="#0f1117", font_color="white")
            st.plotly_chart(fig_corr, use_container_width=True)
        except Exception as e:
            st.info(f"Correlation chart: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Infrastructure Credit Risk
# ══════════════════════════════════════════════════════════════════════════════
elif "Credit Risk" in PAGE:
    st.title("🏗️ Infrastructure Credit Risk")
    st.markdown("*CoxPH survival analysis → PD/LGD/EL credit risk scoring for bridge portfolio.*")

    surv = D.get("surv", {})
    credit_df = D.get("credit", pd.DataFrame())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("C-index", f"{surv.get('best_c_index',0):.4f}", delta="Target: 0.70",
                delta_color="normal" if surv.get('best_c_index',0) > 0.70 else "inverse")
    col2.metric("Method", surv.get("method","CoxPH"))
    if len(credit_df):
        col3.metric("Total Portfolio EL", f"${credit_df['EL_M'].sum():,.1f}M")
        col4.metric("Avg PD (10yr)", f"{credit_df['PD'].mean():.1%}")

    if len(credit_df):
        col1, col2 = st.columns(2)
        with col1:
            fig_pd = px.histogram(credit_df, x="PD", nbins=40, color_discrete_sequence=["#4f8ef7"],
                                   title="PD Distribution (10yr Horizon)")
            fig_pd.update_layout(height=320, paper_bgcolor="#0f1117", plot_bgcolor="#0f1117", font_color="white")
            st.plotly_chart(fig_pd, use_container_width=True)

        with col2:
            risk_counts = credit_df["risk_category"].value_counts()
            colors = {"Green":"#2ecc71","Yellow":"#f1c40f","Orange":"#e67e22","Red":"#e74c3c"}
            fig_risk = go.Figure(go.Pie(
                labels=risk_counts.index, values=risk_counts.values,
                marker_colors=[colors.get(c,"#4f8ef7") for c in risk_counts.index],
                hole=0.4
            ))
            fig_risk.update_layout(height=320, paper_bgcolor="#0f1117", font_color="white",
                                    title="Portfolio Risk Segmentation")
            st.plotly_chart(fig_risk, use_container_width=True)

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            fig_el = px.scatter(credit_df.head(500), x="PD", y="EL_M",
                                color="LGD", size="EAD_M",
                                color_continuous_scale="Reds",
                                title="PD vs EL (bubble size = EAD, color = LGD)")
            fig_el.update_layout(height=380, paper_bgcolor="#0f1117", plot_bgcolor="#0f1117", font_color="white")
            st.plotly_chart(fig_el, use_container_width=True)

        with col2:
            top_risky = credit_df.nlargest(10, "EL_M")[["bridge_id","PD","LGD","EAD_M","EL_M","risk_category"]]
            st.subheader("Top 10 Riskiest Bridges by EL")
            st.dataframe(top_risky.style.format({"PD":"{:.1%}","LGD":"{:.1%}","EAD_M":"${:.1f}M","EL_M":"${:.2f}M"}),
                         use_container_width=True, height=320)

    # Live RUL scorer
    st.divider()
    st.subheader("Live Bridge Risk Scorer")
    c1, c2, c3 = st.columns(3)
    age_in = c1.number_input("Age (years)", 0, 150, 45)
    cond_in = c2.slider("Condition Rating (NBI)", 0, 9, 5)
    corr_in = c3.number_input("Corrosion Rate (mm/yr)", 0.0, 2.0, 0.15, 0.01)
    remaining_t = c1.number_input("Remaining Thickness (mm)", 0.0, 50.0, 18.0, 0.5)
    loan_in = c2.number_input("Loan Outstanding ($M)", 0.0, 500.0, 50.0)
    replace_in = c3.number_input("Replacement Cost ($M)", 0.0, 1000.0, 80.0)

    if st.button("Calculate Credit Risk Score", type="primary"):
        rul_frac = np.clip(remaining_t / (0.15 * 50 + 1e-9), 0, 1)
        pd_est = 1 - (cond_in / 9.0) ** 2
        lgd_est = 0.80 if cond_in <= 3 else 0.55 if cond_in <= 5 else 0.35
        ead_est = loan_in
        el_est  = pd_est * lgd_est * ead_est
        yrs_to_fail = remaining_t / (corr_in + 1e-9)
        risk_cat = "Red" if pd_est > 0.30 else "Orange" if pd_est > 0.15 else "Yellow" if pd_est > 0.05 else "Green"
        color = {"Red":"#e74c3c","Orange":"#e67e22","Yellow":"#f1c40f","Green":"#2ecc71"}[risk_cat]

        m1,m2,m3,m4 = st.columns(4)
        m1.metric("PD (10yr)", f"{pd_est:.1%}")
        m2.metric("LGD", f"{lgd_est:.0%}")
        m3.metric("Expected Loss", f"${el_est:.2f}M")
        m4.metric("Est. Yrs to Structural Failure", f"{yrs_to_fail:.1f}")
        st.markdown(f'<div style="background:{color}22; border:1px solid {color}; padding:10px; border-radius:8px; color:{color}; font-weight:700; font-size:18px; text-align:center;">Risk Category: {risk_cat}</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Insurance Cat Modeller
# ══════════════════════════════════════════════════════════════════════════════
elif "Cat" in PAGE:
    st.title("🌪️ Insurance Catastrophe Modeller")
    st.markdown("*Compound Poisson aggregate loss model. 10,000 Monte Carlo simulation paths.*")

    cat = D.get("cat", {})
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("E[Annual Loss]", f"${cat.get('expected_annual_loss_USD',0):,.0f}")
    c2.metric("VaR @ 99%",  f"${cat.get('VaR_99_USD',0):,.0f}")
    c3.metric("VaR @ 99.5%", f"${cat.get('VaR_99.5_USD',0):,.0f}")
    c4.metric("TVaR @ 99.5%",f"${cat.get('TVaR_99.5_USD',0):,.0f}")

    # Rebuild loss distribution from DS6 for visualization
    try:
        ds6 = pd.read_csv(RAW/"DS6_historical_failures_2000.csv")
        rng = np.random.default_rng(42)
        loss_ratios = ds6["loss_ratio"].fillna(0.3).values
        rep_vals = ds6["replacement_value_USD"].fillna(500000).values
        log_lr = np.log(loss_ratios[loss_ratios>0]+1e-9)
        n_events = rng.poisson(cat.get("lambda_annual", 50), size=10000)
        agg_losses = []
        for ne in n_events:
            if ne == 0: agg_losses.append(0)
            else:
                sev = rng.lognormal(log_lr.mean(), log_lr.std()+0.3, size=ne)
                assets = rng.choice(len(rep_vals), size=ne)
                agg_losses.append((sev * rep_vals[assets]).sum())
        agg_arr = np.array(agg_losses)

        col1, col2 = st.columns(2)
        with col1:
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Histogram(x=agg_arr/1e6, nbinsx=80, name="Loss Distribution",
                                             marker_color="#4f8ef7", opacity=0.8))
            for pct, label, color in [(99,"VaR 99%","#e67e22"),(99.5,"VaR 99.5%","#e74c3c")]:
                v = np.percentile(agg_arr, pct)/1e6
                fig_loss.add_vline(x=v, line_color=color, line_dash="dash",
                                    annotation_text=f"{label} ${v:.1f}M", annotation_font_color=color)
            fig_loss.update_layout(height=380, paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                                    font_color="white", title="Aggregate Annual Loss Distribution ($M)",
                                    xaxis_title="Loss ($M)", yaxis_title="Frequency")
            st.plotly_chart(fig_loss, use_container_width=True)

        with col2:
            pcts = [50,75,90,95,99,99.5]
            vals = [np.percentile(agg_arr, p)/1e6 for p in pcts]
            fig_ep = go.Figure(go.Scatter(x=[1-p/100 for p in pcts], y=vals, mode="lines+markers",
                                           line=dict(color="#e74c3c", width=2),
                                           marker=dict(color="#e74c3c", size=8)))
            fig_ep.update_layout(height=380, paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                                  font_color="white", title="Exceedance Probability Curve",
                                  xaxis_title="Exceedance Probability", yaxis_title="Loss ($M)",
                                  xaxis=dict(tickformat=".1%"))
            st.plotly_chart(fig_ep, use_container_width=True)

        # Historical failures
        st.divider()
        st.subheader("Historical Failure Analysis (DS6)")
        c1, c2 = st.columns(2)
        with c1:
            if "failure_cause" in ds6.columns:
                fc = ds6["failure_cause"].value_counts().head(10)
                fig_fc = px.bar(x=fc.values, y=fc.index, orientation="h", color=fc.values,
                                 color_continuous_scale="Reds", title="Failure Causes")
                fig_fc.update_layout(height=350, paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                                      font_color="white", showlegend=False)
                st.plotly_chart(fig_fc, use_container_width=True)
        with c2:
            fig_lr = px.histogram(ds6, x="loss_ratio", nbins=40, color_discrete_sequence=["#e67e22"],
                                   title="Loss Ratio Distribution")
            fig_lr.update_layout(height=350, paper_bgcolor="#0f1117", plot_bgcolor="#0f1117", font_color="white")
            st.plotly_chart(fig_lr, use_container_width=True)
    except Exception as e:
        st.error(f"Cat model visualisation error: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — ESG & Stress Testing
# ══════════════════════════════════════════════════════════════════════════════
elif "ESG" in PAGE:
    st.title("🌱 ESG & Scenario Stress Testing")
    st.markdown("*Material-aware ESG scoring + 5-scenario × 10,000-path Monte Carlo stress tests.*")

    tab1, tab2, tab3 = st.tabs(["ESG Scores", "Stress Test Results", "Generated Materials"])

    with tab1:
        esg_df = D.get("esg", pd.DataFrame())
        if len(esg_df) and "esg_composite_score" in esg_df.columns:
            esg_sorted = esg_df.sort_values("esg_composite_score", ascending=False)
            c1,c2,c3 = st.columns(3)
            c1.metric("Avg ESG Score", f"{esg_df['esg_composite_score'].mean():.1f}/100")
            c2.metric("Green Bond Eligible", f"{esg_df.get('green_bond_eligible',pd.Series([0])).sum()} commodities" if "green_bond_eligible" in esg_df.columns else "N/A")
            c3.metric("Best ESG Score", f"{esg_df['esg_composite_score'].max():.1f}/100")

            col1, col2 = st.columns(2)
            with col1:
                fig_esg = go.Figure(go.Bar(
                    x=esg_sorted.get("commodity", esg_sorted.index)[::-1] if "commodity" in esg_sorted.columns else esg_sorted.index[::-1],
                    y=esg_sorted["esg_composite_score"][::-1],
                    marker_color=esg_sorted["esg_composite_score"][::-1],
                    marker_colorscale="RdYlGn", orientation="v"
                ))
                fig_esg.update_layout(height=380, paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                                       font_color="white", title="ESG Composite Score by Commodity",
                                       xaxis_tickangle=-45)
                st.plotly_chart(fig_esg, use_container_width=True)
            with col2:
                radar_cols = [c for c in ["carbon_score","recyclability_score",
                               "supply_concentration_score","green_premium_score"] if c in esg_df.columns]
                if radar_cols:
                    avg_vals = esg_df[radar_cols].mean().values
                    labels = [c.replace("_score","").replace("_"," ").title() for c in radar_cols]
                    fig_radar = go.Figure(go.Scatterpolar(r=avg_vals, theta=labels, fill="toself",
                                                           line_color="#2ecc71"))
                    fig_radar.update_layout(height=380, paper_bgcolor="#0f1117", font_color="white",
                                             polar=dict(bgcolor="#0f1117"),
                                             title="Avg ESG Component Scores")
                    st.plotly_chart(fig_radar, use_container_width=True)

    with tab2:
        stress_df = D.get("stress", pd.DataFrame())
        if len(stress_df):
            st.subheader("5-Scenario Stress Test Summary")
            for _, row in stress_df.iterrows():
                pnl = row.get("Expected_PnL_USD", 0)
                color = "#2ecc71" if pnl > 0 else "#e74c3c"
                st.markdown(f"""
                <div class="metric-card" style="margin-bottom:8px; border-left-color:{color};">
                <b>🔴 {row['Scenario']}</b><br/>
                {row.get('Description','')}<br/>
                E[PnL]: <b style='color:{color}'>${pnl:,.0f}</b> &nbsp;|&nbsp;
                TVaR@99.5%: <b style='color:#e74c3c'>${row.get('TVaR_99.5_USD',0):,.0f}</b> &nbsp;|&nbsp;
                VaR@99%: ${row.get('VaR_99_USD',0):,.0f}
                </div>""", unsafe_allow_html=True)

            fig_stress = go.Figure()
            fig_stress.add_trace(go.Bar(name="E[PnL]", x=stress_df["Scenario"],
                                         y=stress_df["Expected_PnL_USD"]/1e6,
                                         marker_color=["#2ecc71" if v > 0 else "#e74c3c"
                                                        for v in stress_df["Expected_PnL_USD"]]))
            fig_stress.add_trace(go.Scatter(name="TVaR@99.5%", x=stress_df["Scenario"],
                                             y=-stress_df["TVaR_99.5_USD"]/1e6, mode="markers+lines",
                                             marker=dict(color="#e74c3c", size=10), line=dict(color="#e74c3c")))
            fig_stress.update_layout(height=380, paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                                      font_color="white", title="Stress Test: E[PnL] vs TVaR@99.5% ($M)",
                                      barmode="group", xaxis_tickangle=-30)
            st.plotly_chart(fig_stress, use_container_width=True)

    with tab3:
        gen_df = D.get("gen_mats", pd.DataFrame())
        if len(gen_df):
            st.subheader("WGAN-GP Generated Material Compositions")
            valid_pct = gen_df["physically_valid"].mean()*100
            budget_pct = gen_df["within_budget"].mean()*100
            c1,c2,c3 = st.columns(3)
            c1.metric("Physical Validity", f"{valid_pct:.1f}%", delta="Target: >99%")
            c2.metric("Budget Compliance", f"{budget_pct:.1f}%", delta="Target: >90%")
            c3.metric("Avg Composition Entropy", f"{gen_df['composition_entropy'].mean():.3f}")

            col1, col2 = st.columns(2)
            with col1:
                fig_gen = px.scatter(gen_df, x="est_strength_proxy", y="est_density_proxy",
                                      color="within_budget", size="composition_entropy",
                                      color_discrete_map={True:"#2ecc71", False:"#e74c3c"},
                                      title="Generated Materials: Strength vs Density")
                fig_gen.update_layout(height=360, paper_bgcolor="#0f1117", plot_bgcolor="#0f1117", font_color="white")
                st.plotly_chart(fig_gen, use_container_width=True)
            with col2:
                fig_cost = px.histogram(gen_df, x="total_cost_usd_per_kg", nbins=30,
                                         color="within_budget",
                                         color_discrete_map={True:"#2ecc71", False:"#e74c3c"},
                                         title="Cost Distribution vs $100/kg Budget")
                fig_cost.add_vline(x=100, line_color="#f1c40f", line_dash="dash",
                                    annotation_text="Budget limit $100/kg")
                fig_cost.update_layout(height=360, paper_bgcolor="#0f1117", plot_bgcolor="#0f1117", font_color="white")
                st.plotly_chart(fig_cost, use_container_width=True)
