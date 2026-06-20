"""
MatRisk Lab — Gamified Infrastructure & Commodity Portfolio Simulator
Campaign Mode: Level 1 (Tutorial) + Level 2 (Material Crisis)
"""
import sys, json, random
import numpy as np, pandas as pd
import streamlit as st
from pathlib import Path

BASE = Path(__file__).parent.parent.parent
PROC = BASE / "data/processed"

st.set_page_config(page_title="MatRisk Lab", page_icon="🎮", layout="wide")

st.markdown("""
<style>
body, [data-testid="stAppViewContainer"] { background:#0a0e1a; }
[data-testid="stSidebar"] { background:#0f1420; }
.game-card { background:#12192b; border:1px solid #2a3550; border-radius:12px; padding:16px; margin:8px 0; }
.event-card { background:#1a0a0a; border:1px solid #7f0000; border-radius:10px; padding:14px; }
.good-event  { background:#0a1a0a; border:1px solid #00640a; border-radius:10px; padding:14px; }
.score-bar { background:#4f8ef7; height:14px; border-radius:7px; }
h1,h2,h3 { color:#4f8ef7 !important; }
.stButton>button { background:#4f8ef7 !important; color:white !important; border:none !important; border-radius:8px !important; font-weight:700 !important; }
.stButton>button:hover { background:#3a6fd8 !important; }
</style>
""", unsafe_allow_html=True)

# ── Initialise session state ──────────────────────────────────────────────────
def init_state():
    if "game_init" not in st.session_state:
        st.session_state.game_init = True
        st.session_state.level = 1
        st.session_state.cash = 100_000_000       # $100M starting capital
        st.session_state.portfolio_value = 100_000_000
        st.session_state.turn = 1
        st.session_state.max_turns = {1: 6, 2: 10}
        st.session_state.score = 0
        st.session_state.log = []
        st.session_state.active_events = []
        st.session_state.game_over = False
        st.session_state.won = False
        st.session_state.assets = {
            "Steel Bridge A": {"value": 20e6, "condition": 7, "loan": 12e6, "material": "Steel", "rul_years": 25},
            "Aluminium Bridge B": {"value": 15e6, "condition": 6, "loan": 8e6, "material": "Aluminium", "rul_years": 18},
            "Copper Pipeline": {"value": 10e6, "condition": 8, "loan": 5e6, "material": "Copper", "rul_years": 30},
        }
        st.session_state.positions = {
            "Steel_HRC": 0.20,
            "Copper": 0.15,
            "Aluminium": 0.10,
            "Lithium_ETF": 0.05,
        }
        st.session_state.commodity_prices = {
            "Steel_HRC": 650.0, "Copper": 8500.0, "Aluminium": 2200.0, "Lithium_ETF": 28.0
        }
        st.session_state.pending_action = None

init_state()

# ── Event library ─────────────────────────────────────────────────────────────
EVENTS_L1 = [
    {"name": "Mild Corrosion Alert",
     "desc": "Accelerated corrosion detected on Steel Bridge A due to coastal salt exposure. Remaining useful life reduced.",
     "type": "bad",
     "effect": {"asset": "Steel Bridge A", "condition_delta": -1, "rul_delta": -3, "price_shock": {"Steel_HRC": -0.05}}},
    {"name": "Green Infrastructure Grant",
     "desc": "Government announces $5M grant for low-carbon bridge rehabilitation.",
     "type": "good",
     "effect": {"cash_delta": 5_000_000, "score_delta": 200}},
    {"name": "Steel Demand Surge",
     "desc": "Construction boom drives Steel HRC prices up 12%.",
     "type": "good",
     "effect": {"price_shock": {"Steel_HRC": 0.12}, "score_delta": 100}},
    {"name": "NBI Inspection Due",
     "desc": "Federal inspection required for all bridges. Maintenance cost: $500K per asset.",
     "type": "neutral",
     "effect": {"cash_delta": -1_500_000, "score_delta": 50}},
    {"name": "Aluminium Recycling Mandate",
     "desc": "New regulation requires 40% recycled content. Aluminium Bridge B maintenance cost rises.",
     "type": "neutral",
     "effect": {"asset": "Aluminium Bridge B", "condition_delta": 0, "cash_delta": -800_000, "price_shock": {"Aluminium": 0.08}}},
    {"name": "Copper Substitution Risk",
     "desc": "Novel aluminium alloy threatens copper in electrical applications. Copper prices slip 8%.",
     "type": "bad",
     "effect": {"price_shock": {"Copper": -0.08}, "score_delta": -50}},
]

EVENTS_L2 = [
    {"name": "🚨 RARE EARTH SUPPLY CRISIS",
     "desc": "China restricts rare earth exports by 45%. Critical coatings on all assets degrade. Material quality index plummets.",
     "type": "bad",
     "effect": {"all_assets_condition": -2, "all_assets_rul": -5,
                "price_shock": {"Steel_HRC": -0.15, "Lithium_ETF": -0.25}, "cash_delta": -3_000_000}},
    {"name": "🏗️ Structural Deficiency Finding",
     "desc": "Emergency inspection reveals Steel Bridge A has fatigue cracks. Immediate remediation required: $8M.",
     "type": "bad",
     "effect": {"asset": "Steel Bridge A", "condition_delta": -2, "rul_delta": -8, "cash_delta": -8_000_000}},
    {"name": "☁️ Climate Corrosion Acceleration",
     "desc": "Rising sea levels increase salinity. All coastal assets corrode 2× faster. Insurance premiums up 30%.",
     "type": "bad",
     "effect": {"all_assets_condition": -1, "all_assets_rul": -4, "cash_delta": -2_000_000}},
    {"name": "⚡ Novel High-Entropy Alloy Discovered",
     "desc": "Breakthrough material 3× stronger than steel at same weight. Retrofit Copper Pipeline to capture alpha?",
     "type": "opportunity",
     "effect": {"score_delta": 500, "cash_delta": -5_000_000, "asset_upgrade": "Copper Pipeline"}},
    {"name": "📈 ESG Premium Surge",
     "desc": "Green bond market expands. Portfolio's low-carbon copper assets attract ESG premium investors.",
     "type": "good",
     "effect": {"cash_delta": 7_000_000, "score_delta": 400, "price_shock": {"Copper": 0.10}}},
    {"name": "🔬 Material Failure Prediction",
     "desc": "MatRisk AI correctly predicts Aluminium Bridge B degradation 6 months in advance. Avoided loss: $12M.",
     "type": "good",
     "effect": {"cash_delta": 12_000_000, "score_delta": 800, "asset": "Aluminium Bridge B", "condition_delta": 0}},
    {"name": "📉 Commodity Market Crash",
     "desc": "Global recession fears trigger sell-off. All commodity positions down 15–25%.",
     "type": "bad",
     "effect": {"price_shock": {"Steel_HRC":-0.20,"Copper":-0.18,"Aluminium":-0.15,"Lithium_ETF":-0.25},
                "cash_delta": -1_500_000}},
    {"name": "🌱 Recycled Steel Mandate — LEVEL 2",
     "desc": "EU mandates 50% recycled steel in infrastructure. Steel Bridge A retrofit premium.",
     "type": "neutral",
     "effect": {"asset":"Steel Bridge A","condition_delta":1,"cash_delta":-4_000_000,"price_shock":{"Steel_HRC":0.12}}},
]

ACTIONS = {
    "Hold & Monitor": {"cost": 0, "desc": "No changes. Collect market returns. Score +50."},
    "Repair Steel Bridge A": {"cost": 3_000_000, "desc": "Repair steel asset. Condition +2, RUL +5yr."},
    "Repair Aluminium Bridge B": {"cost": 2_500_000, "desc": "Repair Al asset. Condition +2, RUL +4yr."},
    "Increase Steel Position": {"cost": 5_000_000, "desc": "Buy more Steel_HRC exposure. +5% allocation."},
    "Increase Copper Position": {"cost": 5_000_000, "desc": "Buy more Copper exposure. +5% allocation."},
    "Reduce Steel Position": {"cost": 500_000, "desc": "Cut Steel_HRC by 5%. Reduce commodity risk."},
    "Hedge with ESG Bonds": {"cost": 2_000_000, "desc": "Buy green bonds. Score +300. Reduces scenario risk."},
    "Full Portfolio Stress Test": {"cost": 1_000_000, "desc": "Run MatRisk AI stress test. Score +250. Unlocks event preview."},
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def apply_event(event):
    e = event["effect"]
    msg = []

    # Price shocks
    for comm, pct in e.get("price_shock", {}).items():
        if comm in st.session_state.commodity_prices:
            old = st.session_state.commodity_prices[comm]
            st.session_state.commodity_prices[comm] *= (1 + pct)
            pos = st.session_state.positions.get(comm, 0)
            pnl = st.session_state.portfolio_value * pos * pct
            st.session_state.portfolio_value += pnl
            st.session_state.cash += pnl * 0.3  # partial cash realisation
            msg.append(f"{comm}: {'+' if pct>0 else ''}{pct:.0%} (PnL: ${pnl:+,.0f})")

    # Cash delta
    cd = e.get("cash_delta", 0)
    st.session_state.cash += cd
    if cd: msg.append(f"Cash: ${cd:+,.0f}")

    # Score delta
    sd = e.get("score_delta", 0)
    st.session_state.score += sd

    # Single asset effect
    asset = e.get("asset")
    if asset and asset in st.session_state.assets:
        a = st.session_state.assets[asset]
        a["condition"] = max(0, a["condition"] + e.get("condition_delta", 0))
        a["rul_years"] = max(0, a["rul_years"] + e.get("rul_delta", 0))
        a["value"] *= (1 + 0.05 * e.get("condition_delta", 0))
        msg.append(f"{asset}: condition→{a['condition']}")

    # All assets
    if "all_assets_condition" in e:
        for name, a in st.session_state.assets.items():
            a["condition"] = max(0, a["condition"] + e["all_assets_condition"])
            a["rul_years"] = max(0, a["rul_years"] + e.get("all_assets_rul", 0))
            a["value"] *= (1 + 0.02 * e["all_assets_condition"])

    # Asset upgrade
    if "asset_upgrade" in e:
        asset = e["asset_upgrade"]
        if asset in st.session_state.assets:
            st.session_state.assets[asset]["condition"] = min(9, st.session_state.assets[asset]["condition"] + 3)
            st.session_state.assets[asset]["rul_years"] += 15
            msg.append(f"✨ {asset} upgraded with novel alloy!")

    return msg


def apply_action(action_name):
    if action_name not in ACTIONS: return
    a = ACTIONS[action_name]
    cost = a["cost"]
    if st.session_state.cash < cost:
        st.session_state.log.append(f"⚠️ Turn {st.session_state.turn}: Cannot afford {action_name}")
        return

    st.session_state.cash -= cost
    st.session_state.score += 50

    if action_name == "Repair Steel Bridge A":
        b = st.session_state.assets.get("Steel Bridge A")
        if b:
            b["condition"] = min(9, b["condition"] + 2)
            b["rul_years"] += 5
            b["value"] *= 1.08

    elif action_name == "Repair Aluminium Bridge B":
        b = st.session_state.assets.get("Aluminium Bridge B")
        if b:
            b["condition"] = min(9, b["condition"] + 2)
            b["rul_years"] += 4
            b["value"] *= 1.06

    elif action_name == "Increase Steel Position":
        st.session_state.positions["Steel_HRC"] = min(0.5, st.session_state.positions.get("Steel_HRC",0.20) + 0.05)

    elif action_name == "Increase Copper Position":
        st.session_state.positions["Copper"] = min(0.5, st.session_state.positions.get("Copper",0.15) + 0.05)

    elif action_name == "Reduce Steel Position":
        st.session_state.positions["Steel_HRC"] = max(0, st.session_state.positions.get("Steel_HRC",0.20) - 0.05)

    elif action_name == "Hedge with ESG Bonds":
        st.session_state.score += 300

    elif action_name == "Full Portfolio Stress Test":
        st.session_state.score += 250

    st.session_state.log.append(f"✅ Turn {st.session_state.turn}: {action_name}")


def compute_portfolio():
    asset_val = sum(a["value"] for a in st.session_state.assets.values())
    comm_val = sum(st.session_state.portfolio_value * p for p in st.session_state.positions.values())
    return st.session_state.cash + asset_val


def advance_turn():
    events = EVENTS_L1 if st.session_state.level == 1 else EVENTS_L2
    event = random.choice(events)
    msgs = apply_event(event)

    # Base return on portfolio each turn
    base_ret = random.gauss(0.005, 0.015)
    ret_pnl = st.session_state.portfolio_value * base_ret
    st.session_state.portfolio_value += ret_pnl
    st.session_state.score += max(0, int(ret_pnl / 10000))

    st.session_state.active_events = [event]
    st.session_state.turn += 1
    st.session_state.log.append(f"🎲 Turn {st.session_state.turn-1}: Event — {event['name']}")

    max_t = st.session_state.max_turns[st.session_state.level]
    if st.session_state.turn > max_t:
        final_val = compute_portfolio()
        if final_val > 100_000_000 * 1.15 and st.session_state.score > 500:
            st.session_state.won = True
        st.session_state.game_over = True


def check_level_up():
    if st.session_state.level == 1 and st.session_state.score >= 600 and st.session_state.cash > 50e6:
        return True
    return False


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🎮 MatRisk Lab — Infrastructure Portfolio Simulator")

# Level badge
level_col, turn_col, score_col, cash_col, pv_col = st.columns(5)
level_col.metric("Level", f"{'Tutorial' if st.session_state.level == 1 else '⚡ Crisis Mode'}")
turn_col.metric("Turn", f"{st.session_state.turn}/{st.session_state.max_turns[st.session_state.level]}")
score_col.metric("Score", f"{st.session_state.score:,}")
cash_col.metric("Cash", f"${st.session_state.cash/1e6:.1f}M")
pv_col.metric("Portfolio Value", f"${compute_portfolio()/1e6:.1f}M")

# Progress bar
progress = (st.session_state.turn - 1) / st.session_state.max_turns[st.session_state.level]
st.progress(min(progress, 1.0), text=f"Level {st.session_state.level} Progress")

# ── Game over screen ──
if st.session_state.game_over:
    if st.session_state.won:
        st.balloons()
        st.success(f"🏆 LEVEL {st.session_state.level} COMPLETE! Score: {st.session_state.score:,} | Portfolio: ${compute_portfolio()/1e6:.1f}M")
        if st.session_state.level == 1:
            if st.button("▶️ Advance to Level 2: Material Crisis Mode"):
                st.session_state.level = 2
                st.session_state.turn = 1
                st.session_state.game_over = False
                st.session_state.won = False
                st.session_state.active_events = []
                st.session_state.log.append("=== LEVEL 2 STARTED ===")
                st.rerun()
        else:
            st.markdown("### 🎓 MatRisk Lab Certification Earned! You managed a dual-domain material-finance portfolio through a full material crisis cycle.")
    else:
        st.error(f"❌ Game Over. Final Score: {st.session_state.score:,} | Portfolio: ${compute_portfolio()/1e6:.1f}M")
        st.info("Objective failed: Need portfolio growth >15% AND score >500 to pass.")

    if st.button("🔄 Restart Game"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

else:
    # ── Active events ──
    if st.session_state.active_events:
        st.subheader("📋 Current Event")
        for ev in st.session_state.active_events:
            css = "event-card" if ev["type"] in ("bad","neutral") else "good-event"
            icon = "🔴" if ev["type"]=="bad" else "🟡" if ev["type"]=="neutral" else "🟢" if ev["type"]=="good" else "🔵"
            st.markdown(f'<div class="{css}"><b>{icon} {ev["name"]}</b><br/>{ev["desc"]}</div>',
                        unsafe_allow_html=True)

    col_left, col_right = st.columns([1,1])

    with col_left:
        # Asset status
        st.subheader("🏗️ Infrastructure Assets")
        for name, a in st.session_state.assets.items():
            cond = a["condition"]
            cond_color = "#2ecc71" if cond>=7 else "#e67e22" if cond>=4 else "#e74c3c"
            pd_est = 1 - (cond/9.0)**2
            el_est = pd_est * 0.55 * a["loan"] / 1e6
            st.markdown(f"""
            <div class="game-card">
            <b>{name}</b> &nbsp; [{a['material']}]<br/>
            Condition: <b style='color:{cond_color}'>{cond}/9</b> &nbsp;|&nbsp;
            RUL: <b>{a['rul_years']}yr</b> &nbsp;|&nbsp;
            Value: <b>${a['value']/1e6:.1f}M</b><br/>
            Loan: ${a['loan']/1e6:.1f}M &nbsp;|&nbsp;
            PD(10yr): <b style='color:{cond_color}'>{pd_est:.1%}</b> &nbsp;|&nbsp;
            EL: ${el_est:.2f}M
            </div>""", unsafe_allow_html=True)

        # Commodity positions
        st.subheader("📈 Commodity Positions")
        for comm, pos in st.session_state.positions.items():
            price = st.session_state.commodity_prices.get(comm, 0)
            st.markdown(f"""
            <div class="game-card" style="padding:10px;">
            <b>{comm}</b>: {pos:.0%} allocation &nbsp;|&nbsp; Price: ${price:,.1f}
            </div>""", unsafe_allow_html=True)

    with col_right:
        st.subheader("🎯 Choose Your Action")
        action = st.radio("Select action for this turn:",
                          list(ACTIONS.keys()), label_visibility="collapsed")
        if action:
            a = ACTIONS[action]
            cost_str = f"${a['cost']:,}" if a['cost'] > 0 else "Free"
            st.info(f"💡 {a['desc']} | Cost: **{cost_str}**")

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("✅ Confirm Action & Advance Turn", type="primary"):
                apply_action(action)
                advance_turn()
                if check_level_up() and not st.session_state.game_over:
                    st.session_state.won = True
                    st.session_state.game_over = True
                st.rerun()

        with col_b:
            if st.button("📊 Skip to Next Turn (no action)"):
                advance_turn()
                st.rerun()

        # MatRisk AI hint
        st.subheader("🤖 MatRisk AI Advisory")
        worst_asset = min(st.session_state.assets.items(), key=lambda x: x[1]["condition"])
        hint_comm = max(st.session_state.commodity_prices.items(), key=lambda x: x[1])
        st.markdown(f"""
        <div class="game-card" style="border-left-color:#f39c12;">
        ⚠️ <b>Critical Alert:</b> {worst_asset[0]} at condition {worst_asset[1]['condition']}/9 — consider repair.<br/>
        📈 <b>Signal:</b> {hint_comm[0]} at highest price (${hint_comm[1]:,.0f}).<br/>
        🔬 <b>Material Science:</b> {'Corrosion risk elevated — RUL under 10yr for some assets.' if any(a['rul_years']<10 for a in st.session_state.assets.values()) else 'All assets within acceptable RUL range.'}
        </div>""", unsafe_allow_html=True)

    # Game log
    st.divider()
    st.subheader("📜 Game Log")
    for entry in reversed(st.session_state.log[-8:]):
        st.text(entry)

    if st.button("🔄 Reset Game"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()
