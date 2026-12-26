import os
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.env import DynamicPricingEnv
from src.agent import train_rl_agent
from src.baselines import run_head_to_head, run_monte_carlo_evaluation
from src.calibrator import calibrate_demand_from_csv

st.set_page_config(
    page_title="PricePulse RL - Dynamic Pricing Engine",
    page_icon="📈",
    layout="wide",
)

st.title("📈 PricePulse RL: Adaptive Dynamic Pricing Engine")
st.markdown(
    "Optimasi harga & inventaris berbasis **Reinforcement Learning (Q-Learning)** lengkap dengan "
    "**Kalibrasi Data Historis (CSV)**, **Biaya Simpan & Nilai Sisa**, **Monte Carlo Test**, "
    "**Rekomendasi Harga Hari Ini**, dan **Download Pricing Playbook**."
)

# --- Sidebar: Input Owner Bisnis ---
with st.sidebar:
    currency = st.radio("💱 Mata Uang / Currency", ["IDR (Rp)", "USD ($)"], horizontal=True)
    is_idr = currency == "IDR (Rp)"
    curr_code = "Rp" if is_idr else "$"

    def fmt_money(value: float) -> str:
        if is_idr:
            return f"Rp {value:,.0f}".replace(",", ".")
        return f"${value:,.2f}"

    st.divider()
    st.header("1️⃣ Parameter Produk & Stok")
    if is_idr:
        cogs = st.number_input("Modal / Harga Pokok (COGS) (Rp)", min_value=1000.0, value=50000.0, step=5000.0)
        base_price = st.number_input("Harga Jual Normal (Rp)", min_value=cogs + 5000.0, value=100000.0, step=5000.0)
        default_holding = 250.0
        step_holding = 50.0
        default_salvage = min(20000.0, float(cogs) * 0.4)
        step_salvage = 5000.0
    else:
        cogs = st.number_input("Modal / Harga Pokok (COGS) ($)", min_value=1.0, value=50.0, step=5.0)
        base_price = st.number_input("Harga Jual Normal ($)", min_value=cogs + 5.0, value=100.0, step=5.0)
        default_holding = 0.25
        step_holding = 0.05
        default_salvage = min(20.0, float(cogs) * 0.4)
        step_salvage = 5.0

    initial_stock = st.slider("Stok Awal (unit)", min_value=20, max_value=500, value=100, step=10)
    horizon_days = st.slider("Batas Waktu Penjualan (hari)", min_value=7, max_value=90, value=30, step=1)

    st.divider()
    st.header("2️⃣ Kalibrasi Data Historis (Opsional)")
    uploaded_csv = st.file_uploader("Upload riwayat penjualan (.csv)", type=["csv"])

    cal_base_demand = 4.0
    cal_elasticity = 2.0
    is_calibrated = False

    if uploaded_csv is not None:
        try:
            hist_df = pd.read_csv(uploaded_csv)
            num_cols = hist_df.select_dtypes(include=["number"]).columns.tolist()
            if len(num_cols) >= 2:
                price_col = st.selectbox("Kolom Harga Jual:", num_cols, index=0)
                qty_col = st.selectbox("Kolom Jumlah Terjual:", num_cols, index=1 if len(num_cols) > 1 else 0)
                cal_res = calibrate_demand_from_csv(hist_df, price_col, qty_col, base_price=float(base_price))
                cal_base_demand = cal_res["base_demand"]
                cal_elasticity = cal_res["elasticity"]
                is_calibrated = True
                st.success(
                    f"Terkalibrasi ({cal_res['rows_used']} baris)!\n\n"
                    f"• Base Demand: **{cal_base_demand}** unit/hari\n"
                    f"• Elasticity: **{cal_elasticity}**"
                )
            else:
                st.warning("CSV harus memiliki minimal 2 kolom angka (harga & jumlah terjual).")
        except Exception as e:
            st.error(f"Gagal membaca CSV: {e}")

    st.divider()
    st.header("3️⃣ Biaya Inventaris")
    holding_cost = st.number_input(
        f"Biaya Simpan / unit / hari ({curr_code})",
        min_value=0.0,
        value=default_holding,
        step=step_holding,
    )
    salvage_value = st.number_input(
        f"Nilai Sisa / Cuci Gudang ({curr_code})",
        min_value=0.0,
        max_value=float(cogs),
        value=default_salvage,
        step=step_salvage,
    )

    st.divider()
    st.header("4️⃣ Kondisi Pasar & Stress Test")
    base_demand = st.slider(
        "Rata-rata Permintaan Harian",
        min_value=0.5, max_value=20.0,
        value=float(np.clip(cal_base_demand, 0.5, 20.0)),
        step=0.25,
        help="Otomatis terisi jika Anda meng-upload CSV riwayat penjualan."
    )
    elasticity = st.slider(
        "Sensitivitas Harga (Elastisitas)",
        min_value=0.5, max_value=4.0,
        value=float(np.clip(cal_elasticity, 0.5, 4.0)),
        step=0.1,
        help="Otomatis terisi jika Anda meng-upload CSV riwayat penjualan."
    )

    scenario_map = {
        "Normal": "normal",
        "Lonjakan Permintaan (Peak Season)": "demand_spike",
        "Perang Harga Kompetitor (-20%)": "price_war",
        "Pasar Lesu / Krisis": "slump",
    }
    scenario_label = st.selectbox("Skenario Pasar:", list(scenario_map.keys()))
    scenario = scenario_map[scenario_label]

    episodes = st.slider("Episode Training RL", min_value=200, max_value=1500, value=800, step=100)
    mc_trials = st.slider("Jumlah Simulasi Monte Carlo", min_value=20, max_value=100, value=50, step=10)
    run_btn = st.button("🚀 Latih RL & Evaluasi Lengkap", type="primary", use_container_width=True)

env_params = dict(
    cogs=float(cogs),
    base_price=float(base_price),
    initial_stock=int(initial_stock),
    horizon_days=int(horizon_days),
    base_demand=float(base_demand),
    elasticity=float(elasticity),
    holding_cost=float(holding_cost),
    salvage_value=float(salvage_value),
    scenario=scenario,
)

# Otomatis latih ulang jika mata uang diganti agar skala angka tidak bercampur
currency_changed = st.session_state.get("last_currency") != currency

if run_btn or "rl_results" not in st.session_state or currency_changed:
    with st.spinner("Melatih agen RL & menjalankan Monte Carlo Evaluation..."):
        agent, rewards_history = train_rl_agent(env_params, episodes=episodes, seed=42)
        results, histories = run_head_to_head(env_params, agent, eval_seed=999)
        mc_df, mc_stats = run_monte_carlo_evaluation(env_params, agent, num_trials=mc_trials, base_seed=1000)

        mc_df = mc_df.rename(columns=lambda c: c.replace("($)", f"({curr_code})").replace("(Rp)", f"({curr_code})"))

        st.session_state["agent"] = agent
        st.session_state["rewards_history"] = rewards_history
        st.session_state["rl_results"] = results
        st.session_state["rl_histories"] = histories
        st.session_state["mc_df"] = mc_df
        st.session_state["mc_stats"] = mc_stats
        st.session_state["env_params"] = env_params
        st.session_state["last_currency"] = currency

agent = st.session_state["agent"]
rewards_history = st.session_state["rewards_history"]
results = st.session_state["rl_results"]
histories = st.session_state["rl_histories"]
mc_df = st.session_state["mc_df"]
mc_stats = st.session_state["mc_stats"]
active_env = DynamicPricingEnv(**st.session_state["env_params"])

# --- 1. ACTIONABLE DECISION CARD ---
st.subheader("🎯 Rekomendasi Harga Hari Ini (Decision Card)")
d_col1, d_col2, d_col3 = st.columns([1, 1, 2])
with d_col1:
    cur_stock = st.number_input("Sisa stok saat ini (unit)", min_value=1, max_value=active_env.initial_stock, value=max(1, active_env.initial_stock // 2))
with d_col2:
    cur_days = st.number_input("Sisa hari penjualan", min_value=1, max_value=active_env.horizon_days, value=max(1, active_env.horizon_days // 2))

cur_state = active_env.get_state_for(cur_days, cur_stock)
best_action = agent.select_action(cur_state, greedy=True)
best_mult = active_env.price_multipliers[best_action]
rec_price = active_env.base_price * best_mult
rec_label = active_env.action_labels[best_action]

with d_col3:
    src_badge = " (Terkalibrasi dari CSV)" if is_calibrated else " (Parameter Manual)"
    st.info(
        f"**Saran RL untuk ({cur_stock} unit tersisa, {cur_days} hari lagi){src_badge}:**\n\n"
        f"Pasang harga **{fmt_money(rec_price)}** ({rec_label} dari harga normal **{fmt_money(active_env.base_price)}**)."
    )

st.divider()

# --- 2. MONTE CARLO ROBUSTNESS TEST ---
st.subheader(f"🎲 Monte Carlo Robustness Test ({mc_stats['num_trials']} Simulasi Pasar)")
avg_col = f"Rata-rata Profit ({curr_code})"
worst_col = f"Worst-Case Profit ({curr_code})"
rl_avg = mc_df.loc[mc_df["Strategi"] == "RL Agent (Q-Learning)", avg_col].values[0]
fixed_avg = mc_df.loc[mc_df["Strategi"] == "Fixed Price (Normal)", avg_col].values[0]
rl_worst = mc_df.loc[mc_df["Strategi"] == "RL Agent (Q-Learning)", worst_col].values[0]
uplift_mc = ((rl_avg - fixed_avg) / max(1.0, abs(fixed_avg))) * 100

m1, m2, m3, m4 = st.columns(4)
m1.metric("Avg Profit (RL Agent)", fmt_money(rl_avg), f"{uplift_mc:+.1f}% vs Fixed Price")
m2.metric("Win Rate vs Fixed Price", f"{mc_stats['win_rate_vs_fixed']}%", f"dari {mc_stats['num_trials']} skenario")
m3.metric("Win Rate vs Rule-Based", f"{mc_stats['win_rate_vs_rule']}%", f"dari {mc_stats['num_trials']} skenario")
m4.metric("Worst-Case Profit (RL)", fmt_money(rl_worst), "Batas risiko terendah")

st.dataframe(mc_df, use_container_width=True, hide_index=True)

st.divider()

# --- 3. Head-to-Head Visuals ---
col_left, col_right = st.columns(2)
with col_left:
    st.subheader("💰 Rata-rata Profit (Monte Carlo)")
    fig_bar = px.bar(
        mc_df, x="Strategi", y=avg_col, color="Strategi",
        text_auto=",.0f", title=f"Rata-rata Profit Bersih Setelah Holding & Salvage Cost ({curr_code})"
    )
    fig_bar.update_layout(showlegend=False)
    st.plotly_chart(fig_bar, use_container_width=True)

with col_right:
    st.subheader("📦 Trajektori Sisa Stok (Sample Episode)")
    fig_stock = go.Figure()
    for name, df_hist in histories.items():
        fig_stock.add_trace(go.Scatter(x=df_hist["day"], y=df_hist["stock_left"], mode="lines+markers", name=name))
    fig_stock.update_layout(xaxis_title="Hari ke-", yaxis_title="Sisa Stok (unit)", title="Laju Habisnya Stok")
    st.plotly_chart(fig_stock, use_container_width=True)

st.divider()

# --- 4. Policy Heatmap + Download Playbook CSV ---
st.subheader("🧠 Policy Heatmap & Pricing Playbook")
policy_grid = np.argmax(agent.q_table, axis=2)
pct_grid = (active_env.price_multipliers[policy_grid] - 1.0) * 100

day_labels = [f"{int(i / (active_env.num_day_bins - 1) * 100)}% Hari" for i in range(active_env.num_day_bins)]
stock_labels = [f"{int(i / (active_env.num_stock_bins - 1) * 100)}% Stok" for i in range(active_env.num_stock_bins)]

fig_heat = px.imshow(
    pct_grid,
    labels=dict(x="Sisa Stok", y="Sisa Hari", color="Ubah Harga (%)"),
    x=stock_labels,
    y=day_labels,
    color_continuous_scale="RdYlGn",
    zmin=-20,
    zmax=20,
    text_auto=True,
    title="Peta Strategi Harga Optimal (% Perubahan dari Harga Normal)",
)
st.plotly_chart(fig_heat, use_container_width=True)

playbook_rows = []
for d_idx, d_label in enumerate(day_labels):
    for s_idx, s_label in enumerate(stock_labels):
        act = int(policy_grid[d_idx, s_idx])
        mult = float(active_env.price_multipliers[act])
        rec_val = int(round(active_env.base_price * mult, 0)) if is_idr else round(active_env.base_price * mult, 2)
        playbook_rows.append({
            "Sisa Hari": d_label,
            "Sisa Stok": s_label,
            "Aksi Rekomendasi": active_env.action_labels[act],
            f"Harga Rekomendasi ({curr_code})": rec_val,
        })
playbook_df = pd.DataFrame(playbook_rows)

st.download_button(
    label=f"⬇️ Download Pricing Playbook ({curr_code} - CSV)",
    data=playbook_df.to_csv(index=False).encode("utf-8"),
    file_name=f"pricepulse_rl_playbook_{'idr' if is_idr else 'usd'}.csv",
    mime="text/csv",
)

with st.expander("📉 Lihat Kurva Pembelajaran RL (Reward per Episode)"):
    smooth = pd.Series(rewards_history).rolling(window=25, min_periods=1).mean()
    fig_learn = px.line(y=smooth, labels={"x": "Episode", "y": f"Profit ({curr_code}) (Moving Avg 25)"}, title="Konvergensi Belajar Agen Q-Learning")
    st.plotly_chart(fig_learn, use_container_width=True)
