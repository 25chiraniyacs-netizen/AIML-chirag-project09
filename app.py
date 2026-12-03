import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from treasury_engine import (
    CURRENCIES,
    DATA_DIR,
    generate_treasury_datasets,
    run_unit1,
    run_unit2,
    run_unit3,
    run_unit4,
    run_unit5,
)

st.set_page_config(page_title="Corporate Treasury & FX Forecaster", page_icon="🏦", layout="wide")
st.title("🏦 Real-Time Corporate Treasury Cash-Flow & FX Liquidity Forecaster")
st.caption("Assignment 09 • End-to-End 5-Unit Analytics, Vectorized Simulation & Deep Learning UI")

with st.sidebar:
    st.header("⚙️ Parameters")
    n_days = st.slider("Historical Days", 365, 1095, 730, 30)
    inv_day = st.slider("Invoices / Day", 20, 80, 40, 5)
    target_ccy = st.selectbox("SARIMAX Currency", CURRENCIES, index=1)
    init_cash = st.number_input("Initial Cash (USD)", 250_000, 10_000_000, 1_250_000, 100_000)
    fx_vol = st.slider("FX Stress Volatility (%)", 0.2, 3.5, 0.85, 0.05)
    mc_paths = st.select_slider("Monte Carlo Paths", [2000, 5000, 10000, 20000], value=10000)

    if st.button("🔄 Regenerate ERP Extracts", use_container_width=True):
        generate_treasury_datasets(n_days=n_days, invoices_per_day=inv_day, seed=42, save=True)
        st.cache_data.clear()
        st.success("Generated fresh SAP, Oracle & NetSuite datasets!")

if not (DATA_DIR / "fx_rates_daily.csv").exists():
    generate_treasury_datasets(n_days=n_days, invoices_per_day=inv_day, seed=42, save=True)


@st.cache_data(show_spinner="Running Unit I ERP Aggregator...")
def load_u1():
    return run_unit1(strict_demo=True)


u1 = load_u1()
merged = u1["merged_invoices"]
ar_tot = merged.loc[merged["invoice_type"] == "AR", "amount_usd"].sum()
ap_tot = merged.loc[merged["invoice_type"] == "AP", "amount_usd"].sum()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Subsidiaries", f"{u1['subsidiaries_count']} Entities")
c2.metric("Total Invoices", f"{u1['invoices_count']:,}", f"{u1['mismatches']:,} Cross-CCY")
c3.metric("Total AR Inflows", f"${ar_tot / 1e6:,.2f}M")
c4.metric("Total AP Outflows", f"${ap_tot / 1e6:,.2f}M", f"Net: ${(ar_tot - ap_tot) / 1e6:,.2f}M")

t1, t2, t3, t4, t5 = st.tabs([
    "Unit I: OOP & Pandas",
    "Unit II: Patsy & SARIMAX",
    "Unit III: NumPy & Numba",
    "Unit IV: HDF5 & Fan-Chart",
    "Unit V: PySpark & Seq2Seq",
])

with t1:
    st.info(f"**Strict Mode Exception Caught:** `{u1['strict_exception_msg']}`")
    sub_id = st.selectbox("Subsidiary", sorted(u1["melted_expanding"]["subsidiary_id"].unique()))
    sub_df = u1["melted_expanding"].query("subsidiary_id == @sub_id")
    st.plotly_chart(
        px.line(sub_df, x="issue_date", y="expanding_cum_cash_usd", color="currency", title=f"{sub_id} Expanding Cash Flow (USD)"),
        use_container_width=True,
    )
    st.dataframe(u1["pivoted"].head(12), use_container_width=True)

with t2:
    u2 = run_unit2(merged, u1["fx_df"], target_ccy=target_ccy)
    m1, m2, m3 = st.columns(3)
    m1.metric("Patsy Matrix Shape", f"{u2['design_shape'][0]} × {u2['design_shape'][1]}")
    m2.metric(f"{target_ccy} SARIMAX RMSE", f"${u2['sarimax_rmse']:,.2f}")
    m3.metric("OLS R²", f"{u2['ols_r2']}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=u2["test_dates"], y=u2["y_test"], name="Actual Inflow"))
    fig.add_trace(go.Scatter(x=u2["test_dates"], y=u2["y_pred"], name="SARIMAX Forecast"))
    fig.add_trace(go.Scatter(
        x=u2["test_dates"] + u2["test_dates"][::-1],
        y=list(u2["ci_high"]) + list(u2["ci_low"][::-1]),
        fill="toself", fillcolor="rgba(31,78,120,0.15)", line=dict(color="rgba(0,0,0,0)"), name="95% CI",
    ))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(u2["benchmark_df"], use_container_width=True)

with t3:
    u3 = run_unit3(merged, u1["fx_df"])
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("MC P95 Liquidity Buffer", f"${u3['mc_buffer_p95_usd']:,.2f}")
    k2.metric("Rolling 95% VaR", f"${u3['latest_var95_usd']:,.2f}")
    k3.metric("C-Order Einsum", f"{u3['c_einsum_ms']} ms")
    k4.metric("F-Order Einsum", f"{u3['f_einsum_ms']} ms")
    bdf = pd.DataFrame({"Week": u3["bucket_dates"], "Cumulative_Liquidity_USD": u3["cumulative_liq_usd"]})
    st.plotly_chart(px.area(bdf, x="Week", y="Cumulative_Liquidity_USD", title="Settlement-Aligned Cumulative Liquidity"), use_container_width=True)

with t4:
    u4 = run_unit4(merged, init_cash_usd=float(init_cash), fx_vol_pct=float(fx_vol), n_paths=int(mc_paths))
    s1, s2, s3 = st.columns(3)
    s1.metric("30-Day Shortfall Probability", f"{u4['shortfall_probability']:.2%}")
    s2.metric("Median Ending Cash (P50)", f"${u4['ending_p50_usd']:,.0f}")
    s3.metric("Structured HDF5/Memmap Rows", f"{u4['structured_records']:,}")
    st.image(u4["plot_path"], use_container_width=True)

with t5:
    u5 = run_unit5(merged)
    p1, p2 = st.columns(2)
    p1.metric("Distributed Engine", u5["engine_used"])
    p2.metric("PyTorch Seq2Seq Val MAE", f"${u5['val_mae_usd']:,.2f}")
    c_l, c_r = st.columns(2)
    c_l.code(u5["naive_plan"], language="text")
    c_r.code(u5["optimized_plan"], language="text")
    fc_df = pd.DataFrame({
        "Horizon": [f"Day +{i}" for i in range(1, 8)],
        "Actual_USD": u5["actual_7d_usd"],
        "Predicted_USD": u5["forecast_7d_usd"],
    })
    st.plotly_chart(
        px.line(fc_df.melt(id_vars="Horizon", var_name="Series", value_name="USD"), x="Horizon", y="USD", color="Series", markers=True),
        use_container_width=True,
    )
