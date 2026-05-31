import streamlit as st
import pandas as pd
import numpy as np
from core_model import CustomerSegmentationModel
import plotly.express as px

st.set_page_config(page_title="Campaign Simulator", page_icon="🚀", layout="wide")

st.title("🚀 Marketing Campaign Simulator")
st.markdown("Estimate your Return on Investment (ROI) by targeting specific customer segments. Adjust your budget and see how different segments respond!")

model = CustomerSegmentationModel()

@st.cache_data(show_spinner=False)
def get_segment_data(_model, df_raw_state=None):
    if df_raw_state is not None:
        raw = df_raw_state.copy()
    else:
        raw = _model.load_data()
    clean = _model.preprocess(raw)
    df_rfm = _model.run_rfm(clean)
    return df_rfm

df_raw_state = st.session_state.get('df_raw', None)

try:
    df = get_segment_data(model, df_raw_state)
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# Define expected conversion rates and Average Order Value (AOV) multipliers based on segments
# These are mock business rules for the simulation
segment_rules = {
    "🏆 Champions": {"conversion_rate": 0.15, "aov_multiplier": 1.5, "cost_per_contact": 0.50},
    "👋 Recent / Promising": {"conversion_rate": 0.08, "aov_multiplier": 1.0, "cost_per_contact": 0.30},
    "🤝 Average Customers": {"conversion_rate": 0.05, "aov_multiplier": 0.8, "cost_per_contact": 0.20},
    "⚠️ At Risk (Loyal but inactive)": {"conversion_rate": 0.03, "aov_multiplier": 1.2, "cost_per_contact": 0.80},
    "💤 Lost / Hibernating": {"conversion_rate": 0.01, "aov_multiplier": 0.5, "cost_per_contact": 0.10},
}

st.markdown("---")

# --- Sample Scenarios Logic ---
if 'sim_segment' not in st.session_state: st.session_state.sim_segment = "🏆 Champions"
if 'sim_budget' not in st.session_state: st.session_state.sim_budget = 1000
if 'sim_aov' not in st.session_state: st.session_state.sim_aov = 50

def load_sim_scenario(scenario):
    if scenario == "vip":
        st.session_state.sim_segment = "🏆 Champions"
        st.session_state.sim_budget = 5000
        st.session_state.sim_aov = 150
    elif scenario == "winback":
        st.session_state.sim_segment = "⚠️ At Risk (Loyal but inactive)"
        st.session_state.sim_budget = 2000
        st.session_state.sim_aov = 80
    elif scenario == "spray":
        st.session_state.sim_segment = "💤 Lost / Hibernating"
        st.session_state.sim_budget = 300
        st.session_state.sim_aov = 20

st.sidebar.markdown("### 🎲 Quick Scenarios")
st.sidebar.button("💎 VIP Exclusive Launch", on_click=load_sim_scenario, args=("vip",), use_container_width=True)
st.sidebar.button("🔥 High-Value Winback", on_click=load_sim_scenario, args=("winback",), use_container_width=True)
st.sidebar.button("🗑️ Cheap Reactivation", on_click=load_sim_scenario, args=("spray",), use_container_width=True)
st.sidebar.markdown("---")

st.sidebar.header("⚙️ Campaign Parameters")

target_segment = st.sidebar.selectbox("Select Target Segment", options=list(segment_rules.keys()), key="sim_segment")
campaign_budget = st.sidebar.slider("Campaign Budget ($)", min_value=100, max_value=10000, step=100, key="sim_budget")
base_aov = st.sidebar.number_input("Base Average Order Value ($)", min_value=10, key="sim_aov")

# Calculate metrics
segment_size = len(df[df['Segment'] == target_segment])
rules = segment_rules[target_segment]

# Simulation Logic
max_contacts = int(campaign_budget / rules['cost_per_contact'])
actual_contacts = min(max_contacts, segment_size)
actual_spend = actual_contacts * rules['cost_per_contact']

expected_conversions = int(actual_contacts * rules['conversion_rate'])
expected_revenue = expected_conversions * (base_aov * rules['aov_multiplier'])
expected_profit = expected_revenue - actual_spend
roi = ((expected_revenue - actual_spend) / actual_spend * 100) if actual_spend > 0 else 0

st.subheader(f"Simulation Results for: {target_segment}")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Customers Reached", f"{actual_contacts:,} / {segment_size:,}")
col2.metric("Total Spend", f"${actual_spend:,.2f}")
col3.metric("Expected Revenue", f"${expected_revenue:,.2f}")
col4.metric("Estimated ROI", f"{roi:.1f}%", delta=f"{roi:.1f}%", delta_color="normal" if roi > 0 else "inverse")

st.markdown("---")
st.markdown("### 📊 Profitability Breakdown")

# Create a simple waterfall or bar chart for costs vs revenue
breakdown_data = pd.DataFrame({
    "Category": ["Campaign Cost", "Expected Profit"],
    "Amount ($)": [actual_spend, expected_profit]
})

fig = px.bar(
    breakdown_data, 
    x="Category", 
    y="Amount ($)", 
    color="Category",
    color_discrete_sequence=["#ef476f", "#06d6a0"] if expected_profit > 0 else ["#ef476f", "#ffd166"],
    title="Cost vs Expected Profit"
)
st.plotly_chart(fig, use_container_width=True)

if roi > 200:
    st.success("🌟 This looks like a highly profitable campaign! The chosen segment has a strong conversion probability.")
elif roi > 0:
    st.info("👍 This campaign is expected to be profitable, but monitor your Customer Acquisition Costs.")
else:
    st.error("⚠️ Warning: This campaign is projected to lose money. Consider lowering your budget, changing the target segment, or improving the offer.")
