import streamlit as st
from core_model import CustomerSegmentationModel

st.set_page_config(page_title="Business Insights", page_icon="💡", layout="wide")

st.title("💡 RFM Business Insights")
st.markdown("Actionable marketing strategies based on clear, understandable RFM segments.")

model = CustomerSegmentationModel()

@st.cache_data(show_spinner=False)
def get_cluster_profiles_v2(_model, df_raw_state=None):
    if df_raw_state is not None:
        raw = df_raw_state.copy()
    else:
        raw = _model.load_data()
    df_clean = _model.preprocess(raw)
    df_rfm = _model.run_rfm(df_clean)
    return _model.get_cluster_profiles(df_rfm)

df_raw_state = st.session_state.get('df_raw', None)

with st.spinner("Generating Insights..."):
    try:
        profile = get_cluster_profiles_v2(model, df_raw_state)
    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()

st.subheader("📊 Average RFM Segment Profiles")

profile_disp = profile.copy()
profile_disp = profile_disp.set_index('Segment')

try:
    profile_disp['Income'] = profile_disp['Income'].map('${:,.0f}'.format)
    profile_disp['Total_Spend'] = profile_disp['Total_Spend'].map('${:,.0f}'.format)
    profile_disp['Age'] = profile_disp['Age'].map('{:.0f}'.format)
    profile_disp['Children'] = profile_disp['Children'].map('{:.1f}'.format)
    profile_disp['Recency'] = profile_disp['Recency'].map('{:.0f} days'.format)
    profile_disp['Frequency'] = profile_disp['Frequency'].map('{:.1f} purchases'.format)
except Exception as e:
    st.error(f"Formatting error: {e}")

st.dataframe(profile_disp.T, use_container_width=True)

st.markdown("---")
st.subheader("🎯 Recommended Marketing Strategies")

st.success("**🏆 Champions:** Your best customers. Reward them. They bought recently, buy often, and spend the most. **Action:** Give them early access to new products, invite them to loyalty programs, and ask for reviews.")

st.info("**👋 Recent / Promising:** Customers who bought recently but haven't spent much or bought often yet. **Action:** Send them welcome emails, onboarding guides, and an immediate discount on their next purchase to turn them into frequent buyers.")

st.warning("**⚠️ At Risk (Loyal but inactive):** These people used to buy often and spend a lot, but haven't visited in a long time. **Action:** Send personalized 'We Miss You' campaigns, massive win-back discounts, or call them if they are high-ticket clients.")

st.error("**💤 Lost / Hibernating:** Customers who haven't bought in a long time, rarely bought before, and spent very little. **Action:** Don't waste expensive marketing budget on them. Put them on a standard, automated newsletter drop.")

st.markdown("**🤝 Average Customers:** The middle ground. **Action:** Standard promotional cadences and occasional cross-sell recommendations.")
