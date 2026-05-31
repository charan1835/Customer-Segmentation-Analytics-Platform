import streamlit as st
import plotly.express as px
from core_model import CustomerSegmentationModel

st.set_page_config(page_title="Data Overview", page_icon="📊", layout="wide")

st.title("📊 Data Overview & KPIs")

model = CustomerSegmentationModel()

@st.cache_data(show_spinner=False)
def load_and_prep_data_v2(_model, df_raw_state=None):
    if df_raw_state is not None:
        raw = df_raw_state.copy()
    else:
        raw = _model.load_data()
    clean = _model.preprocess(raw)
    return raw, clean

with st.spinner("Loading data..."):
    # Pass the session state raw dataframe if it exists
    df_raw_state = st.session_state.get('df_raw', None)
    try:
        df_raw, df_clean = load_and_prep_data_v2(model, df_raw_state)
    except Exception as e:
        st.error(f"Failed to process dataset. Ensure your custom file has the correct columns. Error: {e}")
        st.stop()

st.markdown("### Top Level Metrics")
col1, col2, col3, col4 = st.columns(4)
col1.metric(label="Total Customers", value=f"{df_clean.shape[0]:,}")
col2.metric(label="Average Income", value=f"${df_clean['Income'].mean():,.0f}")
col3.metric(label="Average Total Spend", value=f"${df_clean['Total_Spend'].mean():,.0f}")
col4.metric(label="Average Age", value=f"{df_clean['Age'].mean():.0f} yrs")

st.markdown("---")
st.subheader("Raw Dataset Preview")
st.dataframe(df_raw.head(100), use_container_width=True)

st.subheader("Engineered Features Preview")
st.dataframe(df_clean[model.features].head(100), use_container_width=True)

st.markdown("---")
st.subheader("📈 Feature Correlation Heatmap")
st.markdown("Understanding how different features correlate with each other. A value close to 1 means a strong positive correlation, while a value close to -1 means a strong negative correlation.")

# Calculate correlation matrix
corr_matrix = df_clean[model.features].corr()

# Create heatmap
fig = px.imshow(
    corr_matrix,
    text_auto=True,
    aspect="auto",
    color_continuous_scale='RdBu_r',
    zmin=-1, zmax=1
)
st.plotly_chart(fig, use_container_width=True)
