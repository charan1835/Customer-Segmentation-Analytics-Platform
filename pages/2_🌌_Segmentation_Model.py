import streamlit as st
import plotly.express as px
from core_model import CustomerSegmentationModel

st.set_page_config(page_title="RFM Segmentation Model", page_icon="🏆", layout="wide")

st.title("🏆 RFM Rules-Based Segmentation")
st.markdown("We have replaced the complex 3D Machine Learning model with an industry-standard **RFM (Recency, Frequency, Monetary)** model. This is much easier to explain to stakeholders!")

model = CustomerSegmentationModel()

@st.cache_data(show_spinner=False)
def get_rfm_data_v2(_model, df_raw_state=None):
    if df_raw_state is not None:
        raw = df_raw_state.copy()
    else:
        raw = _model.load_data()
    clean = _model.preprocess(raw)
    return _model.run_rfm(clean)

df_raw_state = st.session_state.get('df_raw', None)

try:
    df_rfm = get_rfm_data_v2(model, df_raw_state)
except Exception as e:
    st.error(f"Failed to process dataset. Error: {e}")
    st.stop()

st.markdown("### 🎯 Segment Distribution")
st.markdown("Instead of arbitrary math clusters, every customer is placed into a clear business bucket based on when they last bought (Recency), how often they buy (Frequency), and how much they spend (Monetary).")

# Count distribution
dist = df_rfm['Segment'].value_counts().reset_index()
dist.columns = ['Segment', 'Count']

fig = px.pie(
    dist, values='Count', names='Segment', 
    hole=0.4, 
    color='Segment',
    color_discrete_sequence=px.colors.qualitative.Pastel
)
fig.update_traces(textposition='inside', textinfo='percent+label')
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.markdown("### 📊 Interactive RFM Scatter Map")
st.markdown("Visualize the relationship between **Total Spend** (Monetary) and **Number of Purchases** (Frequency).")

fig2 = px.scatter(
    df_rfm, 
    x='Frequency', 
    y='Total_Spend', 
    color='Segment',
    hover_data=['Recency', 'Income', 'Age'],
    color_discrete_sequence=px.colors.qualitative.Pastel,
    opacity=0.7
)
fig2.update_layout(
    xaxis_title="Frequency (Total Number of Purchases)",
    yaxis_title="Monetary (Total Spend in $)",
    plot_bgcolor="white"
)
st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")
st.markdown("### 📥 The Core Output: Export Labeled Data")
st.markdown("The final deliverable of this pipeline is a fully labeled dataset. Every customer is now tagged with their respective RFM bucket. You can download this CSV and upload it directly into your email marketing platform (e.g., Mailchimp, Klaviyo) or Facebook Ads Manager to start running highly targeted campaigns!")

csv = df_rfm.to_csv(index=False).encode('utf-8')
st.download_button(
    label="Download Fully Segmented Customer Data (.csv)",
    data=csv,
    file_name='segmented_customers.csv',
    mime='text/csv',
)

