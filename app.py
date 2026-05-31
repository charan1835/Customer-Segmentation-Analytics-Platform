import streamlit as st
from core_model import CustomerSegmentationModel

st.set_page_config(
    page_title="Customer Segmentation Home",
    page_icon="🏠",
    layout="wide"
)

st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    h1 {
        color: #1e3d59;
        font-family: 'Inter', sans-serif;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🏠 Customer Personality & Segmentation App")
st.markdown("### Welcome to the Multipage Segmentation Dashboard")
st.markdown("""
This application is powered by our custom-built core machine learning model. It allows you to:
- **📊 View Data Overview:** Analyze raw datasets and high-level KPIs.
- **🌌 RFM Segmentation:** Segment customers into distinct business tiers based on Recency, Frequency, and Monetary value.
- **💡 Business Insights:** Extract actionable, data-driven marketing strategies based on cluster profiles.
- **🤖 ML Clustering:** Dynamically segment customers using PCA & K-Means clustering in 3D.
- **🔮 Predict Persona (New):** Input a single customer's data to instantly predict their behavioral segment.
- **🚀 Campaign Simulator (New):** Estimate your ROI and predict the success of marketing campaigns targeting specific segments.

👈 **Please select a page from the sidebar to get started!**
""")

st.image("https://cdn.dribbble.com/users/1894420/screenshots/11693529/media/ba6cd5a7f9a1f26a7989d9c223c7c251.gif", use_container_width=True)

st.markdown("---")
st.header("📁 Upload Custom Data")
st.markdown("Upload your own customer dataset to override the default Kaggle data. Your file must contain the exact same columns as the original dataset for the features to map correctly.")

uploaded_file = st.file_uploader("Upload CSV/TSV", type=["csv", "txt", "tsv"])

if uploaded_file is not None:
    try:
        model = CustomerSegmentationModel()
        df_raw = model.load_data(source=uploaded_file)
        st.session_state['df_raw'] = df_raw
        st.success("✅ Custom dataset loaded! Navigate to other pages to see the results.")
    except Exception as e:
        st.error(f"Error loading file. Please ensure it has the correct columns. Details: {e}")
else:
    if st.button("Reset to Default Dataset"):
        if 'df_raw' in st.session_state:
            del st.session_state['df_raw']
            st.success("🔄 Reset to default Kaggle dataset.")
