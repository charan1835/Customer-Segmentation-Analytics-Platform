import streamlit as st
import plotly.express as px
from core_model import CustomerSegmentationModel

st.set_page_config(page_title="ML Clustering", page_icon="🤖", layout="wide")

st.title("🤖 Unsupervised ML Clustering (K-Means)")
st.markdown("This page uses true Machine Learning (**Principal Component Analysis** for dimensionality reduction and **K-Means** for clustering) to find complex hidden patterns in the data.")

model = CustomerSegmentationModel()

@st.cache_data(show_spinner=False)
def get_ml_data(_model, df_raw_state=None, n_clusters=4):
    if df_raw_state is not None:
        raw = df_raw_state.copy()
    else:
        raw = _model.load_data()
    clean = _model.preprocess(raw)
    return _model.run_kmeans(clean, n_clusters=n_clusters)

df_raw_state = st.session_state.get('df_raw', None)

st.sidebar.markdown("### Model Tuning")
n_clusters = st.sidebar.slider("Number of Clusters (K)", min_value=2, max_value=8, value=4, step=1)

with st.spinner("Training K-Means Model..."):
    try:
        df_ml = get_ml_data(model, df_raw_state, n_clusters)
    except ImportError as e:
        st.error(f"⚠️ {e}")
        st.stop()
    except Exception as e:
        st.error(f"Failed to process dataset. Error: {e}")
        st.stop()

st.markdown("### 🌌 3D Cluster Visualization")
st.markdown("We reduced the complex multi-dimensional data down to 3 Principal Components to visualize the clusters in a 3D space.")

fig = px.scatter_3d(
    df_ml, 
    x='PCA1', 
    y='PCA2', 
    z='PCA3',
    color='Cluster_Label',
    hover_data=['Income', 'Total_Spend', 'Age', 'Frequency'],
    color_discrete_sequence=px.colors.qualitative.Bold,
    opacity=0.7
)
fig.update_layout(
    margin=dict(l=0, r=0, b=0, t=0),
    scene=dict(
        xaxis_title='PC 1',
        yaxis_title='PC 2',
        zaxis_title='PC 3'
    )
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.markdown("### 📊 Cluster Distribution")

col1, col2 = st.columns([1, 2])

with col1:
    dist = df_ml['Cluster_Label'].value_counts().reset_index()
    dist.columns = ['Cluster', 'Count']
    fig_pie = px.pie(
        dist, values='Count', names='Cluster', 
        hole=0.4, 
        color_discrete_sequence=px.colors.qualitative.Bold
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with col2:
    st.markdown("#### Average Metrics by Cluster")
    profile = df_ml.groupby('Cluster_Label')[model.features].mean().reset_index()
    for col in ['Income', 'Total_Spend', 'Age', 'Children', 'Recency', 'Frequency']:
        profile[col] = profile[col].round(2)
    st.dataframe(profile, use_container_width=True)

st.markdown("---")
st.markdown("### 📥 Export Clustered Data")

csv = df_ml.to_csv(index=False).encode('utf-8')
st.download_button(
    label="Download K-Means Clustered Data (.csv)",
    data=csv,
    file_name='kmeans_clustered_customers.csv',
    mime='text/csv',
)
