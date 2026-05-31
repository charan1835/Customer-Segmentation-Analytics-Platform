import streamlit as st
import pandas as pd
import time
from core_model import CustomerSegmentationModel

st.set_page_config(page_title="Predict Persona", page_icon="🔮", layout="wide")

st.title("🔮 Predict Customer Persona")
st.markdown("Got a new customer? Enter their recent activity below to instantly determine their behavioral segment and get real-time marketing recommendations.")

model = CustomerSegmentationModel()

@st.cache_data(show_spinner=False)
def get_base_data(_model, df_raw_state=None):
    if df_raw_state is not None:
        raw = df_raw_state.copy()
    else:
        raw = _model.load_data()
    return _model.preprocess(raw)

df_raw_state = st.session_state.get('df_raw', None)
try:
    df_clean = get_base_data(model, df_raw_state)
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# --- Sample Data Logic ---
if 'pred_recency' not in st.session_state: st.session_state.pred_recency = 30
if 'pred_frequency' not in st.session_state: st.session_state.pred_frequency = 5
if 'pred_monetary' not in st.session_state: st.session_state.pred_monetary = 250.0

def load_sample_persona(persona_type):
    if persona_type == "champion":
        st.session_state.pred_recency = 5
        st.session_state.pred_frequency = 25
        st.session_state.pred_monetary = 1500.0
    elif persona_type == "at_risk":
        st.session_state.pred_recency = 90
        st.session_state.pred_frequency = 18
        st.session_state.pred_monetary = 900.0
    elif persona_type == "lost":
        st.session_state.pred_recency = 200
        st.session_state.pred_frequency = 2
        st.session_state.pred_monetary = 35.0

st.markdown("---")
st.subheader("👤 Customer Data Input")
st.markdown("**🎲 Quick Fill:**")
bcol1, bcol2, bcol3 = st.columns(3)
bcol1.button("👑 Load 'Super VIP' Profile", on_click=load_sample_persona, args=("champion",), use_container_width=True)
bcol2.button("⚠️ Load 'At Risk' Profile", on_click=load_sample_persona, args=("at_risk",), use_container_width=True)
bcol3.button("💤 Load 'Lost Customer' Profile", on_click=load_sample_persona, args=("lost",), use_container_width=True)
st.markdown("<br>", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    recency = st.number_input("Recency (Days since last purchase)", min_value=0, max_value=365, key="pred_recency")
with col2:
    frequency = st.number_input("Frequency (Total number of purchases)", min_value=1, max_value=100, key="pred_frequency")
with col3:
    monetary = st.number_input("Monetary (Total $ spent)", min_value=0.0, max_value=5000.0, step=10.0, key="pred_monetary")

st.markdown("<br>", unsafe_allow_html=True)

if st.button("🪄 Predict Customer Persona", use_container_width=True, type="primary"):
    with st.spinner("Analyzing customer behavior..."):
        time.sleep(1) # Add a slight delay for a "processing" effect
        
        # Create a mock dataframe for the new user
        # We only need Recency, Frequency, Total_Spend to calculate RFM
        new_customer = pd.DataFrame({
            'Recency': [recency],
            'Frequency': [frequency],
            'Total_Spend': [monetary],
            # Fill dummy data for other columns to prevent errors in any core model logic if it exists
            'Income': [50000],
            'Age': [35],
            'Children': [0]
        })
        
        # Append to base data to calculate relative quantiles correctly
        # We only take the required columns to avoid issues
        df_eval = pd.concat([df_clean[['Recency', 'Frequency', 'Total_Spend']], new_customer], ignore_index=True)
        
        # Run RFM
        try:
            df_eval_rfm = model.run_rfm(df_eval)
            predicted_segment = df_eval_rfm.iloc[-1]['Segment']
            
            st.markdown("---")
            st.subheader("🎯 Prediction Result")
            
            if "Champions" in predicted_segment:
                st.success(f"### {predicted_segment}")
                st.markdown("**Action:** Give them early access to new products, invite them to loyalty programs, and ask for reviews.")
            elif "Promising" in predicted_segment:
                st.info(f"### {predicted_segment}")
                st.markdown("**Action:** Send them welcome emails, onboarding guides, and an immediate discount on their next purchase to turn them into frequent buyers.")
            elif "At Risk" in predicted_segment:
                st.warning(f"### {predicted_segment}")
                st.markdown("**Action:** Send personalized 'We Miss You' campaigns, massive win-back discounts, or call them if they are high-ticket clients.")
            elif "Lost" in predicted_segment:
                st.error(f"### {predicted_segment}")
                st.markdown("**Action:** Don't waste expensive marketing budget on them. Put them on a standard, automated newsletter drop.")
            else:
                st.markdown(f"### {predicted_segment}")
                st.markdown("**Action:** Standard promotional cadences and occasional cross-sell recommendations.")
                
            
            
        except Exception as e:
            st.error(f"Prediction failed: {e}")
