import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Page config
st.set_page_config(page_title="Shopper Spectrum", page_icon="🛍️", layout="wide")

# 🔮 DARK LUXURY THEME CSS
st.markdown("""
<style>
    html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        font-family: 'Segoe UI', sans-serif;
        color: #f2f2f2;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(to bottom, #1a1a2e, #16213e);
        color: white;
    }
    h1, h2, h3 {
        color: #f5f5f5;
        text-align: center;
        font-weight: 700;
        text-shadow: 0 2px 6px rgba(255,255,255,0.05);
    }
    .card {
        background: rgba(255, 255, 255, 0.07);
        border-radius: 20px;
        padding: 30px;
        margin: 25px auto;
        max-width: 850px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.4);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .stButton>button {
        background: linear-gradient(to right, #c33764, #1d2671);
        color: white;
        font-size: 18px;
        padding: 12px 30px;
        border-radius: 12px;
        border: none;
        transition: all 0.3s ease-in-out;
        box-shadow: 0 4px 12px rgba(0,0,0,0.4);
    }
    .stButton>button:hover {
        transform: scale(1.05);
        background: linear-gradient(to right, #f7971e, #ffd200);
    }
    .stTextInput>div>input, .stNumberInput>div>input {
        background-color: #1e1e2e;
        color: white;
        font-size: 16px;
        padding: 10px;
        border-radius: 10px;
        border: 1px solid #444;
    }
    [role="radiogroup"] > label {
        color: #f5f5f5;
        font-weight: 600;
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)

## Apply custom sidebar styling to force white text
st.markdown("""
    <style>
    /* Make sidebar background dark luxurious */
    [data-testid="stSidebar"] {
        background: linear-gradient(145deg, #0d0d0d, #1f1f1f);
        color: white;
    }

    /* Make all text inside sidebar white */
    [data-testid="stSidebar"] * {
        color: white !important;
    }

    /* Radio button label color (selected and unselected) */
    .st-radio label {
        color: white !important;
        font-weight: 500 !important;
    }

    /* Style selected radio option */
    .stRadio > div[role='radiogroup'] > label[data-baseweb='radio']:has(input:checked) {
        background-color: #292929;
        border-radius: 10px;
        padding: 6px 12px;
        transition: all 0.3s ease-in-out;
    }

    </style>
""", unsafe_allow_html=True)

# Sidebar content
st.sidebar.title("📋 Navigation")
st.sidebar.markdown("**Choose Section:**")
page = st.sidebar.radio("", ["🏠 Home", "🎁 Product Recommender", "🧠 Segment Customers", "📘 About"])
st.sidebar.markdown("---")
st.sidebar.markdown("✨ Made  by Bhoomi")



# 🏠 HOME
if page == "🏠 Home":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.title("🛍️ Welcome to Shopper Spectrum")
    st.markdown("""
    Shopper Spectrum is a smart retail intelligence tool:
    - 🧠 Segment customers using RFM clustering
    - 🎯 Recommend products via similarity search

    👉 Use the sidebar to explore modules.
    """)
    st.markdown("</div>", unsafe_allow_html=True)

# 🎁 Product Recommender
elif page == "🎁 Product Recommender":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.title("🎯 Product Recommendation Engine")
    product_code = st.text_input("🔍 Enter Product Code (e.g. 85123A):")

    if st.button("Get Recommendations"):
        try:
            sim = pd.read_csv("product_similarity.csv", index_col=0)
            if product_code in sim.columns:
                recs = sim[product_code].sort_values(ascending=False)[1:6].index.tolist()
                st.success("💡 Top 5 Recommended Products:")
                for i, r in enumerate(recs, 1):
                    st.markdown(f"👉 {i}. {r}")
            else:
                st.warning("⚠️ Product code not found in data.")
        except Exception as e:
            st.error(f"❌ Error: {e}")
    st.markdown("</div>", unsafe_allow_html=True)

# 🧠 Segment Customers
elif page == "🧠 Segment Customers":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.title("🧠 RFM Customer Segmentation")

    r = st.number_input("📅 Recency (days since last purchase):", min_value=0, max_value=365)
    f = st.number_input("🔁 Frequency (purchase count):", min_value=0, max_value=100)
    m = st.number_input("💰 Monetary Value (£):", min_value=0, max_value=10000)

    if st.button("Predict Segment"):
        try:
            scaler = pickle.load(open("scaler.pkl", "rb"))
            model = pickle.load(open("kmeans_model.pkl", "rb"))
            features = scaler.transform([[r, f, m]])
            cluster = model.predict(features)[0]

            def label(r, f, m):
                if r < 60 and f > 10 and m > 1000:
                    return "🌟 High-Value"
                elif f >= 5:
                    return "🔄 Regular"
                elif r > 150:
                    return "⚠️ At-Risk"
                else:
                    return "🧭 Occasional"

            seg = label(r, f, m)
            st.success(f"✅ Predicted Segment: {seg} (Cluster #{cluster})")

        except Exception as e:
            st.error(f"❌ Error: {e}")
    st.markdown("</div>", unsafe_allow_html=True)

# 📘 ABOUT
elif page == "📘 About":
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.title("📘 About This Project")
    st.markdown("""
    Shopper Spectrum is a mini retail AI assistant designed for:
    - Customer value segmentation (RFM)
    - Collaborative product recommendations

    Tech Stack:
    - Python 🐍
    - Streamlit 💻
    - Scikit-learn, Pandas, NumPy 📊

    👩‍💻 Created  by Bhoomi 
    ✉️ Email: bhoomi@example.com
    """)
    st.markdown("</div>", unsafe_allow_html=True)
