import streamlit as st
import joblib
import pandas as pd
import os

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>

.main-title{
    font-size:38px;
    font-weight:bold;
    color:#2E86C1;
}

.sub-title{
    font-size:18px;
    color:gray;
}

.metric-card{
    background-color:#F8F9F9;
    padding:15px;
    border-radius:10px;
    text-align:center;
    box-shadow:0px 0px 8px rgba(0,0,0,0.15);
}

.footer{
    text-align:center;
    color:gray;
    font-size:14px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Title
# -----------------------------
st.markdown(
    '<p class="main-title">📊 Customer Segmentation Dashboard</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-title">Machine Learning Project using K-Means Clustering</p>',
    unsafe_allow_html=True
)

# -----------------------------
# Business Problem
# -----------------------------
st.info("""
### 🎯 Business Objective

Segment customers based on their **Annual Income** and **Spending Score**
to identify different customer groups for personalized marketing campaigns.

Algorithm Used:
- K-Means Clustering
""")

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data/Mall_Customers.csv")

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("models/kmeans.pkl")

# -----------------------------
# KPI Cards
# -----------------------------
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("👥 Customers", len(df))

with col2:
    st.metric(
        "💰 Avg Income",
        f"{df['Annual Income (k$)'].mean():.1f} K"
    )

with col3:
    st.metric(
        "🛒 Avg Spending",
        f"{df['Spending Score (1-100)'].mean():.1f}"
    )

with col4:
    st.metric(
        "🎯 Clusters",
        "5"
    )

st.divider()

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("🎯 Customer Prediction")

st.sidebar.write(
    "Enter customer information."
)

income = st.sidebar.slider(
    "Annual Income (k$)",
    10,
    150,
    50
)

score = st.sidebar.slider(
    "Spending Score",
    1,
    100,
    50
)

if st.sidebar.button("Predict Segment"):

    cluster = model.predict([[income, score]])[0]

    cluster_names = {

        0: "💎 Premium Customers",

        1: "💰 High Income - Low Spending",

        2: "⭐ Regular Customers",

        3: "🛒 Budget Customers",

        4: "🔥 High Spending Customers"
    }

    st.success("Prediction Completed")

    st.subheader("Prediction Result")

    st.write("### Customer belongs to:")

    st.success(cluster_names.get(cluster))

# -----------------------------
# Dataset Preview
# -----------------------------
st.subheader("📂 Customer Dataset")

st.dataframe(
    df,
    use_container_width=True
)

st.divider()

# -----------------------------
# Graphs
# -----------------------------
left, right = st.columns(2)

with left:

    st.subheader("📈 Elbow Method")

    if os.path.exists("outputs/elbow_plot.png"):
        st.image(
            "outputs/elbow_plot.png",
            use_container_width=True
        )

with right:

    st.subheader("🎯 Customer Segments")

    if os.path.exists("outputs/clusters.png"):
        st.image(
            "outputs/clusters.png",
            use_container_width=True
        )

st.divider()

# -----------------------------
# Business Insights
# -----------------------------
st.subheader("📊 Business Insights")

st.success("""
✔ Premium Customers → Offer VIP Memberships

✔ High Spending Customers → Recommend Premium Products

✔ High Income but Low Spending → Target with Personalized Campaigns

✔ Budget Customers → Discounts and Coupons

✔ Regular Customers → Loyalty Programs
""")

st.divider()

# -----------------------------
# Technology Stack
# -----------------------------
st.subheader("🛠 Technology Stack")

tech1, tech2, tech3 = st.columns(3)

with tech1:
    st.write("✔ Python")
    st.write("✔ Pandas")
    st.write("✔ NumPy")

with tech2:
    st.write("✔ Scikit-Learn")
    st.write("✔ K-Means")
    st.write("✔ Joblib")

with tech3:
    st.write("✔ Streamlit")
    st.write("✔ Matplotlib")
    st.write("✔ Machine Learning")

st.divider()

# -----------------------------
# Footer
# -----------------------------
st.markdown(
"""
<div class="footer">

Customer Segmentation Dashboard • Developed using Python, Streamlit, and Scikit-Learn

</div>
""",
unsafe_allow_html=True
)