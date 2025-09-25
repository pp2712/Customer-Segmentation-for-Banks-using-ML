# dashboard.py

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Bank Customer Segmentation", layout="wide")

# ---------------------------
# Load Data
# ---------------------------
@st.cache_data
def load_data():
    return pd.read_csv("segmented_customers.csv")

data = load_data()

st.title("📊 Bank Customer Segmentation Dashboard")

# ---------------------------
# Sidebar Filters
# ---------------------------
st.sidebar.header("Filters")

# Cluster filter
clusters = st.sidebar.multiselect(
    "Select KMeans Clusters:",
    options=sorted(data["KMeansCluster"].unique()),
    default=sorted(data["KMeansCluster"].unique())
)

filtered_data = data[data["KMeansCluster"].isin(clusters)]

# ---------------------------
# Overview Metrics
# ---------------------------
st.subheader("Dataset Overview")
col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", len(filtered_data))
col2.metric("Unique KMeans Clusters", filtered_data["KMeansCluster"].nunique())
col3.metric("Unique DBSCAN Clusters", filtered_data["DBSCANCluster"].nunique())

st.dataframe(filtered_data.head(20))

# ---------------------------
# Cluster Distribution
# ---------------------------
st.subheader("Cluster Distribution")

fig, ax = plt.subplots(figsize=(8, 5))
sns.countplot(data=filtered_data, x="KMeansCluster", palette="viridis", ax=ax)
plt.title("Customer Count per KMeans Cluster")
st.pyplot(fig)

# ---------------------------
# Feature Comparison
# ---------------------------
st.subheader("Average Features by Cluster")

# Group by clusters
cluster_summary = filtered_data.groupby("KMeansCluster").mean(numeric_only=True)

st.dataframe(cluster_summary)

# Heatmap
fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(cluster_summary.T, cmap="coolwarm", annot=True, fmt=".2f")
plt.title("Cluster Feature Comparison")
st.pyplot(fig)

# ---------------------------
# Scatter Plot (PCA)
# ---------------------------
st.subheader("2D Visualization (PCA)")

fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(
    x=filtered_data["age"],
    y=filtered_data["balance"],
    hue=filtered_data["KMeansCluster"],
    palette="viridis",
    s=60,
    ax=ax
)
plt.xlabel("Age")
plt.ylabel("Balance")
plt.title("Customer Segmentation (Age vs Balance)")
st.pyplot(fig)

# ---------------------------
# Single Customer Prediction (Optional)
# ---------------------------
st.subheader("🔍 Try a New Customer Profile")

age = st.slider("Age", 18, 95, 30)
balance = st.slider("Balance", -5000, 100000, 5000)
duration = st.slider("Campaign Duration", 0, 5000, 100)

st.write(f"Age: {age}, Balance: {balance}, Duration: {duration}")
st.info("In production, this input could be fed into the trained clustering model to predict the cluster.")
