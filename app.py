import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(layout="wide")
st.title("🛍️ Customer Segmentation Dashboard")
st.write("Group customers based on income and purchasing behaviour using K-Means clustering")

df = pd.read_csv("Mall_Customers.csv")

k = st.sidebar.slider("Number of clusters (k)", 2, 10, 5)

X = df[["Annual Income (k$)", "Spending Score (1-100)"]]
model = KMeans(n_clusters=k, n_init=10, random_state=42)
df["Cluster"] = model.fit_predict(X)
score = silhouette_score(X, df["Cluster"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", len(df))
c2.metric("Average income", f"{df['Annual Income (k$)'].mean():.1f} k$")
c3.metric("Average spending score", f"{df['Spending Score (1-100)'].mean():.1f}")
c4.metric("Silhouette score", f"{score:.2f}")

st.subheader("Dataset preview")
st.dataframe(df.head())

st.subheader("Customers by segment")
st.bar_chart(df["Cluster"].value_counts())

st.subheader("Cluster Graph")
fig, ax = plt.subplots()
for i in range(k):
    d = df[df["Cluster"]==i]
    ax.scatter(d["Annual Income (k$)"], d["Spending Score (1-100)"], label=f"Cluster {i}")
ax.scatter(model.cluster_centers_[:,0], model.cluster_centers_[:,1], c="red", marker="X", s=200)
ax.set_xlabel("Annual Income (k$)")
ax.set_ylabel("Spending Score")
ax.legend()
st.pyplot(fig)
