import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# =========================
# LOAD DATA
# =========================
df = pd.read_excel("customer_clustering.xlsx")

# ambil sebagian biar ringan
df = df.sample(300, random_state=42)

# =========================
# PREPROCESSING
# =========================
df['total_spending'] = df['quantity'] * df['price']

X = df[['quantity','total_spending']]

# =========================
# MODEL
# =========================
model = KMeans(n_clusters=3, random_state=0)
df['cluster'] = model.fit_predict(X)

# =========================
# JUDUL
# =========================
st.title("Customer Clustering App")

# =========================
# GRAFIK 1
# =========================
st.subheader("Grafik Quantity vs Total Spending")

fig1, ax1 = plt.subplots()
ax1.scatter(df['quantity'], df['total_spending'], c=df['cluster'])
ax1.set_xlabel("Quantity")
ax1.set_ylabel("Total Spending")
st.pyplot(fig1)

# =========================
# GRAFIK 2
# =========================
st.subheader("Grafik Age vs Total Spending")

fig2, ax2 = plt.subplots()
ax2.scatter(df['age'], df['total_spending'], c=df['cluster'])
ax2.set_xlabel("Age")
ax2.set_ylabel("Total Spending")
st.pyplot(fig2)

# =========================
# TABEL 1 (DATA)
# =========================
st.subheader("Tabel Data Customer")
st.dataframe(df.head(10))

# =========================
# TABEL 2 (SUMMARY)
# =========================
st.subheader("Tabel Hasil Clustering")

summary = df.groupby('cluster').agg({
    'quantity':'mean',
    'total_spending':'mean',
    'cluster':'count'
}).rename(columns={'cluster':'jumlah_customer'})

st.dataframe(summary)

# =========================
# INTERAKTIF
# =========================
st.subheader("Coba Prediksi Customer")

qty = st.slider("Quantity", 1, 10)
price = st.slider("Price", 0, 5000)

total = qty * price

cluster = model.predict([[qty, total]])

st.success(f"Hasil Cluster: {cluster[0]}")