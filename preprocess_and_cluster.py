# preprocess_and_cluster.py

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score

# ---------------------------
# Step 1: Load Dataset
# ---------------------------
DATASET = "bank.csv"   # Your uploaded dataset
PROCESSED_CSV = "processed_bank.csv"  # Output file

print("Loading dataset...")
data = pd.read_csv(DATASET, delimiter=";")  # UCI bank dataset uses ';'
print(f"Shape: {data.shape}")
print(data.head())

# ---------------------------
# Step 2: Preprocessing
# ---------------------------

# Encode categorical variables
cat_cols = data.select_dtypes(include=["object"]).columns
label_encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

print(f"After encoding shape: {data.shape}")

# Scale numerical values
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# Save processed dataset safely
dir_name = os.path.dirname(PROCESSED_CSV)
if dir_name:  # only create folder if path exists
    os.makedirs(dir_name, exist_ok=True)

pd.DataFrame(scaled_data, columns=data.columns).to_csv(PROCESSED_CSV, index=False)
print(f"Processed dataset saved to {PROCESSED_CSV}")

# ---------------------------
# Step 3: Dimensionality Reduction (PCA)
# ---------------------------
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(scaled_data)
print("Explained variance ratio:", pca.explained_variance_ratio_)

# ---------------------------
# Step 4: K-Means Clustering
# ---------------------------
inertia = []
sil_scores = []
K = range(2, 10)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(reduced_data)
    inertia.append(kmeans.inertia_)
    sil_scores.append(silhouette_score(reduced_data, kmeans.labels_))

# Plot elbow method
plt.figure(figsize=(8, 5))
plt.plot(K, inertia, marker="o")
plt.title("Elbow Method (K-Means)")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.savefig("elbow_method.png")
plt.show()

# Plot silhouette scores
plt.figure(figsize=(8, 5))
plt.plot(K, sil_scores, marker="o")
plt.title("Silhouette Scores (K-Means)")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette Score")
plt.savefig("silhouette_scores.png")
plt.show()

# Final KMeans with optimal k (choose based on elbow/silhouette)
optimal_k = 4
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(reduced_data)

# Visualize clusters
plt.figure(figsize=(8, 6))
sns.scatterplot(x=reduced_data[:, 0], y=reduced_data[:, 1], hue=kmeans_labels, palette="viridis", s=50)
plt.title("Customer Segmentation with K-Means")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.savefig("kmeans_clusters.png")
plt.show()

# ---------------------------
# Step 5: DBSCAN Clustering
# ---------------------------
dbscan = DBSCAN(eps=0.5, min_samples=10)
dbscan_labels = dbscan.fit_predict(reduced_data)

plt.figure(figsize=(8, 6))
sns.scatterplot(x=reduced_data[:, 0], y=reduced_data[:, 1], hue=dbscan_labels, palette="tab10", s=50)
plt.title("Customer Segmentation with DBSCAN")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.savefig("dbscan_clusters.png")
plt.show()

# ---------------------------
# Step 6: Attach clusters to original data
# ---------------------------
data["KMeansCluster"] = kmeans_labels
data["DBSCANCluster"] = dbscan_labels

# Save final dataset with cluster labels
data.to_csv("segmented_customers.csv", index=False)
print("Final dataset with clusters saved as segmented_customers.csv")
