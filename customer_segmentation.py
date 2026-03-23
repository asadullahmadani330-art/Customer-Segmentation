import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. Load data
df = pd.read_csv("mall_customers.csv")  # Make sure the file is in the same folder

# 2. Preprocess data
# Check for missing values
if df.isnull().sum().any():
    df.fillna(df.median(numeric_only=True), inplace=True)

# Select features for clustering
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Determine optimal number of clusters using Elbow Method
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of clusters")
plt.ylabel("WCSS")
plt.show()

# 4. Train KMeans with chosen number of clusters (example: 5)
k = 5
kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
cluster_labels = kmeans.fit_predict(X_scaled)

# Add cluster labels to the dataframe
df_segmented = df.copy()
df_segmented['Cluster'] = cluster_labels

# 5. Visualize clusters
plt.figure(figsize=(8,5))
colors = ['red','blue','green','cyan','magenta']
for i in range(k):
    plt.scatter(df_segmented[df_segmented['Cluster']==i]['Annual Income (k$)'],
                df_segmented[df_segmented['Cluster']==i]['Spending Score (1-100)'],
                s=50, c=colors[i], label=f'Cluster {i}')
plt.title("Customer Segments")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.show()

# 6. Show sample customers with cluster labels
print("\nSample of customers with cluster labels:")
print(df_segmented.head(10))

# 7. Show summary of each cluster
print("\nCluster Summary (average values per cluster):")
print(df_segmented.groupby('Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean())