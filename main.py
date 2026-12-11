import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# 1. Dataset load pannu
df = pd.read_csv("Mall_Customers.csv")
print(df.head())

# 2. Income vs Spending mattum edukkurom
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# 3. Elbow Method - evlo cluster nu paakka
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X)
    print(i, kmeans.inertia_)

# 4. Final - 5 Group ah pirikkurom
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X)

# 5. Graph kaatu
plt.figure(figsize=(10,6))
sns.scatterplot(data=df, x='Annual Income (k$)', y='Spending Score (1-100)', hue='Cluster', palette='viridis', s=100)
plt.title("Customer Segmentation")
plt.show()

print(df['Cluster'].value_counts())