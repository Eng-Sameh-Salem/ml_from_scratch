import numpy as np
from ml_scratch import KMeans, KMedoids, AgglomerativeClustering, PCA

rng = np.random.default_rng(3)
centers = np.array([[0,0],[5,5],[-5,5]])
X = np.vstack([rng.normal(loc=c, scale=0.8, size=(150,2)) for c in centers])

kmeans = KMeans(n_clusters=3).fit(X)
kmed = KMedoids(n_clusters=3).fit(X)
agg = AgglomerativeClustering(n_clusters=3).fit(X)
pca = PCA(n_components=2).fit(X)

print("KMeans inertia:", kmeans.inertia_)
print("KMedoids medoid indices:", kmed.medoid_indices_)
print("Agglomerative labels (first 10):", agg.labels_[:10])
print("PCA explained variance (first 2):", pca.explained_variance_[:2])