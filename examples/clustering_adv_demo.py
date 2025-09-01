import numpy as np
from ml_scratch import GaussianMixture, DBSCAN

rng = np.random.default_rng(3)
X1 = rng.normal(loc=[0,0], scale=0.5, size=(200,2))
X2 = rng.normal(loc=[3,3], scale=0.8, size=(250,2))
X = np.vstack([X1, X2])

gmm = GaussianMixture(n_components=2, n_iter=100).fit(X)
print("GMM means:", gmm.means_)

db = DBSCAN(eps=0.7, min_samples=5).fit(X)
print("DBSCAN labels (first 20):", db.labels_[:20])