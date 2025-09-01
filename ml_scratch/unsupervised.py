import numpy as np

class KMeans:
    def __init__(self, n_clusters=3, n_init=5, max_iter=100):
        self.k = n_clusters; self.n_init=n_init; self.max_iter=max_iter
    def fit(self, X):
        X = np.asarray(X)
        best_inertia = np.inf
        rng = np.random.default_rng(0)
        for _ in range(self.n_init):
            idx = rng.choice(len(X), self.k, replace=False)
            centroids = X[idx].copy()
            for _ in range(self.max_iter):
                d = ((X[:,None,:]-centroids[None,:,:])**2).sum(axis=2)
                labels = d.argmin(axis=1)
                new_centroids = np.array([X[labels==j].mean(axis=0) if np.any(labels==j) else centroids[j] for j in range(self.k)])
                if np.allclose(new_centroids, centroids): break
                centroids = new_centroids
            inertia = ((X - centroids[labels])**2).sum()
            if inertia < best_inertia:
                best_inertia = inertia
                self.cluster_centers_ = centroids
                self.labels_ = labels
                self.inertia_ = inertia
        return self
    def predict(self, X):
        X = np.asarray(X)
        d = ((X[:,None,:]-self.cluster_centers_[None,:,:])**2).sum(axis=2)
        return d.argmin(axis=1)

class KMedoids:
    def __init__(self, n_clusters=3, max_iter=100):
        self.k = n_clusters; self.max_iter=max_iter
    def fit(self, X):
        X = np.asarray(X)
        rng = np.random.default_rng(0)
        medoid_idx = rng.choice(len(X), self.k, replace=False)
        for _ in range(self.max_iter):
            d = np.sqrt(((X[:,None,:]-X[medoid_idx][None,:,:])**2).sum(axis=2))
            labels = d.argmin(axis=1)
            new_medoids = medoid_idx.copy()
            for j in range(self.k):
                cluster_idx = np.where(labels==j)[0]
                if len(cluster_idx)==0: continue
                intra = np.sum(np.sqrt(((X[cluster_idx][:,None,:]-X[cluster_idx][None,:,:])**2).sum(axis=2)), axis=1)
                new_medoids[j] = cluster_idx[np.argmin(intra)]
            if np.all(new_medoids==medoid_idx): break
            medoid_idx = new_medoids
        self.medoid_indices_ = medoid_idx
        self.cluster_centers_ = X[medoid_idx]
        self.labels_ = labels
        return self
    def predict(self, X):
        X = np.asarray(X)
        d = np.sqrt(((X[:,None,:]-self.cluster_centers_[None,:,:])**2).sum(axis=2))
        return d.argmin(axis=1)

class AgglomerativeClustering:
    def __init__(self, n_clusters=2, linkage='single'):
        self.n_clusters=n_clusters; self.linkage=linkage
    def fit(self, X):
        X = np.asarray(X)
        clusters = [{i} for i in range(len(X))]
        dist = lambda a,b: np.min(np.sqrt(((X[list(a)][:,None,:]-X[list(b)][None,:,:])**2).sum(axis=2))) if self.linkage=='single' else                            np.max(np.sqrt(((X[list(a)][:,None,:]-X[list(b)][None,:,:])**2).sum(axis=2)))
        while len(clusters) > self.n_clusters:
            best = (None, None, np.inf)
            for i in range(len(clusters)):
                for j in range(i+1, len(clusters)):
                    d = dist(clusters[i], clusters[j])
                    if d < best[2]:
                        best = (i, j, d)
            i, j, _ = best
            clusters[i] = clusters[i] | clusters[j]
            del clusters[j]
        labels = np.zeros(len(X), dtype=int)
        for cid, cl in enumerate(clusters):
            for idx in cl: labels[idx]=cid
        self.labels_ = labels
        return self

class PCA:
    def __init__(self, n_components=None):
        self.n_components = n_components
    def fit(self, X):
        X = np.asarray(X)
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        C = np.cov(Xc, rowvar=False)
        vals, vecs = np.linalg.eigh(C)
        order = np.argsort(vals)[::-1]
        self.components_ = vecs[:, order]
        self.explained_variance_ = vals[order]
        return self
    def transform(self, X):
        Xc = np.asarray(X) - self.mean_
        if self.n_components is None:
            return Xc @ self.components_
        return Xc @ self.components_[:, :self.n_components]
    def fit_transform(self, X):
        return self.fit(X).transform(X)


class DBSCAN:
    def __init__(self, eps=0.5, min_samples=5):
        self.eps=eps; self.min_samples=min_samples
    def fit(self, X):
        X = np.asarray(X)
        n = len(X)
        labels = -np.ones(n, dtype=int)
        visited = np.zeros(n, dtype=bool)
        cid = 0
        for i in range(n):
            if visited[i]: continue
            visited[i] = True
            d = np.sqrt(((X - X[i])**2).sum(axis=1))
            neighbors = np.where(d <= self.eps)[0]
            if len(neighbors) < self.min_samples:
                labels[i] = -1  # noise
            else:
                labels[i] = cid
                seeds = set(neighbors.tolist())
                seeds.discard(i)
                while seeds:
                    j = seeds.pop()
                    if not visited[j]:
                        visited[j] = True
                        dj = np.sqrt(((X - X[j])**2).sum(axis=1))
                        neigh_j = np.where(dj <= self.eps)[0]
                        if len(neigh_j) >= self.min_samples:
                            seeds |= set(neigh_j.tolist())
                    if labels[j] == -1:
                        labels[j] = cid
                    if labels[j] == -1 or labels[j] == cid:
                        labels[j] = cid
                cid += 1
        self.labels_ = labels
        return self
