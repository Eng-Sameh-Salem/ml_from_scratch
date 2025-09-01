import numpy as np

class GaussianMixture:
    def __init__(self, n_components=2, n_iter=100, tol=1e-4, random_state=0):
        self.k=n_components; self.n_iter=n_iter; self.tol=tol; self.random_state=random_state
    def fit(self, X):
        X = np.asarray(X); n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        mu = X[rng.choice(n, self.k, replace=False)]
        pi = np.ones(self.k)/self.k
        cov = np.array([np.cov(X, rowvar=False) + 1e-6*np.eye(d) for _ in range(self.k)])
        prev_ll = -np.inf
        for _ in range(self.n_iter):
            # E-step
            resp = np.zeros((n, self.k))
            for j in range(self.k):
                diff = X - mu[j]
                inv = np.linalg.inv(cov[j])
                expo = np.exp(-0.5*np.sum(diff @ inv * diff, axis=1))
                denom = np.sqrt((2*np.pi)**d * (np.linalg.det(cov[j]) + 1e-12))
                resp[:, j] = pi[j] * (expo / (denom + 1e-12))
            resp = resp / (resp.sum(axis=1, keepdims=True) + 1e-12)
            # M-step
            Nk = resp.sum(axis=0)
            pi = Nk / n
            mu = (resp.T @ X) / (Nk[:,None] + 1e-12)
            for j in range(self.k):
                diff = X - mu[j]
                cov[j] = (resp[:,j][:,None] * (diff)).T @ (diff) / (Nk[j] + 1e-12) + 1e-6*np.eye(d)
            # log-likelihood
            ll = 0.0
            for j in range(self.k):
                diff = X - mu[j]
                inv = np.linalg.inv(cov[j])
                expo = np.exp(-0.5*np.sum(diff @ inv * diff, axis=1))
                denom = np.sqrt((2*np.pi)**d * (np.linalg.det(cov[j]) + 1e-12))
                ll += pi[j] * (expo / (denom + 1e-12))
            ll = np.sum(np.log(ll + 1e-12))
            if np.abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll
        self.weights_, self.means_, self.covariances_ = pi, mu, cov
        return self
    def predict(self, X):
        X = np.asarray(X); n, d = X.shape
        resp = np.zeros((n, self.k))
        for j in range(self.k):
            diff = X - self.means_[j]
            inv = np.linalg.inv(self.covariances_[j])
            expo = np.exp(-0.5*np.sum(diff @ inv * diff, axis=1))
            denom = np.sqrt((2*np.pi)**d * (np.linalg.det(self.covariances_[j]) + 1e-12))
            resp[:, j] = self.weights_[j] * (expo / (denom + 1e-12))
        return resp.argmax(axis=1)