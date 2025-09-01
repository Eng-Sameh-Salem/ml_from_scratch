import numpy as np

def rbf_kernel(X, Y=None, gamma=1.0):
    X = np.asarray(X); Y = X if Y is None else np.asarray(Y)
    X_norm = (X**2).sum(axis=1)[:,None]
    Y_norm = (Y**2).sum(axis=1)[None,:]
    K = X_norm + Y_norm - 2*X @ Y.T
    return np.exp(-gamma * K)

class RBFSVM:
    """A simplified RBF-kernel SVM using Pegasos-like updates in the dual.
    Binary classification (labels 0/1).
    """
    def __init__(self, C=1.0, gamma=0.5, n_iter=2000, random_state=0):
        self.C=C; self.gamma=gamma; self.n_iter=n_iter; self.random_state=random_state
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y).astype(float)
        y = np.where(y<=0, -1.0, 1.0)
        n = len(X)
        rng = np.random.default_rng(self.random_state)
        self.alpha_ = np.zeros(n)
        self.X_ = X; self.y_ = y
        for t in range(1, self.n_iter+1):
            i = rng.integers(0, n)
            Ki = rbf_kernel(X[i:i+1], X, self.gamma).ravel()
            margin = y[i] * np.sum(self.alpha_ * y * Ki)
            if margin < 1:
                self.alpha_[i] = min(self.C, self.alpha_[i] + 1.0)
            # بسيطة: انكماش خفيف للحفاظ على القيود
            self.alpha_ = np.clip(self.alpha_, 0, self.C)
        sv = self.alpha_ > 1e-8
        self.sv_idx_ = np.where(sv)[0]
        self.alpha_sv_ = self.alpha_[sv] * y[sv]
        self.X_sv_ = X[sv]
        return self
    def decision_function(self, X):
        K = rbf_kernel(X, self.X_sv_, self.gamma)
        return K @ self.alpha_sv_
    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)