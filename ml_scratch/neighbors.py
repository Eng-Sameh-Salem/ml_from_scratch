import numpy as np

def _euclidean(a, b):
    return np.sqrt(((a-b)**2).sum(axis=1))

class KNNClassifier:
    def __init__(self, n_neighbors=5):
        self.k = n_neighbors
    def fit(self, X, y):
        self.X = np.asarray(X); self.y = np.asarray(y)
        return self
    def predict(self, X):
        X = np.asarray(X)
        preds = []
        for xi in X:
            d = _euclidean(self.X, xi)
            idx = np.argsort(d)[:self.k]
            vals, counts = np.unique(self.y[idx], return_counts=True)
            preds.append(vals[np.argmax(counts)])
        return np.array(preds)

class KNNRegressor:
    def __init__(self, n_neighbors=5):
        self.k = n_neighbors
    def fit(self, X, y):
        self.X = np.asarray(X); self.y = np.asarray(y)
        return self
    def predict(self, X):
        X = np.asarray(X)
        preds = []
        for xi in X:
            d = _euclidean(self.X, xi)
            idx = np.argsort(d)[:self.k]
            preds.append(self.y[idx].mean())
        return np.array(preds)