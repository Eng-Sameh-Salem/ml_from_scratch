import numpy as np
from .tree import DecisionTreeRegressor

class GradientBoostingRegressor:
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators=n_estimators; self.learning_rate=learning_rate; self.max_depth=max_depth
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y).astype(float)
        self.trees_ = []
        pred = np.full_like(y, y.mean(), dtype=float)
        self.init_ = y.mean()
        for _ in range(self.n_estimators):
            residual = y - pred
            tree = DecisionTreeRegressor(max_depth=self.max_depth)
            tree.fit(X, residual)
            update = tree.predict(X)
            pred += self.learning_rate * update
            self.trees_.append(tree)
        return self
    def predict(self, X):
        X = np.asarray(X)
        pred = np.full(X.shape[0], self.init_)
        for t in self.trees_:
            pred += self.learning_rate * t.predict(X)
        return pred

class GradientBoostingClassifier:
    # Binary, logistic loss
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3):
        self.n_estimators=n_estimators; self.learning_rate=learning_rate; self.max_depth=max_depth
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y).astype(int)
        y = np.where(y<=0, 0, 1)
        self.trees_ = []
        # log-odds init
        p = (y.mean() + 1e-6)
        self.init_ = np.log(p/(1-p))
        F = np.full_like(y, self.init_, dtype=float)
        for _ in range(self.n_estimators):
            p = 1/(1+np.exp(-F))
            residual = y - p  # negative gradient of log-loss
            tree = DecisionTreeRegressor(max_depth=self.max_depth)
            tree.fit(X, residual)
            update = tree.predict(X)
            F += self.learning_rate * update
            self.trees_.append(tree)
        return self
    def predict_proba(self, X):
        X = np.asarray(X)
        F = np.full(X.shape[0], self.init_)
        for t in self.trees_:
            F += self.learning_rate * t.predict(X)
        p = 1/(1+np.exp(-F))
        return np.c_[1-p, p]
    def predict(self, X):
        return (self.predict_proba(X)[:,1] >= 0.5).astype(int)