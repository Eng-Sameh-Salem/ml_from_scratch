import numpy as np
from collections import Counter
import math

def _gini(y):
    m = len(y)
    counts = Counter(y)
    return 1.0 - sum((c/m)**2 for c in counts.values())

def _mse(y):
    y = np.asarray(y)
    return np.mean((y - y.mean())**2)

class _TreeNode:
    __slots__ = ("feature","threshold","left","right","value")
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature; self.threshold = threshold; self.left = left; self.right = right; self.value = value

class DecisionTreeClassifier:
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth; self.min_samples_split = min_samples_split
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.root_ = self._grow(X, y, depth=0)
        return self
    def _best_split(self, X, y):
        m, n = X.shape
        best_gain, best_f, best_t = 0, None, None
        impurity_parent = _gini(y)
        for f in range(n):
            thresholds = np.unique(X[:,f])
            for t in thresholds:
                left = y[X[:,f] <= t]; right = y[X[:,f] > t]
                if len(left)<self.min_samples_split or len(right)<self.min_samples_split: 
                    continue
                gain = impurity_parent - (len(left)/m)*_gini(left) - (len(right)/m)*_gini(right)
                if gain > best_gain:
                    best_gain, best_f, best_t = gain, f, t
        return best_f, best_t
    def _grow(self, X, y, depth):
        if self.max_depth is not None and depth >= self.max_depth:
            return _TreeNode(value=Counter(y).most_common(1)[0][0])
        if len(np.unique(y)) == 1 or len(y) < self.min_samples_split:
            return _TreeNode(value=Counter(y).most_common(1)[0][0])
        f, t = self._best_split(X, y)
        if f is None:
            return _TreeNode(value=Counter(y).most_common(1)[0][0])
        left_idx = X[:,f] <= t
        left = self._grow(X[left_idx], y[left_idx], depth+1)
        right = self._grow(X[~left_idx], y[~left_idx], depth+1)
        return _TreeNode(feature=f, threshold=t, left=left, right=right)
    def _predict_one(self, x, node):
        if node.value is not None: return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        else:
            return self._predict_one(x, node.right)
    def predict(self, X):
        X = np.asarray(X)
        return np.array([self._predict_one(x, self.root_) for x in X])

class DecisionTreeRegressor:
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth; self.min_samples_split = min_samples_split
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y)
        self.root_ = self._grow(X, y, depth=0)
        return self
    def _best_split(self, X, y):
        m, n = X.shape
        best_imp, best_f, best_t = np.inf, None, None
        for f in range(n):
            thresholds = np.unique(X[:,f])
            for t in thresholds:
                left = y[X[:,f] <= t]; right = y[X[:,f] > t]
                if len(left)<self.min_samples_split or len(right)<self.min_samples_split: 
                    continue
                imp = (len(left)/m)*_mse(left) + (len(right)/m)*_mse(right)
                if imp < best_imp:
                    best_imp, best_f, best_t = imp, f, t
        return best_f, best_t
    def _grow(self, X, y, depth):
        if self.max_depth is not None and depth >= self.max_depth:
            return _TreeNode(value=float(np.mean(y)))
        if len(y) < self.min_samples_split or len(np.unique(y))==1:
            return _TreeNode(value=float(np.mean(y)))
        f, t = self._best_split(X, y)
        if f is None:
            return _TreeNode(value=float(np.mean(y)))
        left_idx = X[:,f] <= t
        left = self._grow(X[left_idx], y[left_idx], depth+1)
        right = self._grow(X[~left_idx], y[~left_idx], depth+1)
        return _TreeNode(feature=f, threshold=t, left=left, right=right)
    def _predict_one(self, x, node):
        if node.value is not None: return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        else:
            return self._predict_one(x, node.right)
    def predict(self, X):
        X = np.asarray(X)
        return np.array([self._predict_one(x, self.root_) for x in X])

class RandomForestClassifier:
    def __init__(self, n_estimators=10, max_depth=None, min_samples_split=2, max_features=None):
        self.n_estimators = n_estimators; self.max_depth=max_depth; self.min_samples_split=min_samples_split; self.max_features=max_features
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y)
        rng = np.random.default_rng(0)
        self.trees_ = []
        n, d = X.shape
        mf = self.max_features or int(math.sqrt(d)) or 1
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            feat_idx = rng.choice(d, mf, replace=False)
            tree = DecisionTreeClassifier(max_depth=self.max_depth, min_samples_split=self.min_samples_split)
            tree.fit(X[idx][:,feat_idx], y[idx])
            tree.feat_idx_ = feat_idx
            self.trees_.append(tree)
        return self
    def predict(self, X):
        X = np.asarray(X)
        preds = []
        for t in self.trees_:
            preds.append(t.predict(X[:, t.feat_idx_]))
        preds = np.vstack(preds).T
        out = []
        for row in preds:
            vals, counts = np.unique(row, return_counts=True)
            out.append(vals[np.argmax(counts)])
        return np.array(out)

class RandomForestRegressor:
    def __init__(self, n_estimators=10, max_depth=None, min_samples_split=2, max_features=None):
        self.n_estimators = n_estimators; self.max_depth=max_depth; self.min_samples_split=min_samples_split; self.max_features=max_features
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y)
        rng = np.random.default_rng(0)
        self.trees_ = []
        n, d = X.shape
        mf = self.max_features or int(math.sqrt(d)) or 1
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            feat_idx = rng.choice(d, mf, replace=False)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_split=self.min_samples_split)
            tree.fit(X[idx][:,feat_idx], y[idx])
            tree.feat_idx_ = feat_idx
            self.trees_.append(tree)
        return self
    def predict(self, X):
        X = np.asarray(X)
        preds = []
        for t in self.trees_:
            preds.append(t.predict(X[:, t.feat_idx_]))
        preds = np.vstack(preds).T
        return preds.mean(axis=1)