import numpy as np
from itertools import product

def train_test_split(X, y, test_size=0.2, shuffle=True, random_state=None):
    rng = np.random.default_rng(random_state)
    n = len(X)
    idx = np.arange(n)
    if shuffle:
        rng.shuffle(idx)
    ts = int(n * (1 - test_size))
    train_idx, test_idx = idx[:ts], idx[ts:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

class KFold:
    def __init__(self, n_splits=5, shuffle=True, random_state=None):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state
    def split(self, X):
        n = len(X)
        idx = np.arange(n)
        if self.shuffle:
            rng = np.random.default_rng(self.random_state)
            rng.shuffle(idx)
        folds = np.array_split(idx, self.n_splits)
        for i in range(self.n_splits):
            test_idx = folds[i]
            train_idx = np.concatenate([folds[j] for j in range(self.n_splits) if j!=i])
            yield train_idx, test_idx

class GridSearchCV:
    def __init__(self, estimator, param_grid, cv=5, scoring=None):
        self.estimator = estimator
        self.param_grid = param_grid
        self.cv = cv if hasattr(cv, 'split') else KFold(cv)
        self.scoring = scoring
        self.best_params_ = None
        self.best_score_ = None
        self.best_estimator_ = None

    def _score(self, model, X_val, y_val):
        if self.scoring:
            return self.scoring(model, X_val, y_val)
        # default: try accuracy for classifiers, -MSE for regressors
        if hasattr(model, 'predict_proba') or hasattr(model, 'classes_'):
            y_pred = model.predict(X_val)
            return (y_pred == y_val).mean()
        else:
            y_pred = model.predict(X_val)
            return -((y_pred - y_val)**2).mean()

    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y)
        keys = list(self.param_grid.keys())
        self.best_score_ = -np.inf
        for combo in product(*[self.param_grid[k] for k in keys]):
            params = dict(zip(keys, combo))
            scores = []
            for tr, te in self.cv.split(X):
                model = self.estimator.__class__(**{**self.estimator.__dict__, **params})
                model.fit(X[tr], y[tr])
                scores.append(self._score(model, X[te], y[te]))
            m = np.mean(scores)
            if m > self.best_score_:
                self.best_score_ = m
                self.best_params_ = params
                self.best_estimator_ = self.estimator.__class__(**{**self.estimator.__dict__, **params})
                self.best_estimator_.fit(X, y)
        return self