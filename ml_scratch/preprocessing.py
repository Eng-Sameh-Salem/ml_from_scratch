import numpy as np

class StandardScaler:
    def fit(self, X):
        X = np.asarray(X)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-12
        return self
    def transform(self, X):
        X = np.asarray(X)
        return (X - self.mean_) / self.std_
    def fit_transform(self, X):
        return self.fit(X).transform(X)

class MinMaxScaler:
    def fit(self, X):
        X = np.asarray(X)
        self.min_ = X.min(axis=0)
        self.max_ = X.max(axis=0)
        self.range_ = (self.max_ - self.min_) + 1e-12
        return self
    def transform(self, X):
        X = np.asarray(X)
        return (X - self.min_) / self.range_
    def fit_transform(self, X):
        return self.fit(X).transform(X)

class OneHotEncoder:
    def fit(self, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        return self
    def transform(self, y):
        y = np.asarray(y)
        m = len(y); k = len(self.classes_)
        oh = np.zeros((m, k))
        for i, val in enumerate(y):
            j = np.where(self.classes_ == val)[0][0]
            oh[i, j] = 1.0
        return oh
    def fit_transform(self, y):
        return self.fit(y).transform(y)