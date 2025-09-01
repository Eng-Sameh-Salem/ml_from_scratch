import numpy as np
from .utils import add_bias
import math

class LinearRegression:
    def __init__(self, lr=0.01, n_iter=1000, fit_intercept=True, method='gd'):
        self.lr = lr; self.n_iter = n_iter; self.fit_intercept = fit_intercept; self.method = method
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y).reshape(-1,1)
        if self.fit_intercept:
            Xb = add_bias(X)
        else:
            Xb = X
        n, d = Xb.shape
        if self.method == 'normal':
            self.coef_ = np.linalg.pinv(Xb.T @ Xb) @ Xb.T @ y
        else:
            self.coef_ = np.zeros((d,1))
            for _ in range(self.n_iter):
                grad = (2/n) * Xb.T @ (Xb @ self.coef_ - y)
                self.coef_ -= self.lr * grad
        return self
    def predict(self, X):
        X = np.asarray(X)
        Xb = add_bias(X) if self.fit_intercept else X
        return (Xb @ self.coef_).ravel()

class LogisticRegression:
    def __init__(self, lr=0.1, n_iter=1000, fit_intercept=True, reg=0.0):
        self.lr = lr; self.n_iter = n_iter; self.fit_intercept = fit_intercept; self.reg = reg
    def _sigmoid(self, z):
        return 1/(1+np.exp(-z))
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y).reshape(-1,1)
        Xb = add_bias(X) if self.fit_intercept else X
        n, d = Xb.shape
        w = np.zeros((d,1))
        for _ in range(self.n_iter):
            p = self._sigmoid(Xb @ w)
            grad = (Xb.T @ (p - y))/n + self.reg*w
            w -= self.lr * grad
        self.coef_ = w
        self.classes_ = np.unique(y.ravel())
        return self
    def predict_proba(self, X):
        Xb = add_bias(X) if self.fit_intercept else X
        p = self._sigmoid(Xb @ self.coef_).ravel()
        return np.c_[1-p, p]
    def predict(self, X):
        return (self.predict_proba(X)[:,1] >= 0.5).astype(int)

class Perceptron:
    def __init__(self, lr=1.0, n_iter=1000, fit_intercept=True):
        self.lr = lr; self.n_iter = n_iter; self.fit_intercept = fit_intercept
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y).astype(int)
        Xb = add_bias(X) if self.fit_intercept else X
        w = np.zeros(Xb.shape[1])
        for _ in range(self.n_iter):
            for xi, yi in zip(Xb, y):
                pred = 1 if xi @ w >= 0 else 0
                w += self.lr * (yi - pred) * xi
        self.coef_ = w
        self.classes_ = np.array([0,1])
        return self
    def predict(self, X):
        Xb = add_bias(X) if self.fit_intercept else X
        return (Xb @ self.coef_ >= 0).astype(int)

class LinearSVM:
    # SGD hinge-loss SVM (binary, labels {-1, +1})
    def __init__(self, lr=0.1, n_iter=1000, C=1.0, fit_intercept=True):
        self.lr = lr; self.n_iter = n_iter; self.C = C; self.fit_intercept = fit_intercept
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y).astype(float)
        y = np.where(y<=0, -1, 1)
        Xb = add_bias(X) if self.fit_intercept else X
        w = np.zeros(Xb.shape[1])
        for t in range(1, self.n_iter+1):
            i = np.random.randint(0, len(Xb))
            xi, yi = Xb[i], y[i]
            cond = yi * (xi @ w)
            if cond < 1:
                grad = w - self.C * yi * xi
            else:
                grad = w
            eta = self.lr / math.sqrt(t)
            w -= eta * grad
        self.coef_ = w
        return self
    def decision_function(self, X):
        Xb = add_bias(X) if self.fit_intercept else X
        return Xb @ self.coef_
    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


class RidgeRegression:
    def __init__(self, lr=0.05, n_iter=2000, alpha=1.0, fit_intercept=True, method='gd'):
        self.lr=lr; self.n_iter=n_iter; self.alpha=alpha; self.fit_intercept=fit_intercept; self.method=method
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y).reshape(-1,1)
        Xb = add_bias(X) if self.fit_intercept else X
        if self.method=='normal':
            d = Xb.shape[1]
            self.coef_ = np.linalg.pinv(Xb.T @ Xb + self.alpha*np.eye(d)) @ Xb.T @ y
        else:
            n, d = Xb.shape
            w = np.zeros((d,1))
            for _ in range(self.n_iter):
                grad = (2/n) * Xb.T @ (Xb @ w - y) + 2*self.alpha*w
                w -= self.lr * grad
            self.coef_ = w
        return self
    def predict(self, X):
        Xb = add_bias(X) if self.fit_intercept else np.asarray(X)
        return (Xb @ self.coef_).ravel()

class LassoRegression:
    # subgradient descent (simple, not coordinate descent)
    def __init__(self, lr=0.01, n_iter=5000, alpha=0.1, fit_intercept=True):
        self.lr=lr; self.n_iter=n_iter; self.alpha=alpha; self.fit_intercept=fit_intercept
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y).reshape(-1,1)
        Xb = add_bias(X) if self.fit_intercept else X
        n, d = Xb.shape
        w = np.zeros((d,1))
        for _ in range(self.n_iter):
            grad = (2/n) * Xb.T @ (Xb @ w - y) + self.alpha * np.sign(w)
            w -= self.lr * grad
        self.coef_ = w
        return self
    def predict(self, X):
        Xb = add_bias(X) if self.fit_intercept else np.asarray(X)
        return (Xb @ self.coef_).ravel()

class SoftmaxRegression:
    # Multiclass logistic regression with softmax + cross-entropy
    def __init__(self, lr=0.1, n_iter=2000, fit_intercept=True, reg=0.0):
        self.lr=lr; self.n_iter=n_iter; self.fit_intercept=fit_intercept; self.reg=reg
    def _softmax(self, Z):
        Z = Z - Z.max(axis=1, keepdims=True)
        e = np.exp(Z); return e / (e.sum(axis=1, keepdims=True) + 1e-12)
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y).astype(int)
        Xb = add_bias(X) if self.fit_intercept else X
        n, d = Xb.shape
        k = int(y.max()) + 1
        W = np.zeros((d, k))
        Y = np.eye(k)[y]
        for _ in range(self.n_iter):
            P = self._softmax(Xb @ W)
            grad = (Xb.T @ (P - Y))/n + self.reg*W
            W -= self.lr * grad
        self.W_ = W; self.classes_ = np.arange(k)
        return self
    def predict_proba(self, X):
        Xb = add_bias(X) if self.fit_intercept else np.asarray(X)
        return self._softmax(Xb @ self.W_)
    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
