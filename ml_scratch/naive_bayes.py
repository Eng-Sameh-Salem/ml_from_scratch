import numpy as np

class GaussianNB:
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.mean_ = []; self.var_ = []; self.priors_ = []
        for c in self.classes_:
            Xc = X[y==c]
            self.mean_.append(Xc.mean(axis=0))
            self.var_.append(Xc.var(axis=0)+1e-9)
            self.priors_.append(len(Xc)/len(X))
        self.mean_ = np.array(self.mean_); self.var_ = np.array(self.var_); self.priors_ = np.array(self.priors_)
        return self
    def _log_gaussian(self, X, mean, var):
        return -0.5*np.sum(np.log(2*np.pi*var) + ((X-mean)**2)/var, axis=1)
    def predict(self, X):
        X = np.asarray(X)
        log_probs = []
        for i, c in enumerate(self.classes_):
            logp = np.log(self.priors_[i]) + self._log_gaussian(X, self.mean_[i], self.var_[i])
            log_probs.append(logp)
        log_probs = np.vstack(log_probs).T
        return self.classes_[np.argmax(log_probs, axis=1)]

class MultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.feature_count_ = np.zeros((len(self.classes_), X.shape[1]))
        self.class_count_ = np.zeros(len(self.classes_))
        for i, c in enumerate(self.classes_):
            Xc = X[y==c]
            self.feature_count_[i] = Xc.sum(axis=0) + self.alpha
            self.class_count_[i] = self.feature_count_[i].sum()
        self.feature_log_prob_ = np.log(self.feature_count_ / self.class_count_[:,None])
        self.class_log_prior_ = np.log(np.array([(y==c).mean() for c in self.classes_]))
        return self
    def predict(self, X):
        X = np.asarray(X)
        jll = X @ self.feature_log_prob_.T + self.class_log_prior_
        return self.classes_[np.argmax(jll, axis=1)]