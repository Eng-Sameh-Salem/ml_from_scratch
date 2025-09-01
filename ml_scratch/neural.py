import numpy as np

def _relu(z): return np.maximum(0, z)
def _drelu(z): return (z > 0).astype(float)
def _sigmoid(z): return 1/(1+np.exp(-z))

class MLPClassifier:
    def __init__(self, hidden_layers=[32,], activation="relu", lr=0.05, n_iter=2000, random_state=0):
        self.hidden_layers = hidden_layers; self.activation=activation; self.lr=lr; self.n_iter=n_iter; self.random_state=random_state
    def _act(self, z):
        return _relu(z) if self.activation=="relu" else _sigmoid(z)
    def _dact(self, z):
        return _drelu(z) if self.activation=="relu" else (_sigmoid(z)*(1-_sigmoid(z)))
    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y).astype(int)
        n, d = X.shape
        k = int(y.max()) + 1
        rng = np.random.default_rng(self.random_state)
        layer_sizes = [d] + self.hidden_layers + [k]
        W, b = [], []
        for i in range(len(layer_sizes)-1):
            Wi = rng.normal(scale=1/np.sqrt(layer_sizes[i]), size=(layer_sizes[i], layer_sizes[i+1]))
            bi = np.zeros(layer_sizes[i+1])
            W.append(Wi); b.append(bi)
        Y = np.eye(k)[y]
        for _ in range(self.n_iter):
            # forward
            a = X
            zs, activations = [], [a]
            for i in range(len(W)-1):
                z = a @ W[i] + b[i]
                a = self._act(z)
                zs.append(z); activations.append(a)
            zL = a @ W[-1] + b[-1]
            zL = zL - zL.max(axis=1, keepdims=True)
            exp = np.exp(zL)
            P = exp / (exp.sum(axis=1, keepdims=True)+1e-12)
            # loss grad (cross entropy + softmax)
            delta = (P - Y) / n
            # backward
            dW = [None]*len(W); db = [None]*len(b)
            dW[-1] = activations[-1].T @ delta
            db[-1] = delta.sum(axis=0)
            for i in range(len(W)-2, -1, -1):
                delta = (delta @ W[i+1].T) * self._dact(zs[i])
                dW[i] = activations[i].T @ delta
                db[i] = delta.sum(axis=0)
            # update
            for i in range(len(W)):
                W[i] -= self.lr * dW[i]
                b[i] -= self.lr * db[i]
        self.W_, self.b_, self.classes_ = W, b, np.arange(k)
        return self
    def predict_proba(self, X):
        X = np.asarray(X)
        a = X
        for i in range(len(self.W_)-1):
            a = self._act(a @ self.W_[i] + self.b_[i])
        zL = a @ self.W_[-1] + self.b_[-1]
        zL = zL - zL.max(axis=1, keepdims=True)
        exp = np.exp(zL)
        P = exp / (exp.sum(axis=1, keepdims=True)+1e-12)
        return P
    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)