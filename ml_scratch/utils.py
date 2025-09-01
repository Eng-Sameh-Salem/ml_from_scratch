import numpy as np

def to_2d(x):
    x = np.array(x)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    return x

def add_bias(X):
    X = np.asarray(X)
    return np.c_[np.ones((X.shape[0], 1)), X]

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)