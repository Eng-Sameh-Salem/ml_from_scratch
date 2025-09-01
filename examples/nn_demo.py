import numpy as np
from ml_scratch import MLPClassifier, train_test_split, StandardScaler, accuracy_score

rng = np.random.default_rng(42)
X = rng.normal(size=(600, 2))
y = ((X[:,0]**2 + X[:,1]**2) > 1.0).astype(int)  # nonlinear decision boundary (circle)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
sc = StandardScaler().fit(X_tr)
X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)

mlp = MLPClassifier(hidden_layers=[16, 16], activation="relu", lr=0.05, n_iter=3000).fit(X_tr, y_tr)
pred = mlp.predict(X_te)
print("MLP accuracy:", accuracy_score(y_te, pred))