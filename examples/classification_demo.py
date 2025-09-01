import numpy as np
from ml_scratch import train_test_split, StandardScaler
from ml_scratch import LogisticRegression, Perceptron, LinearSVM, KNNClassifier, GaussianNB
from ml_scratch import accuracy_score, precision_recall_f1, confusion_matrix

rng = np.random.default_rng(1)
X = rng.normal(size=(500, 2))
y = (X[:,0] - 0.8*X[:,1] + rng.normal(scale=0.4, size=500) > 0).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
sc = StandardScaler().fit(X_train)
X_train, X_test = sc.transform(X_train), sc.transform(X_test)

models = [
    ("LogReg", LogisticRegression(lr=0.1, n_iter=1500)),
    ("Perceptron", Perceptron(n_iter=10)),
    ("LinearSVM", LinearSVM(lr=0.5, n_iter=2000, C=1.0)),
    ("KNN", KNNClassifier(n_neighbors=5)),
    ("GaussianNB", GaussianNB())
]

for name, m in models:
    m.fit(X_train, y_train)
    yp = m.predict(X_test)
    acc = accuracy_score(y_test, yp)
    p, r, f1 = precision_recall_f1(y_test, yp, pos_label=1)
    cm, labels = confusion_matrix(y_test, yp)
    print(f"{name:>10} | acc={acc:.3f} f1={f1:.3f}")
    print("Confusion Matrix:\n", cm)
    print("-"*40)