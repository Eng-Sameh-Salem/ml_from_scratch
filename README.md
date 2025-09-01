# ML From Scratch (NumPy Only)

A pure-NumPy machine learning mini-library implementing popular algorithms **from scratch** (no scikit-learn). Comes with clean examples and simple APIs.

## Features
- **Supervised**: Linear Regression, Ridge, Lasso, Logistic Regression, **Softmax Regression** (multiclass), Perceptron, **Linear SVM** (SGD), **KNN** (Classifier/Regressor), **Naive Bayes** (Gaussian/Multinomial), **Decision Trees** (Classifier/Regressor), **Random Forest** (Classifier/Regressor).
- **Unsupervised**: **KMeans**, **KMedoids**, **Agglomerative Clustering** (single/complete), **DBSCAN**, **PCA**, **Gaussian Mixture (EM)**.
- **Boosting**: **GradientBoostingClassifier** and **GradientBoostingRegressor** (simple gradient boosting with shallow trees).
- **Model selection & preprocessing**: `train_test_split`, `KFold`, lightweight `GridSearchCV`, `StandardScaler`, `MinMaxScaler`, `OneHotEncoder`.
- **Metrics**: `accuracy_score`, `precision_recall_f1`, `confusion_matrix`, `mean_squared_error`, `r2_score`, `roc_auc_score`.

> Educational code with minimal dependencies → great for learning, small projects, and interviews.

## Installation
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick Start
```python
import numpy as np
from ml_scratch import train_test_split, StandardScaler, LogisticRegression, accuracy_score

rng = np.random.default_rng(0)
X = rng.normal(size=(400, 2))
y = (X[:,0] + 0.5*X[:,1] + rng.normal(scale=0.3, size=400) > 0).astype(int)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
sc = StandardScaler().fit(X_tr)
X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)

clf = LogisticRegression(lr=0.1, n_iter=2000).fit(X_tr, y_tr)
pred = clf.predict(X_te)
print("Accuracy:", accuracy_score(y_te, pred))
```

## Examples
Run any script from the `examples/` folder:
```bash
python examples/classification_demo.py
python examples/regression_demo.py
python examples/clustering_pca_demo.py
python examples/nn_demo.py
python examples/gboost_demo.py
python examples/clustering_adv_demo.py
```

## Project Structure
```
ml_scratch/
  __init__.py
  linear_model.py      # Linear/Logistic/Softmax, Ridge/Lasso, Perceptron, Linear SVM
  neighbors.py         # KNN Classifier/Regressor
  naive_bayes.py       # GaussianNB, MultinomialNB
  tree.py              # Decision Trees & Random Forests
  boosting.py          # Gradient Boosting (classifier/regressor)
  mixture.py           # Gaussian Mixture (EM)
  kernel.py            # Simplified RBF SVM
  unsupervised.py      # KMeans, KMedoids, Agglomerative, PCA, DBSCAN
  preprocessing.py     # Scalers & OneHotEncoder
  model_selection.py   # train_test_split, KFold, GridSearchCV
  metrics.py           # Common metrics
examples/
  classification_demo.py
  regression_demo.py
  clustering_pca_demo.py
  nn_demo.py
  gboost_demo.py
  clustering_adv_demo.py
README.md
LICENSE
requirements.txt
```

## Notes
- Everything is implemented with **NumPy only** for clarity. Algorithms are intentionally concise and may not be fully optimized for production scale.
- The simplified **RBF-SVM** is approximate; for rigorous SVMs use libraries like scikit-learn or LIBSVM.

## License
MIT — see [LICENSE](LICENSE).