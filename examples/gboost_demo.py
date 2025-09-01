import numpy as np
from ml_scratch import GradientBoostingRegressor, GradientBoostingClassifier, train_test_split, accuracy_score, mean_squared_error

rng = np.random.default_rng(0)
# synthetic classification
Xc = rng.normal(size=(400, 2))
yc = (Xc[:,0]*Xc[:,1] + rng.normal(scale=0.3, size=400) > 0).astype(int)

Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.25, random_state=1)
gbc = GradientBoostingClassifier(n_estimators=80, learning_rate=0.1, max_depth=2).fit(Xc_tr, yc_tr)
print("GBC acc:", accuracy_score(yc_te, gbc.predict(Xc_te)))

# synthetic regression
X = rng.uniform(-3, 3, size=(500, 1))
y = np.sin(X[:,0]) + 0.3*np.cos(3*X[:,0]) + rng.normal(scale=0.1, size=500)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=2)
gbr = GradientBoostingRegressor(n_estimators=120, learning_rate=0.1, max_depth=2).fit(X_tr, y_tr)
yp = gbr.predict(X_te)
print("GBR MSE:", mean_squared_error(y_te, yp))