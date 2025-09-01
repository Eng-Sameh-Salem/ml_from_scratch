import numpy as np
from ml_scratch import train_test_split
from ml_scratch import LinearRegression, KNNRegressor, DecisionTreeRegressor, RandomForestRegressor
from ml_scratch import mean_squared_error, r2_score

rng = np.random.default_rng(2)
X = rng.uniform(-3, 3, size=(400, 1))
y = 0.5*X[:,0]**3 - X[:,0] + rng.normal(scale=2.0, size=400)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

models = [
    ("LinearReg", LinearRegression(lr=0.05, n_iter=5000)),
    ("KNNReg", KNNRegressor(n_neighbors=7)),
    ("TreeReg", DecisionTreeRegressor(max_depth=5)),
    ("RFReg", RandomForestRegressor(n_estimators=20, max_depth=6))
]

for name, m in models:
    m.fit(X_train, y_train)
    yp = m.predict(X_test)
    print(f"{name:>10} | MSE={mean_squared_error(y_test, yp):.3f} R2={r2_score(y_test, yp):.3f}")