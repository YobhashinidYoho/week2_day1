# Week 2 Day 1 secondhalf task 1
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error

data = load_diabetes()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size = 0.2, random_state = 42)

models = {"Linear" : LinearRegression(), "Ridge" : Ridge(alpha = 1.0), "Lasso" : Lasso(alpha = 0.1)}
rows = []
coefs = pd.DataFrame(index = data.feature_names)

for name, model in models.items():
    model.fit(X_train, y_train)
    rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))
    zeros = int((model.coef_ == 0).sum())
    rows.append([name, round(rmse, 2), zeros])
    coefs[name] = model.coef_

print("5 largest linear coefficients:")
print(coefs["Linear"].abs().nlargest(5).index.map(lambda f: f"{f}:{coefs.loc[f, 'Linear']:.1f}").to_list())
print("\nCoefficients :")
print(coefs.round(1))
print("\nModel | Test RMSE | Zero coefficients")
print(pd.DataFrame(rows, columns = ["Model", "Test RMSE", "Zero coefficients"]).to_string(index = False))