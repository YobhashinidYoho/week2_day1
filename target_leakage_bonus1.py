# Week 2 - Bonus Challenge 1
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

np.random.seed(42)
n = 500
df = pd.DataFrame({"bill" : np.random.randint(200, 1000, n), "complaints": np.random.randint(0, 6, n)})
df["churn"] = (np.random.rand(n) < 0.15 + df["complaints"] * 0.1).astype(int)
df["cancelled_date"] = df["churn"]

def score(cols):
    X_tr, X_te, y_tr, y_te = train_test_split(df[cols], df["churn"], test_size = 0.2, random_state = 42)
    return DecisionTreeClassifier(max_depth = 3, random_state = 42).fit(X_tr, y_tr).score(X_te, y_te)

print("With cancelled_date :", score(["bill", "complaints", "cancelled_date"]))
print("Without cancellled_date :", score(["bill", "complaints"]))