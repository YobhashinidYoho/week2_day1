# Week 2 Day 1 - Task 2 : Cross - validation and Data leakage
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

data = load_breast_cancer()
X = data.data
y = data.target

# 1. 5 fold cross validation
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter = 1000))
scores = cross_val_score(model, X, y, cv = 5)

print("CV scores :", np.round(scores, 2))
print(f"Mean : {scores.mean():.4f} | Std : {scores.std():.4f}")

# 2. data leakage
print()
print("Leakage demo (single split, 80/20):")

# WRONG way : scale the whole dataset first, then split
X_scaled_all = StandardScaler().fit_transform(X)
Xtr, Xte, ytr, yte = train_test_split(X_scaled_all, y, test_size = 0.2, random_state =42)
wrong_model = LogisticRegression(max_iter = 1000).fit(Xtr, ytr)
wrong_score = wrong_model.score(Xte, yte)

# RIGHT way : split first, fit scaler on train only, then transform test
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size = 0.2, random_state = 42)
scaler = StandardScaler()
Xtr_scaled = scaler.fit_transform(Xtr)

Xte_scaled = scaler.transform(Xte)
right_model = LogisticRegression(max_iter = 1000).fit(Xtr_scaled, ytr)
right_score = right_model.score(Xte_scaled, yte)

print(f" Scaled BEFORE split (leakage) : {wrong_score:.4f}")
print(f" Scaled AFTER split (correct) : {right_score:.4f}")

leaky_cv = cross_val_score(LogisticRegression(max_iter = 1000), X_scaled_all, y, cv = 5)
print()
print("Leakage demo (5-fold CV):")
print(f" Scaled BEFORE CV (leakage) : mean {leaky_cv.mean():.4f}")
print(f" Scaled inside pipeline (correct) : mean {scores.mean():.4f}")

print()
print("Why this is leakage?")
print("1. Scaling the whole dataset uses the mean and standard deviation of all rows, including test rows.")
print("2. Because of that, information from the test data indirectly leaks into the training process.")
print("3. Here the scores are close / the same, but with steps like feature selection or missing-value imputation, leakage can give an unrealistically high score. So always split first.")

# 3. supervised or unsupervised
print()
print("Supervised or Unsupervised:")
tasks = {
    "Spam detection" : "Supervised (emails have spam / not spam labels)",
    "Customer segmentation" : "Unsupervised (no labels, we find groups)",
    "House price prediction" : "Supervised (price is the label we predict)",
    "Anomaly detection" : "Unsupervised (we find rows that look different, usually no labels)"
}
for task, answer in tasks.items():
    print(f" {task} : {answer}")

# 4. ML workflow
print()
print("ML workflow :")
steps = [
    "Collect : get the data from files, databases or APIs.",
    "Clean : fix missing values duplicates and wrong types.",
    "Split : keep train, validation and test parts. Test is touched only at the end.",
    "Train : fit the model on the train data.",
    "Evaluate : check the score on validation (or CV) and then once on test."
    "Improve : tune settings, add better features, try other models."
    "Deploy : put the model in an app or API and keep watching it."
]
for number, step in enumerate(steps, start = 1):
    print(f" {number}.{step}")