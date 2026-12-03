# week 2 day 2 secondhalf task 2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# 1. binary logistic regression
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size = 0.2, random_state = 42)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter = 1000))
model.fit(X_train, y_train)
print("Accuracy :", round(model.score(X_test, y_test), 4))

# 2. predict_proba vs predict (first 5 test rows)
proba = model.predict_proba(X_test)[:,1]
pred = model.predict(X_test)

table = pd.DataFrame({
    "P(malignant)" : np.round(1 - proba[:5], 3),
    "P(benign)" : np.round(proba[:5], 3),
    "predict" : pred[:5],
    "actual" : y_test[:5]
})
print()
print(table.to_string(index = False))

# 3. threshold 0.5 -> 0.3
pred_03 = (proba >= 0.3).astype(int)
print()
print("Class 1 predictions as 0.5:", pred.sum())
print("Class 1 predictions at 0.3:", pred_03.sum())
print("Rows that changed :", (pred != pred_03).sum())

# 4. multi-class logistic regression on iris
iris = load_iris()
Xi_train, Xi_test, yi_train, yi_test = train_test_split(iris.data, iris.target, test_size = 0.2, random_state = 42)

iris_model = LogisticRegression(max_iter = 1000).fit(Xi_train, yi_train)
iris_proba = iris_model.predict_proba(Xi_test[:3])

print()
print("Iris probability table (3 flowers):")
print(pd.DataFrame(np.round(iris_proba, 3), columns = iris.target_names))
print("Predicted :", list(iris.target_names[iris_model.predict(Xi_test[:3])]))

# 5. why probabilities are better
print()
print("Why probabilities are more useful than a class label?")
print("1. A label only says yes or no, but a probability also says how sure the model is.")
print("2. With probabilities I can change the threshold, for example lower it when missing a case is costly.")
print("3. I can also sort cases by risk and check the most uncertain ones first.")


### BONUS CHALLENGE : 2 positive predictions vs threshold
thresholds = np.arange(0.1, 1.0, 0.1)
counts = [(proba >= t).sum() for t in thresholds]

plt.plot(thresholds, counts, marker = "o")
plt.title("Threshold vs Number of Positive Predictions")
plt.xlabel("Threshold")
plt.ylabel("Positive predictions")
plt.savefig("threshold_vs_positives.png")
plt.close()