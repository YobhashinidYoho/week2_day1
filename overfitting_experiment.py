# Week 2 Day 1 - Task 1 : Splits and the Overfitting Experiment
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# 1. load the data
data = load_breast_cancer()
X = data.data
y = data.target

print("Shape :", X.shape)
print("Class balance :")
for number, name in enumerate(data.target_names):
    count = (y == number).sum()
    print(f" {name} : {count} ({count / len(y) * 100:.1f}%)")

# 2. split 60 / 20 / 20
# first split :
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

# second split :
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size = 0.25, random_state = 42)

print("Train :", len(X_train), "| Validation :", len(X_val), "| Test :", len(X_test))

# 3. train trees with different depths
depths = [1, 3, 5, 10, None]
train_scores = []
val_scores = []

for depth in depths:
    model = DecisionTreeClassifier(max_depth = depth, random_state = 42)
    model.fit(X_train, y_train)
    train_scores.append(model.score(X_train, y_train))
    val_scores.append(model.score(X_val, y_val))

results = pd.DataFrame({
    "Depth" : [str(d) for d in depths],
    "Train accuracy" : [round(s, 4) for s in train_scores],
    "Validation accuracy" : [round(s, 4) for s in val_scores]
})

print(results.to_string(index = False))
results.to_csv("depth_results.csv", index = False)

# 4. plot depth vs accuracy
labels = results["Depth"]

plt.plot(labels, train_scores, marker = "o", label = "Train accuracy")
plt.plot(labels, val_scores, marker = "o", label = "Validation accuracy")

# overfitting starts after the depth where validation accuracy is highest
best = val_scores.index(max(val_scores))
plt.axvline(best, color = "red", linestyle = "--", label = "Overfitting begins after this depth")

plt.title("Tree Depth vs Accuracy")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.legend(loc = "center right")
plt.savefig("depth_vs_accuracy.png")
plt.close()

print("Best validation accuracy at depth :", labels[best])
print("Overfitting begins after depth", labels[best], "-train accuracy keeps going up but validation accuracy does not improve.")

# 5. why a seperate test set
print()
print("Why a seperate test set is needed:")
print("1. The validation set is used to choose settings like max_depth, so it already influenced the model.")
print("2. The test set is never used for training or choosing, so its score shows how the model works on new data.")
print("3. If I used the validation score as the final result, it would look better than the real performance.")