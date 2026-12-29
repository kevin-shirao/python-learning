import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# X ni [feed_kg, deaths]
X = np.array([
    [18, 0], [20, 0], [19, 1], [16, 2], [21, 0], [17, 1], [19, 0], [15, 3],
    [20, 0], [18, 1], [19, 0], [16, 2], [20, 0], [18, 1], [21, 0], [17, 1],
    [19, 0], [15, 2], [20, 0], [18, 1]
])
# y: 1 = Hit 300 eggs, 0 = Below target
y = np.array([1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1])

print(f"X shape: {X.shape}")
print(f"y distribution: {pd.Series(y).value_counts().to_dict()}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

clf = RandomForestClassifier(n_estimators=10, random_state=42)
clf.fit(X_train, y_train)

accuracy = clf.score(X_test, y_test)
print(f"Model accuracy: {accuracy:.0%}")

# Predict for new weeks
new_weeks = pd.DataFrame([
    [19.0, 0],
    [17.0, 3],
    [18.5, 1],
], columns=['feed_kg', 'deaths'])

preds = clf.predict(new_weeks)
labels = {1: "Hit 300 eggs", 0: "Below target"}

print("\nPredictions:")
for inputs, pred in zip(new_weeks.values, preds):
    print(f" Feed={inputs[0]}kg  Deaths={int(inputs[1])} => {labels[pred]}")