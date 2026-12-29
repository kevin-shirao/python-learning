import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# X ni [sleep, water]
X = np.array([
    [6, 4], [7, 6], [8, 8], [5, 3], [9, 7], [7.5, 5], [6.5, 6], [8.5, 8],
    [5.5, 4], [9.5, 9], [6.2, 5], [7.8, 7], [8.2, 8], [5.8, 4], [9.2, 8],
    [7.1, 6], [6.8, 5], [8.8, 9], [5.2, 3], [9.8, 9], [6.5, 6], [7.3, 7],
    [8.6, 8], [5.6, 4], [9.4, 8], [7.9, 7], [6.1, 5], [8.1, 8]
])

# Kwanza steps, halafu tunabadilisha kuwa 1 / 0
steps = np.array([
    4000, 6500, 8000, 3000, 9200, 6100, 5600, 8800, 3500, 10400,
    4600, 7100, 8300, 3900, 9300, 6300, 5900, 9000, 3300, 10600,
    5700, 6900, 8700, 3700, 9500, 7300, 4900, 8200
])
y = (steps >= 10000).astype(int)

print(f"y distribution: {pd.Series(y).value_counts().to_dict()}")
print("1 = Goal hit, 0 = Below goal")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

clf = RandomForestClassifier(n_estimators=10, random_state=42)
clf.fit(X_train, y_train)

accuracy = clf.score(X_test, y_test)
print(f"\nClassification accuracy: {accuracy:.0%}")

# Predict new days
new_days = pd.DataFrame([
    [8.0, 8],
    [6.0, 5],
    [9.0, 9],
], columns=['sleep_hours', 'water_intake'])

preds = clf.predict(new_days)
labels = {1: "Goal hit", 0: "Below goal"}

print("\nPredictions for new days:")
for inputs, pred in zip(new_days.values, preds):
    print(f" Sleep={inputs[0]}h, Water={int(inputs[1])}g => {labels[pred]}")