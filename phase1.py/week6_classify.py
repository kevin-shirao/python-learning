import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 1. Dataset
data = {
    'sleep_hours': [6, 7, 8, 5, 9, 7.5, 6.5, 8.5, 5.5, 9.5],
    'water_intake': [4, 6, 8, 3, 7, 5, 6, 8, 4, 9],
    'steps': [4000, 6500, 8000, 3000, 9000, 6000, 5500, 8500, 3500, 9500]
}
df = pd.DataFrame(data)

X = df[['sleep_hours', 'water_intake']]
y = (df['steps'] >= 10000).astype(int)

print(f"X shape: {X.shape}")
print(f"y distribution: {y.value_counts().to_dict()}")
print("\n1 = Goal hit (>=10000 steps)")
print("0 = Below goal")

# 2. Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 3. Train
clf = RandomForestClassifier(n_estimators=10, random_state=42)
clf.fit(X_train, y_train)

# 4. Evaluate
accuracy = clf.score(X_test, y_test)
print(f"\nClassification accuracy: {accuracy:.0%}")

# 5. Predict new days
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