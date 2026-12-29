import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 1. Dataset: Chicken farm
data = {
    'feed_kg': [18, 20, 19, 16, 21, 17, 19, 15, 20, 18],
    'deaths': [0, 0, 1, 2, 0, 1, 0, 3, 0, 1],
    'eggs': [320, 340, 310, 280, 350, 300, 330, 260, 345, 315]
}
df = pd.DataFrame(data)

X = df[['feed_kg', 'deaths']]
y = (df['eggs'] >= 300).astype(int)

print(f"X shape: {X.shape}")
print(f"y distribution: {y.value_counts().to_dict()}")
print("\n1 = Hit 300 eggs")
print("0 = Below target")

# 2. Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 3. Train
clf = RandomForestClassifier(n_estimators=10, random_state=42)
clf.fit(X_train, y_train)

# 4. Evaluate
accuracy = clf.score(X_test, y_test)
print(f"Model accuracy: {accuracy:.0%}")

# 5. Predict for new weeks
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