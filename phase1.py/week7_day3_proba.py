import warnings
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X = np.array([
    [7.5, 7, 80], [8.2, 8, 83], [6.8, 5, 78], [9.0, 9, 87], [7.0, 6, 80],
    [8.5, 8, 85], [6.5, 5, 77], [7.8, 7, 82], [8.0, 8, 84], [7.2, 6, 81],
    [8.8, 9, 86], [6.9, 6, 79], [7.4, 7, 81], [8.3, 8, 84], [7.6, 7, 82],
    [6.7, 5, 78], [8.1, 8, 83], [7.3, 6, 80], [8.6, 9, 85], [7.1, 7, 81]
])
steps = np.array([9800, 10200, 8200, 11500, 8900, 10800, 7600, 9500, 10100, 8700,
                  11200, 8400, 9300, 10400, 9600, 7900, 10050, 8800, 11000, 9100])
y = (steps >= 10000).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
clf = RandomForestClassifier(n_estimators=20, random_state=42)
clf.fit(X_train, y_train)

new_days = np.array([[8.0, 8, 84], [6.0, 5, 78], [9.0, 9, 87], [7.0, 7, 82]])
probas = clf.predict_proba(new_days)

print("Prediction with confidence:")
for inputs, proba in zip(new_days, probas):
    prob_hit = proba[1]  # probability of class 1 (hit goal)
    label = "Goal hit" if prob_hit > 0.5 else "Below goal"
    confidence = max(proba) * 100
    print(f"  sleep={inputs[0]}h water={int(inputs[1])} bench={int(inputs[2])}kg")
    print(f"    => {label}  (confidence: {confidence:.0f}%)")