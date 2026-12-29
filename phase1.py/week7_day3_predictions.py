import warnings
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X = np.array([
    [7.5, 7, 80], [8.0, 8, 82], [7.0, 6, 79], [8.5, 9, 85], [6.5, 5, 77],
    [7.2, 7, 81], [8.2, 8, 83], [7.8, 7, 82], [6.8, 6, 78], [7.4, 7, 80],
    [8.8, 9, 86], [9.0, 8, 87], [7.1, 6, 79], [7.6, 7, 81], [6.9, 6, 78],
    [7.9, 8, 83], [8.4, 8, 84], [6.7, 5, 77], [7.3, 7, 81], [7.0, 6, 79],
    [8.6, 9, 85], [6.6, 5, 76], [7.7, 7, 82], [7.2, 6, 80], [8.1, 8, 83]
])

steps = np.array([9200, 10500, 8800, 11200, 7600, 9800, 10100, 8900, 8200, 9600,
                  10800, 11500, 8400, 9300, 8700, 9900, 10400, 8100, 9700, 8600,
                  10900, 8000, 9500, 8900, 10200])

y = (steps >= 9000).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

clf = RandomForestClassifier(n_estimators=20, random_state=42)
clf.fit(X_train, y_train)

# Single prediction - note the double brackets
single_day = np.array([[8.0, 8, 84]])
pred = clf.predict(single_day)[0]
label = "Goal hit" if pred == 1 else "Below goal"
print(f"Single prediction: {label}")

# Batch predictions
new_days = np.array([
    [8.0, 8, 84],  # good sleep, good hydration
    [6.0, 5, 78],  # poor sleep, low water
    [9.0, 9, 87],  # excellent sleep and hydration
    [7.0, 7, 82],  # average day
    [6.5, 6, 79],  # rough day
])

preds = clf.predict(new_days)
print("\nBatch predictions:")
for inputs, pred in zip(new_days, preds):
    label = "Goal hit" if pred == 1 else "Below goal"
    print(f"  sleep={inputs[0]}h water={int(inputs[1])} bench={int(inputs[2])}kg => {label}")