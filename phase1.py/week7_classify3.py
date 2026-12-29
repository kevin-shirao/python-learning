import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X = np.array([
    [6, 4, 40], [7, 6, 55], [8, 8, 65], [5, 3, 35], [9, 7, 75], [7.5, 5, 50], [6.5, 6, 48], [8.5, 8, 70],
    [5.5, 4, 38], [9.5, 9, 80], [6.2, 5, 45], [7.8, 7, 60], [8.2, 8, 68], [5.8, 4, 42], [9.2, 8, 72],
    [7.1, 6, 55], [6.8, 5, 52], [8.8, 9, 78], [5.2, 3, 40], [9.8, 9, 82], [6.5, 6, 50], [7.3, 7, 62],
    [8.6, 8, 70], [5.6, 4, 44], [9.4, 8, 74], [7.9, 7, 58], [6.1, 5, 48], [8.1, 8, 66]
])
steps = np.array([
    4000, 6500, 8000, 3000, 9200, 6100, 5600, 8800, 3500, 10400,
    4600, 7100, 8300, 3900, 9300, 6300, 5900, 9000, 3300, 10600,
    5700, 6900, 8700, 3700, 9500, 7300, 4900, 8200
])
y = (steps >= 10000).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
clf = RandomForestClassifier(n_estimators=10, random_state=42)
clf.fit(X_train, y_train)
print(f"Classification accuracy with 3 features: {clf.score(X_test, y_test):.0%}")

new_days = pd.DataFrame([
    [8.0, 8, 65],
    [6.0, 5, 45],
    [9.0, 9, 80],
], columns=['sleep_hours', 'water_intake', 'bench_press'])

preds = clf.predict(new_days)
labels = {1: "Goal hit", 0: "Below goal"}
print("\nPredictions for new days:")
for inputs, pred in zip(new_days.values, preds):
    print(f" Sleep={inputs[0]}h, Water={int(inputs[1])}g, Bench={int(inputs[2])}kg => {labels[pred]}")