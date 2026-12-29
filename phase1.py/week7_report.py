import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# X ni [sleep, water, bench]
X = np.array([
    [6, 4, 40], [7, 6, 55], [8, 8, 65], [5, 3, 35], [9, 7, 75], [7.5, 5, 50], [6.5, 6, 48], [8.5, 8, 70],
    [5.5, 4, 38], [9.5, 9, 80], [6.2, 5, 45], [7.8, 7, 60], [8.2, 8, 68], [5.8, 4, 42], [9.2, 8, 72],
    [7.1, 6, 55], [6.8, 5, 52], [8.8, 9, 78], [5.2, 3, 40], [9.8, 9, 82], [6.5, 6, 50], [7.3, 7, 62],
    [8.6, 8, 70], [5.6, 4, 44], [9.4, 8, 74], [7.9, 7, 58], [6.1, 5, 48], [8.1, 8, 66]
])
steps = np.array([
    9200, 10500, 8800, 11000, 7600, 9400, 10200, 8900, 10800, 9100,
    11200, 7900, 10000, 9700, 9500, 10300, 8600, 11500, 8200, 9800,
    10600, 9000, 10100, 8400, 10900, 7500, 9600, 10400
])
y = (steps >= 10000).astype(int)

print(f"y distribution: {pd.Series(y).value_counts().to_dict()}")
print("1 = Hit 10k, 0 = Below 10k")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

clf = RandomForestClassifier(n_estimators=20, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=["Below 10k", "Hit 10k"]))

print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))
print("Rows = kweli, Columns = model ilitabiri")