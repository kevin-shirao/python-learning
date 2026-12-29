import warnings
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

X = np.array([
    [7.5, 7, 80], [8, 8, 82], [9, 9, 85], [6, 5, 70], [8.5, 8, 80], [7, 6, 75], [9.5, 9, 87], [6.5, 6, 72],
    [8.2, 8, 82], [7.8, 7, 78], [9.2, 9, 86], [6.8, 6, 74], [8.8, 9, 84], [7.2, 7, 77], [9.8, 9, 88], [6.2, 5, 71],
    [8.6, 8, 83], [7.6, 7, 79], [9.4, 9, 86], [6.4, 6, 73], [8.4, 8, 81], [7.4, 7, 76], [9.6, 9, 87], [6.6, 6, 72],
    [8.9, 9, 85], [7.1, 7, 77], [9.1, 9, 86], [6.9, 6, 74]
])
y = np.array([1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

clf = RandomForestClassifier(n_estimators=20, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix:")
print(f"                Predicted Below  Predicted Hit")
print(f"Actual Below    {cm[0][0]:14}  {cm[0][1]:14}")
print(f"Actual Hit      {cm[1][0]:14}  {cm[1][1]:14}")
print()
print(f"True Negatives  (correct 'Below'): {cm[0][0]}")
print(f"False Positives (wrong 'Hit'):     {cm[0][1]}")
print(f"False Negatives (missed 'Hit'):    {cm[1][0]}")
print(f"True Positives  (correct 'Hit'):   {cm[1][1]}")