import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

data = {
    'sleep_hours': [6, 7, 8, 5, 9, 7.5, 6.5, 8.5, 5.5, 9.5],
    'water_intake': [4, 6, 8, 3, 7, 5, 6, 8, 4, 9],
    'bench_press': [40, 55, 65, 35, 75, 50, 48, 70, 38, 80],
    'steps': [4000, 6500, 8000, 3000, 9000, 6000, 5500, 8500, 3500, 9500]
}
df = pd.DataFrame(data)

X = df[['sleep_hours', 'water_intake', 'bench_press']]
y = (df['steps'] >= 10000).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

clf = RandomForestClassifier(n_estimators=10, random_state=42)
clf.fit(X_train, y_train)

print(f"Classification accuracy: {clf.score(X_test, y_test):.0%}")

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