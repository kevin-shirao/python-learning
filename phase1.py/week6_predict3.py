import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = {
    'sleep_hours': [6, 7, 8, 5, 9, 7.5, 6.5, 8.5, 5.5, 9.5],
    'water_intake': [4, 6, 8, 3, 7, 5, 6, 8, 4, 9],
    'bench_press': [40, 55, 65, 35, 75, 50, 48, 70, 38, 80],
    'steps': [4000, 6500, 8000, 3000, 9000, 6000, 5500, 8500, 3500, 9500]
}
df = pd.DataFrame(data)

X = df[['sleep_hours', 'water_intake', 'bench_press']]
y = df['steps']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print(f"R2 score: {model.score(X_test, y_test):.3f}")

new_days = pd.DataFrame([
    [8.0, 8, 65],
    [6.0, 5, 45],
    [9.0, 9, 80],
], columns=['sleep_hours', 'water_intake', 'bench_press'])

predictions = model.predict(new_days)
print("Predictions for new days:")
for inputs, pred in zip(new_days.values, predictions):
    print(f" Sleep={inputs[0]}h, Water={int(inputs[1])}g, Bench={int(inputs[2])}kg => predicted steps: {pred:,.0f}")