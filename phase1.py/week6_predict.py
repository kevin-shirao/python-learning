import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# 1. Dataset: sleep, water -> steps
data = {
    'sleep_hours': [6, 7, 8, 5, 9, 7.5, 6.5, 8.5, 5.5, 9.5],
    'water_intake': [4, 6, 8, 3, 7, 5, 6, 8, 4, 9],
    'steps': [4000, 6500, 8000, 3000, 9000, 6000, 5500, 8500, 3500, 9500]
}
df = pd.DataFrame(data)

X = df[['sleep_hours', 'water_intake']]
y = df['steps']

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

# 2. Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nX_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")

# 3. Train
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Predict for new days not in the training data
new_days = pd.DataFrame([
    [8.0, 8],
    [6.0, 5],
    [9.0, 9],
    [7.5, 7],
], columns=['sleep_hours', 'water_intake'])


predictions = model.predict(new_days)
print("Predictions for new days:")
for i, (inputs, pred) in enumerate(zip(new_days.values, predictions)):
    sleep, water = inputs
    print(f" Sleep={sleep}h, Water={water}g => predicted steps: {pred:,.0f}")