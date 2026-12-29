import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Step 1: Prepare the data
X = np.array([
    [6, 4], [7, 6], [8, 8], [5, 3], [9, 7], [7.5, 5], [6.5, 6], [8.5, 8],
    [5.5, 4], [9.5, 9], [6.2, 5], [7.8, 7], [8.2, 8], [5.8, 4], [9.2, 8],
    [7.1, 6], [6.8, 5], [8.8, 9], [5.2, 3], [9.8, 9], [6.5, 6], [7.3, 7],
    [8.6, 8], [5.6, 4], [9.4, 8], [7.9, 7], [6.1, 5], [8.1, 8]
])
y = np.array([
    4000, 6500, 8000, 3000, 9000, 6000, 5500, 8500, 3500, 9500,
    4500, 7000, 8200, 3800, 9200, 6200, 5800, 8800, 3200, 9800,
    5600, 6800, 8600, 3600, 9400, 7200, 4800, 8100
])

print(f"Features shape: {X.shape}")
print(f"Labels shape:   {y.shape}")

# Step 2: Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining rows: {X_train.shape[0]}")
print(f"Test rows:     {X_test.shape[0]}")

# Step 3: Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 4: Evaluate
score = model.score(X_test, y_test)
print(f"\nModel R2 score: {score:.3f}")
print("(1.0 = perfect, 0 = no better than guessing the mean)")

# Step 5: Predict for new data
new_data = pd.DataFrame([
    [8, 8],
    [6, 5],
    [9, 9],
], columns=['sleep_hours', 'water_intake'])

predictions = model.predict(new_data)
print("\nPredictions for new days:")
for inputs, pred in zip(new_data.values, predictions):
    print(f" Sleep={inputs[0]}h, Water={int(inputs[1])}g => predicted steps: {pred:,.0f}")