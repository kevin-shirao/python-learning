import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Step 1: Load data and prepare features
data = {
    'hours': [2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
    'score': [45, 55, 60, 70, 72, 80, 85, 88, 92, 95]
}
df = pd.DataFrame(data)

X = df[['hours']]
y = df['score']

print(f"Features shape: {X.shape}")
print(f"Labels shape: {y.shape}")

# Step 2: Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining rows: {X_train.shape[0]}")
print(f"Test rows: {X_test.shape[0]}")

# Step 3: Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 4: Evaluate
score = model.score(X_test, y_test)
print(f"\nModel R2 score: {score:.3f}")
print("(1.0 = perfect, 0 = no better than guessing the mean)")