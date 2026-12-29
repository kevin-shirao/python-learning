import pandas as pd

patients = [
    {"name": "Alice", "bp": 155, "glucose": 130, "creatinine": 0.9},
    {"name": "Brian", "bp": 120, "glucose": 118, "creatinine": 1.5},
    {"name": "Carol", "bp": 148, "glucose": 142, "creatinine": 1.0},
    {"name": "David", "bp": 130, "glucose": 110, "creatinine": 0.8},
    {"name": "Eve", "bp": 160, "glucose": 98, "creatinine": 1.1},
    {"name": "Frank", "bp": 125, "glucose": 115, "creatinine": 0.7},
]

df = pd.DataFrame(patients)

hypertension = df[df["bp"] > 140]
diabetes = df[df["glucose"] > 126]
kidney = df[df["creatinine"] > 1.2]

print(f"Hypertension risk: {len(hypertension)}")
print(f"Diabetes risk: {len(diabetes)}")
print(f"Kidney risk: {len(kidney)}")