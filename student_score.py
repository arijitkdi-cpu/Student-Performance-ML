import os

import numpy as np
import pandas as pd

# Set a random seed so your results are reproducible every time you run the script
np.random.seed(42)
n = 500  # Number of students

# 1. Generate realistic input features (X)
study_hours = np.round(np.random.normal(5.5, 2.0, n).clip(1, 12), 1)
attendance = np.round(np.random.normal(82, 10, n).clip(50, 100), 1)
previous_score = np.round(np.random.normal(68, 14, n).clip(30, 98), 1)
sleep_hours = np.round(np.random.normal(6.8, 1.2, n).clip(4, 10), 1)
extracurricular = np.random.choice(['Yes', 'No'], size=n, p=[0.45, 0.55])

# 2. Simulate the target variable (y) using a linear relationship + random real-world noise
noise = np.random.normal(0, 4.5, n)
final_score = (
    12
    + 3.2 * study_hours
    + 0.25 * attendance
    + 0.42 * previous_score
    + 1.1 * sleep_hours
    + np.where(extracurricular == 'Yes', 1.8, 0)
    + noise
).clip(0, 100).round(1)

# 3. Combine into a Pandas DataFrame and save to CSV
df = pd.DataFrame({
    'Study_Hours': study_hours,
    'Attendance_Pct': attendance,
    'Previous_Score': previous_score,
    'Sleep_Hours': sleep_hours,
    'Extracurricular': extracurricular,
    'Final_Score': final_score
})


os.makedirs('data', exist_ok=True)
df.to_csv('data/student_performance.csv', index=False)

# 4. Inspect the dataset
print("--- First 5 Rows ---")
print(df.head())

print("\n--- Data Types & Missing Values ---")
print(df.info())

print("\n--- Statistical Summary ---")
print(df.describe().round(2))