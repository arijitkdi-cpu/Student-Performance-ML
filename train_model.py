import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv('data/student_performance.csv')
os.makedirs('images', exist_ok=True)

# 2. Preprocessing: Convert categorical 'Extracurricular' ('Yes'/'No') into binary (1/0)
df_encoded = pd.get_dummies(df, columns=['Extracurricular'], drop_first=True)

# Separate Features (X) and Target (y)
X = df_encoded.drop('Final_Score', axis=1)
y = df_encoded['Final_Score']

# 3. Train-Test Split (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Initialize and train two models
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)
}

print("--- Model Evaluation on Unseen Test Set (20% of data) ---")
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)               # Learn patterns from training data
    y_pred = model.predict(X_test)            # Predict on unseen test data
    predictions[name] = y_pred

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"\n{name}:")
    print(f"  MAE  (Avg Error):       {mae:.2f} points")
    print(f"  RMSE (Penalized Error): {rmse:.2f} points")
    print(f"  R²   (Variance Explained): {r2:.4f} ({r2*100:.1f}%)")

# 5. Inspect what Linear Regression actually learned (Coefficients vs True Formula)
lr_model = models['Linear Regression']
coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Learned_Weight': lr_model.coef_.round(3)
})
print("\n--- Linear Regression Learned Weights ---")
print(coef_df)
print(f"Learned Intercept (b): {lr_model.intercept_:.2f}")

# 6. Visualize Actual vs. Predicted Scores (Linear Regression)
plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions['Linear Regression'], alpha=0.6, color='#2563eb', label='Predicted vs Actual')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction Line')
plt.xlabel('Actual Final Exam Score', fontweight='bold')
plt.ylabel('Predicted Final Exam Score', fontweight='bold')
plt.title('Actual vs. Predicted Exam Scores (Linear Regression)', fontweight='bold')
plt.legend()
plt.tight_layout()
plt.savefig('images/model_predictions.png', dpi=300)
plt.show()
