import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the saved dataset
df = pd.read_csv('data/student_performance.csv')
os.makedirs('images', exist_ok=True)

# 2. Check numerical correlations with Final_Score
numeric_df = df.select_dtypes(include=['float64', 'int64'])
corr_matrix = numeric_df.corr()

print("--- Correlation with Final_Score ---")
print(corr_matrix['Final_Score'].sort_values(ascending=False).round(3))

# 3. Create a 2x2 Visual Dashboard
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Correlation Heatmap
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", ax=axes[0, 0])
axes[0, 0].set_title('Feature Correlation Heatmap', fontweight='bold')

# Plot 2: Study Hours vs Final Score (with trendline)
sns.regplot(
    data=df, x='Study_Hours', y='Final_Score',
    scatter_kws={'alpha': 0.5, 'color': '#2563eb'},
    line_kws={'color': '#dc2626'}, ax=axes[0, 1]
)
axes[0, 1].set_title('Study Hours vs. Final Exam Score', fontweight='bold')

# Plot 3: Distribution of Final Scores
sns.histplot(df['Final_Score'], bins=20, kde=True, color='#10b981', ax=axes[1, 0])
axes[1, 0].axvline(df['Final_Score'].mean(), color='#dc2626', linestyle='--', label='Mean')
axes[1, 0].set_title('Distribution of Final Exam Scores', fontweight='bold')
axes[1, 0].legend()

# Plot 4: Extracurricular Impact (Boxplot)
sns.boxplot(
    data=df, x='Extracurricular', y='Final_Score',
    hue='Extracurricular', palette=['#6366f1', '#f59e0b'], legend=False, ax=axes[1, 1]
)
axes[1, 1].set_title('Final Score by Extracurricular Participation', fontweight='bold')

plt.tight_layout()
plt.savefig('images/eda_dashboard.png', dpi=300)
plt.show()