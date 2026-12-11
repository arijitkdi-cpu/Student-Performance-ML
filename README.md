# Student-Performance-ML
End-to-end Data Science project: Feature engineering, Exploratory Data Analysis, and Machine Learning score prediction using Python, Pandas, NumPy, and Scikit-Learn.
# Student Performance Analysis & Exam Score Prediction

## Overview
An end-to-end Data Science project exploring the behavioral and academic factors that drive student exam performance, followed by predictive modeling using **Linear Regression** and **Random Forest** algorithms.

## Project Files
- `student_score.py` — Generates and validates a structured dataset (`n = 500` students) with realistic variance and exports `student_performance.csv`.
- `eda.py` — Computes Pearson correlation matrices and generates a 4-panel visual dashboard (`eda_dashboard.png`).
- `train_model.py` — Applies one-hot encoding, executes an 80/20 train-test split, trains and evaluates regression models, and plots actual vs. predicted performance (`model_predictions.png`).
- `student_performance.csv` — Generated dataset containing study hours, attendance, previous exam scores, sleep hours, extracurricular participation, and final scores.

## Exploratory Data Analysis
![EDA Dashboard](eda_dashboard.png)

### Key Analytical Insights
- **Primary Drivers:** `Study_Hours` and `Previous_Score` show the strongest positive linear correlation with final exam outcomes.
- **Engagement & Distribution:** Exam scores follow a near-normal distribution, with clear upward linear scaling alongside daily study hours.

## Machine Learning Modeling & Evaluation
Models were trained on 80% of the dataset and evaluated on the unseen 20% test set using **MAE**, **RMSE**, and **$R^2$**:
- **Linear Regression** successfully recovered the underlying feature weights from noisy observations, outperforming tree-based ensembles on additive linear relationships.
- **Random Forest Regressor** served as a non-linear benchmark to check for interaction effects.

![Actual vs Predicted](model_predictions.png)

## Technologies Used
- **Language:** Python 3
- **Data Wrangling & Math:** `Pandas`, `NumPy`
- **Visualization:** `Matplotlib`, `Seaborn`
- **Machine Learning:** `Scikit-Learn`

## How to Run Locally
```bash
git clone [https://github.com/arijitkdi-cpu/Student-Performance-ML.git](https://github.com/arijitkdi-cpu/Student-Performance-ML.git)
cd Student-Performance-ML
pip install numpy pandas matplotlib seaborn scikit-learn
python student_score.py
python eda.py
python train_model.py
