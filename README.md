# Employee Attrition Analysis and Prediction

## Project Overview
An HR analytics and machine-learning project that analyzes employee attrition patterns and builds a predictive model to estimate whether an employee may leave an organization.

## Tools and Technologies
 Microsoft Excel : Data cleaning and exploratory analysis
 Power BI : Interactive HR analytics dashboard
 Python : Data preprocessing and analysis
 Pandas and NumPy : Data manipulation
 Scikit-learn : Logistic Regression model
 Matplotlib and Seaborn : Data visualization
 Streamlit : Interactive prediction application

## Project Workflow
1. Cleaned and explored the IBM HR Analytics employee dataset.
2. Calculated employee attrition and retention metrics.
3. Created a Power BI dashboard to analyze attrition by department, overtime, age group and job satisfaction.
4. Encoded categorical variables and prepared features for machine learning.
5. Trained and evaluated a Logistic Regression model.
6. Saved the trained model and developed a Streamlit application for interactive predictions.

## Model Evaluation
 Algorithm: Logistic Regression
 Dataset: 1,470 employee records
 Training records: 1,176
 Testing records: 294
 Accuracy: 75.17%
 Recall for employees who left: 62%

## Key Findings
 Overall employee attrition rate: 16.12%.
 Employees working overtime showed a higher attrition rate in the analyzed dataset.
 Employees under 25 had the highest attrition rate among the age groups analyzed.

## Project Structure
 "dataset/" : Original dataset
 "excel_analysis/" : Excel analysis
 "powerbi_dashboard/" : Power BI dashboard
 "python_prediction/" : Python model and Streamlit application
 "screenshots/" : Project screenshots

## Limitations
The model is an educational prototype, not a production HR decision system. Its predictions are estimates and should not be used as the sole basis for employment decisions.

## Dataset
IBM HR Analytics Employee Attrition dataset, sourced from Kaggle.