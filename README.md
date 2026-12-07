# Hiring Algorithm Bias Audit using AIF360 and SHAP

## Project Overview

This project focuses on identifying and reducing bias in an AI-based hiring algorithm. It examines whether a machine learning model makes fair hiring decisions across different gender groups.

The project uses **AI Fairness 360 (AIF360)** to measure fairness, applies bias mitigation techniques to improve fairness, and uses **SHAP** to explain individual hiring predictions.

## Objectives

- Analyze a hiring dataset to identify possible demographic disparities.
- Measure fairness using Demographic Parity and Equalized Odds.
- Apply Reweighing to reduce bias during model training.
- Apply Equalized Odds Postprocessing to adjust model predictions.
- Use SHAP to understand the factors influencing hiring decisions.
- Compare model performance and fairness before and after bias mitigation.

## Dataset Description

**Dataset file:** `data.csv`

The dataset contains 1,500 records and 11 columns.

| Column | Description |
|---|---|
| Age | Candidate's age |
| Gender | Protected attribute (encoded as 0 and 1) |
| EducationLevel | Candidate's education level |
| ExperienceYears | Years of experience |
| PreviousCompanies | Number of previous companies |
| DistanceFromCompany | Distance from the company |
| InterviewScore | Interview performance score |
| SkillScore | Candidate's skill score |
| PersonalityScore | Personality assessment score |
| RecruitmentStrategy | Recruitment strategy |
| HiringDecision | Final hiring decision (0 = Rejected, 1 = Hired) |

**Note:** The dataset uses 0 and 1 to represent gender groups. Their exact meanings should not be assumed without the dataset documentation.

## Technologies and Libraries Used

- Python
- Google Colab / Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- AI Fairness 360 (AIF360)
- SHAP

## Methodology

### 1. Data Loading and Exploration
- Load the hiring dataset.
- Check missing values and duplicate records.
- Analyze hiring decisions across gender groups.
- Visualize the hiring distribution.

### 2. Model Building
- Separate input features and target variable.
- Keep Gender as a protected attribute for fairness auditing.
- Train a Logistic Regression classification model.
- Evaluate the model using accuracy and a confusion matrix.

### 3. Bias Detection

Use AIF360 to calculate:

- **Demographic Parity:** Checks whether different demographic groups receive positive hiring decisions at similar rates.
- **Equalized Odds:** Checks whether True Positive Rates and False Positive Rates are similar across groups.
- **Disparate Impact:** Compares the positive decision rates of unprivileged and privileged groups.

### 4. Bias Mitigation

Two techniques are applied:

**Reweighing**
- Assigns different weights to training samples.
- Helps reduce bias during model training.

**Equalized Odds Postprocessing**
- Adjusts model predictions using validation data.
- Attempts to reduce differences in error rates between demographic groups.

### 5. Model Explainability using SHAP

SHAP (SHapley Additive exPlanations) is used to:
- Explain individual hiring predictions.
- Identify important features influencing hiring decisions.
- Visualize the overall importance and impact of features.

## Project Workflow

1. Load the dataset.
2. Explore and preprocess the data.
3. Train the Logistic Regression model.
4. Evaluate the original model.
5. Measure fairness using AIF360.
6. Apply Reweighing.
7. Apply Equalized Odds Postprocessing.
8. Compare fairness metrics before and after mitigation.
9. Explain model predictions using SHAP.
10. Draw conclusions.

## Installation

Install the required libraries in Google Colab or Jupyter Notebook:

```python
%pip install -q aif360 shap scikit-learn pandas numpy matplotlib
```

## How to Run the Project

1. Download or clone this repository.
2. Open `Hiring_Algorithm_Bias_Audit_AIF360_SHAP.ipynb` in Google Colab or Jupyter Notebook.
3. Upload the `data.csv` dataset when prompted.
4. Run the notebook cells in sequence.
5. Observe the fairness metrics, graphs, model comparisons, and SHAP explanations.

## Expected Outcomes

- Identification of possible demographic disparities in hiring decisions.
- Fairness measurement using Demographic Parity and Equalized Odds.
- Comparison of the original model with bias-mitigated models.
- Improved understanding of how reweighing and postprocessing affect fairness.
- Explanation of individual hiring predictions using SHAP.

**Important:** Bias mitigation does not guarantee complete fairness. The results depend on the dataset, model, selected fairness definitions, and evaluation metrics.

## Conclusion

This project demonstrates how AI hiring systems can be audited for demographic fairness. By using AIF360, different fairness metrics and bias mitigation techniques can be applied to evaluate and improve the model. SHAP provides additional transparency by explaining the factors behind individual hiring decisions.

The overall goal is to support more transparent, responsible, and fair AI-based recruitment systems.

## Author

**Project:** Hiring Algorithm Bias Audit  
**Domain:** Machine Learning and Responsible AI  
**Tools:** Python, AIF360, SHAP, Scikit-learn
