# Tourism Package Prediction – MLOps Project

## 1. Project Overview

This project implements an end-to-end Machine Learning and MLOps
solution to predict whether a customer is likely to purchase a
Wellness Tourism Package offered by Visit with Us.

The solution covers data validation, data preparation, model
training, hyperparameter tuning, experiment tracking, automated
ML pipelines, and deployment through Streamlit Community Cloud.

## 2. Live Application

**Streamlit Application:**

https://tourism-package-prediction-mlops-rajeev.streamlit.app/

Users can enter customer information and receive:
- Purchase probability
- Predicted purchase outcome
- Classification threshold used by the model

## 3. Technology Stack

- Python 3.13
- Pandas and NumPy
- Scikit-learn
- Random Forest Classifier
- MLflow
- Joblib
- Streamlit
- Git and GitHub
- GitHub Actions
- Google Colab

## 4. Project Architecture

The automated MLOps workflow consists of three sequential jobs:

1. Data Validation
   - Validate dataset availability and structure.
   - Check expected columns and target values.

2. Data Preparation
   - Remove unnecessary columns.
   - Separate features and target.
   - Perform stratified train-test splitting.
   - Save prepared datasets as workflow artifacts.

3. Model Training and Experiment Tracking
   - Load prepared training and testing datasets.
   - Build preprocessing and classification pipelines.
   - Tune Random Forest hyperparameters using
     RandomizedSearchCV and stratified cross-validation.
   - Evaluate model performance.
   - Track experiments using MLflow.
   - Save the trained model and classification threshold.
   - Commit updated model artifacts to GitHub.

## 5. Model Performance

The selected model is a tuned Random Forest classifier.

Test dataset evaluation using a classification threshold of 0.40:

| Metric | Score |
|---|---:|
| Accuracy | 92.25% |
| Precision | 78.11% |
| Recall | 83.02% |
| F1 Score | 80.49% |
| ROC-AUC | 97.31% |

The classification threshold of 0.40 was selected using
out-of-fold threshold analysis to improve purchaser identification.

## 6. Repository Structure

```text
Tourism-Package-Prediction-MLOps/
|
|-- .github/
|   |-- workflows/
|       |-- pipeline.yml
|
|-- data/
|   |-- tourism.csv
|
|-- models/
|   |-- best_model.joblib
|   |-- threshold.json
|
|-- notebooks/
|   |-- Module10_Tourism_Package_Prediction_Project_By_Rajeev_Ranjan_Feb_26B.ipynb
|
|-- screenshots/
|
|-- src/
|   |-- data_validation.py
|   |-- data_preparation.py
|   |-- model_training.py
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
```

## 7. GitHub Actions – MLOps Automation

The GitHub Actions workflow is defined in:

`.github/workflows/pipeline.yml`

The pipeline supports:
- Automatic execution on pushes to the main branch.
- Manual execution through workflow_dispatch.
- Sequential execution of validation, preparation,
  and model training jobs.
- Dataset transfer between jobs using workflow artifacts.
- Automatic model artifact updates in the GitHub repository.

Repository:

https://github.com/ai-rajeev-ranjan/Tourism-Package-Prediction-MLOps

## 8. Streamlit Deployment

The application is deployed using Streamlit Community Cloud.

Live URL:

https://tourism-package-prediction-mlops-rajeev.streamlit.app/

The application loads the committed trained model and
classification threshold to generate predictions.

## 9. Screenshots and Evaluation Evidence

The `screenshots/` directory contains evidence of:

- Streamlit application interface
- Prediction output
- Successful GitHub Actions workflow
- GitHub repository structure
- Initial Streamlit deployment process

## 10. Run Locally

Clone the repository:

```bash
git clone https://github.com/ai-rajeev-ranjan/Tourism-Package-Prediction-MLOps.git

cd Tourism-Package-Prediction-MLOps
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## 11. Conclusion

This project demonstrates an end-to-end MLOps implementation,
integrating machine learning development, experiment tracking,
workflow automation, model artifact management, and cloud deployment.

The solution provides an automated and reproducible workflow
for predicting customer purchase behavior for Wellness Tourism Packages.
