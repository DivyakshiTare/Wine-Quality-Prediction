# Wine Quality Prediction using Machine Learning

## Project Overview
A Machine Learning web application built using Python and Streamlit to predict wine quality based on its physicochemical properties.

Users can enter wine characteristics manually or upload a CSV file containing multiple wine samples to obtain predictions.

## Features
- Predict wine quality using a trained Random Forest Classifier.
- Input 11 physicochemical properties manually.
- Upload CSV files for batch predictions.
- View prediction probabilities.
- Download prediction results as CSV.

## Machine Learning Model
- Algorithm: Random Forest Classifier
- Task: Multiclass Classification
- Input Features: 11 physicochemical properties
- Prediction Target: Wine Quality

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib

## Input Features
1. Fixed Acidity
2. Volatile Acidity
3. Citric Acid
4. Residual Sugar
5. Chlorides
6. Free Sulfur Dioxide
7. Total Sulfur Dioxide
8. Density
9. pH
10. Sulphates
11. Alcohol

## Project Structure
```text
Wine-Quality-Predictor/
├── app.py
├── wine_quality_rf.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Execution

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd Wine-Quality-Predictor
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Application
The application provides an interactive interface for testing wine samples and predicting their quality using the trained machine learning model.

## Disclaimer
Predictions are model-generated estimates and are not a substitute for laboratory wine quality assessment.

