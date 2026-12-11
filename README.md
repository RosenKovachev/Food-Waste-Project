# Food Waste Prediction Using Machine Learning

## Project Overview

This project explores how machine learning can be used to analyse food waste data and predict food waste levels. The aim is to identify patterns in food waste and demonstrate how predictive analytics could help businesses make better food preparation decisions and reduce unnecessary waste.

The project is inspired by **United Nations Sustainable Development Goal 12: Responsible Consumption and Production**.

## Project Objectives

- Analyse food waste data and identify patterns.
- Investigate the relationship between food waste and factors such as meals served, kitchen staff, temperature and food category.
- Develop machine learning models to predict food waste.
- Compare the performance of different algorithms.
- Explore how predictive analysis could support food waste reduction.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Dataset

The project uses a CSV dataset containing 911 records and 12 original columns.

The dataset includes information such as:
- Date
- Meals served
- Kitchen staff
- Temperature
- Humidity
- Day of the week
- Special events
- Previous food waste
- Staff experience
- Food waste category
- Actual food waste (kg)

## Data Analysis

Four queries were developed to investigate the dataset:

1. Filter food waste records by season.
2. Calculate average and total food waste by season.
3. Analyse food waste by category.
4. Identify the ten records with the highest food waste.

## Machine Learning Algorithms

Two regression algorithms were implemented and compared:

- **Linear Regression:** Used as a baseline model to predict food waste based on relationships between input variables.
- **Random Forest Regression:** Uses multiple decision trees to identify patterns and generate predictions.

The dataset was divided chronologically into training and testing sets, using approximately 80% for training and 20% for testing.

## Model Evaluation

The models were evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

## Project Outputs

The application generates four visualisations and saves CSV files containing model predictions and evaluation results.

## How to Run

1. Install Python.
2. Install the required libraries:

   `pip install pandas numpy matplotlib scikit-learn`

3. Place `train.csv` in the same directory as the Python script.
4. Run the application:

   `python3 food_waste_prediction.py`

## Sustainable Development Goal

This project supports **UN SDG 12 – Responsible Consumption and Production**, by exploring how data analysis and machine learning could contribute to more efficient food management and reduced food waste.
