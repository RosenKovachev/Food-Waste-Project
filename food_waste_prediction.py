
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. LOAD THE DATASET
# ==========================================

df = pd.read_csv("train.csv")

print("FIRST FIVE RECORDS")
print(df.head())

print("\nDataset size:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())


# ==========================================
# 2. CLEAN AND PREPARE THE DATA
# ==========================================

# Convert date into a date format
df["date"] = pd.to_datetime(df["date"])

# Sort records chronologically
df = df.sort_values("date").reset_index(drop=True)

# Standardise food category names
df["waste_category"] = (
    df["waste_category"].str.strip().str.title()
)

# Standardise staff experience names
df["staff_experience"] = (
    df["staff_experience"].str.strip().str.title()
)

# Replace missing staff experience with Unknown
df["staff_experience"] = (
    df["staff_experience"].fillna("Unknown")
)

# Extract month
df["month"] = df["date"].dt.month


# Extract season
def get_season(month):

    if month in [12, 1, 2]:
        return "Winter"

    elif month in [3, 4, 5]:
        return "Spring"

    elif month in [6, 7, 8]:
        return "Summer"

    else:
        return "Autumn"


df["season"] = df["month"].apply(get_season)

print("\nCLEANED DATASET")
print(df.head())

print("\nUpdated dataset size:", df.shape)


# ==========================================
# 3. DATA ANALYSIS QUERIES
# ==========================================

# QUERY 1: Filter winter food waste

winter_waste = df[df["season"] == "Winter"]

print("\nQUERY 1: WINTER FOOD WASTE")

print(
    winter_waste[
        ["date", "waste_category", "food_waste_kg"]
    ].head()
)

print(
    "Average winter waste:",
    round(winter_waste["food_waste_kg"].mean(), 2),
    "kg"
)


# QUERY 2: Average and total waste by season

season_analysis = df.groupby("season")[
    "food_waste_kg"
].agg(["mean", "sum", "count"])

print("\nQUERY 2: FOOD WASTE BY SEASON")
print(season_analysis.round(2))


# QUERY 3: Average and total waste by category

category_analysis = df.groupby("waste_category")[
    "food_waste_kg"
].agg(["mean", "sum", "count"])

print("\nQUERY 3: FOOD WASTE BY CATEGORY")
print(category_analysis.round(2))


# QUERY 4: Find the ten highest food waste records

highest_waste = df.nlargest(10, "food_waste_kg")

print("\nQUERY 4: TOP TEN FOOD WASTE RECORDS")

print(
    highest_waste[
        ["date", "meals_served", "waste_category", "food_waste_kg"]
    ]
)


# ==========================================
# 4. SELECT MODEL INPUTS AND TARGET
# ==========================================

features = [
    "meals_served",
    "kitchen_staff",
    "temperature_C",
    "humidity_percent",
    "day_of_week",
    "special_event",
    "past_waste_kg",
    "staff_experience",
    "waste_category",
    "month",
    "season"
]

X = df[features]

# Target we want to predict
y = df["food_waste_kg"]

print("\nMODEL INPUTS")
print(X.head())

print("\nPREDICTION TARGET")
print(y.head())


# ==========================================
# 5. CHRONOLOGICAL TRAINING AND TESTING SPLIT
# ==========================================

# Keep records from the same date together

unique_dates = sorted(df["date"].unique())

split_index = int(len(unique_dates) * 0.8)

split_date = unique_dates[split_index]

train_rows = df["date"] < split_date
test_rows = df["date"] >= split_date

X_train = X.loc[train_rows]
X_test = X.loc[test_rows]

y_train = y.loc[train_rows]
y_test = y.loc[test_rows]

print("\nTRAINING RECORDS:", len(X_train))
print("TESTING RECORDS:", len(X_test))

print("Training ends:", df.loc[train_rows, "date"].max())
print("Testing starts:", df.loc[test_rows, "date"].min())


# ==========================================
# 6. IMPORT MACHINE LEARNING TOOLS
# ==========================================

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 7. PREPARE THE DATA FOR THE MODELS
# ==========================================

numeric_features = [
    "meals_served",
    "kitchen_staff",
    "temperature_C",
    "humidity_percent",
    "day_of_week",
    "special_event",
    "past_waste_kg",
    "month"
]

categorical_features = [
    "staff_experience",
    "waste_category",
    "season"
]


# Fill missing numerical values and scale them
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# Fill missing categories and encode them
# drop="first" avoids redundant encoded columns
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ))
])


# Combine both preparation methods
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ],
    sparse_threshold=0
)


# ==========================================
# 8. TRAIN LINEAR REGRESSION
# ==========================================

linear_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

# Check predictions are valid
if not np.isfinite(linear_predictions).all():
    raise ValueError(
        "Linear Regression produced invalid predictions."
    )

linear_mae = mean_absolute_error(
    y_test, linear_predictions
)

linear_rmse = np.sqrt(
    mean_squared_error(y_test, linear_predictions)
)

linear_r2 = r2_score(
    y_test, linear_predictions
)

print("\nLINEAR REGRESSION RESULTS")
print("MAE:", round(linear_mae, 2), "kg")
print("RMSE:", round(linear_rmse, 2), "kg")
print("R2 Score:", round(linear_r2, 3))


# ==========================================
# 9. TRAIN RANDOM FOREST
# ==========================================

random_forest = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

random_forest.fit(X_train, y_train)

rf_predictions = random_forest.predict(X_test)

rf_mae = mean_absolute_error(
    y_test, rf_predictions
)

rf_rmse = np.sqrt(
    mean_squared_error(y_test, rf_predictions)
)

rf_r2 = r2_score(
    y_test, rf_predictions
)

print("\nRANDOM FOREST RESULTS")
print("MAE:", round(rf_mae, 2), "kg")
print("RMSE:", round(rf_rmse, 2), "kg")
print("R2 Score:", round(rf_r2, 3))


# ==========================================
# 10. COMPARE THE TWO MODELS
# ==========================================

model_names = [
    "Linear Regression",
    "Random Forest"
]

model_errors = [
    linear_mae,
    rf_mae
]

plt.figure(figsize=(8, 5))

plt.bar(model_names, model_errors)

plt.title("Comparison of Machine Learning Models")
plt.ylabel("Mean Absolute Error (kg)")
plt.xlabel("Machine Learning Algorithm")

plt.tight_layout()

plt.savefig("model_comparison.png")
plt.show()


# ==========================================
# 11. ACTUAL VS PREDICTED FOOD WASTE
# ==========================================

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    rf_predictions,
    alpha=0.6
)

plt.xlabel("Actual Food Waste (kg)")
plt.ylabel("Predicted Food Waste (kg)")

plt.title("Actual vs Predicted Food Waste")

plt.tight_layout()

plt.savefig("actual_vs_predicted.png")
plt.show()


# ==========================================
# 12. SEASONAL FOOD WASTE ANALYSIS
# ==========================================

season_order = [
    "Winter",
    "Spring",
    "Summer",
    "Autumn"
]

season_results = (
    df.groupby("season")["food_waste_kg"]
    .mean()
    .reindex(season_order)
)

plt.figure(figsize=(8, 5))

season_results.plot(kind="bar")

plt.title("Average Food Waste by Season")
plt.xlabel("Season")
plt.ylabel("Average Food Waste (kg)")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig("seasonal_food_waste.png")
plt.show()


# ==========================================
# 13. FOOD WASTE BY CATEGORY
# ==========================================

category_results = (
    df.groupby("waste_category")["food_waste_kg"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(8, 5))

category_results.plot(kind="bar")

plt.title("Average Food Waste by Category")
plt.xlabel("Food Waste Category")
plt.ylabel("Average Food Waste (kg)")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig("food_waste_categories.png")
plt.show()


# ==========================================
# 14. SAVE MODEL PREDICTIONS
# ==========================================

# Save predictions from both models
results = pd.DataFrame({
    "Date": df.loc[test_rows, "date"].values,
    "Actual_Waste_kg": y_test.values,
    "Linear_Regression_Prediction": linear_predictions,
    "Random_Forest_Prediction": rf_predictions
})

results.to_csv(
    "food_waste_predictions.csv",
    index=False
)


# Save model evaluation results
evaluation_results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE_kg": [linear_mae, rf_mae],
    "RMSE_kg": [linear_rmse, rf_rmse],
    "R2_Score": [linear_r2, rf_r2]
})

evaluation_results.to_csv(
    "model_evaluation_results.csv",
    index=False
)

print("\nSAVED PROJECT RESULTS")
print("Food waste predictions saved.")
print("Model evaluation results saved.")


# ==========================================
# 15. FINAL RESULTS
# ==========================================

print("\nMODEL COMPARISON SUMMARY")

print("Linear Regression MAE:", round(linear_mae, 2), "kg")
print("Random Forest MAE:", round(rf_mae, 2), "kg")

if linear_mae < rf_mae:
    print("Linear Regression has the lower MAE.")

elif rf_mae < linear_mae:
    print("Random Forest has the lower MAE.")

else:
    print("Both models have the same MAE.")

print("\nAll analysis completed successfully!")
print("Four graphs and prediction results have been saved.")
