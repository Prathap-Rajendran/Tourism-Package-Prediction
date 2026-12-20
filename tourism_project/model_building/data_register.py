import os
import pandas as pd

PROJECT_PATH = "/content/Tourism-Package-Prediction"
FILE_PATH = "tourism_project/data/tourism.csv"
RAW_PATH = os.path.join(PROJECT_PATH, FILE_PATH)

# Load the raw dataset
df = pd.read_csv(RAW_PATH)

# Validate that the expected columns are present before registering it
expected_columns = [
   "CustomerID","ProdTaken","Age","TypeofContact","CityTier","Occupation",
   "Gender","NumberOfPersonVisiting","PreferredPropertyStar", "MaritalStatus",
   "NumberOfTrips","Passport","OwnCar","NumberOfChildrenVisiting","Designation",
   "MonthlyIncome","PitchSatisfactionScore","ProductPitched","NumberOfFollowups",
   "DurationOfPitch"]
missing = [c for c in expected_columns if c not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing expected columns: {missing}")

print("Dataset registered successfully.")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("Columns:", list(df.columns))
print("Failure distribution:")
print(df["ProdTaken"].value_counts())

# Validate target values
if not set(df["ProdTaken"].dropna().unique()).issubset({0, 1}):
    raise ValueError("ProdTaken must contain only 0 and 1.")

# Validate duplicate customer IDs
if df["CustomerID"].duplicated().any():
    raise ValueError("Duplicate CustomerID values found.")
