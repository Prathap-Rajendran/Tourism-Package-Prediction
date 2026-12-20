from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_PATH = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_PATH / "tourism_project" / "data" / "tourism.csv"

PROCESSED_PATH = PROJECT_PATH / "tourism_project" / "processed"
PROCESSED_PATH.mkdir(parents=True, exist_ok=True)

# Loading Dataset:
df = pd.read_csv(RAW_PATH)

# Column names to drop:
columns_to_drop = ["Unnamed: 0","CustomerID","PitchSatisfactionScore",
                   "ProductPitched","NumberOfFollowups","DurationOfPitch"]

df.drop(columns=columns_to_drop,errors="ignore",inplace=True)

# Data cleansing:
df["Gender"] = df["Gender"].replace("Fe Male", "Female")
df["MaritalStatus"] = df["MaritalStatus"].replace("Unmarried", "Single")

#configure features and target variable
X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# stratify=y keeps the (imbalanced) failure ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Post split, save the files in train and test format
Xtrain.to_csv(PROCESSED_PATH / "Xtrain.csv", index=False)
Xtest.to_csv(PROCESSED_PATH / "Xtest.csv", index=False)
ytrain.to_csv(PROCESSED_PATH / "ytrain.csv", index=False)
ytest.to_csv(PROCESSED_PATH / "ytest.csv", index=False)

print("Data prepared: train/test splits written.")
