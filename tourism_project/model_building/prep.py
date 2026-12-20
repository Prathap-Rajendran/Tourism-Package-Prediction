import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_PATH = "/content/Tourism-Package-Prediction"
FILE_PATH = "tourism_project/data/tourism.csv"
RAW_PATH = os.path.join(PROJECT_PATH, FILE_PATH)

# Loading Dataset:
df = pd.read_csv(RAW_PATH)

# Column names to drop:
columns_to_drop = ["Unnamed: 0","CustomerID","PitchSatisfactionScore",
                   "ProductPitched","NumberOfFollowups","DurationOfPitch"]

df.drop(columns=columns_to_drop,errors="ignore",inplace=True)

# Data cleansing:
df["Gender"].replace("Fe Male", "Female", inplace=True)
df["MaritalStatus"].replace("Unmarried", "Single", inplace=True)

#configure features and target variable
X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# stratify=y keeps the (imbalanced) failure ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Post split, save the files in train and test format
Xtrain.to_csv("tourism_project/processed/Xtrain.csv", index=False)
Xtest.to_csv("tourism_project/processed/Xtest.csv", index=False)
ytrain.to_csv("tourism_project/processed/ytrain.csv", index=False)
ytest.to_csv("tourism_project/processed/ytest.csv", index=False)

print("Data prepared: train/test splits written.")
