
import pandas as pd
import os
import joblib
import mlflow
from pathlib import Path

# -----------------------------------------
# MLflow Configuration
# -----------------------------------------

PROJECT_PATH = "/content/Tourism-Package-Prediction"
DEPLOYMENT_PATH = os.path.join(PROJECT_PATH,"tourism_project","deployment")
MLFLOW_PATH = os.path.join(PROJECT_PATH, "mlruns")
os.makedirs(MLFLOW_PATH, exist_ok=True)
mlflow.set_tracking_uri(Path(MLFLOW_PATH).resolve().as_uri())
mlflow.set_experiment("Tourism-Package-Prediction")

print("MLflow tracking configured successfully!")

# --------------------------------
# 1. Load training and testing data
# --------------------------------

DATA_PATH = "tourism_project/processed/"

X_train = pd.read_csv(DATA_PATH + "Xtrain.csv")
X_test = pd.read_csv(DATA_PATH + "Xtest.csv")

y_train = pd.read_csv(DATA_PATH + "ytrain.csv").squeeze("columns")
y_test = pd.read_csv(DATA_PATH + "ytest.csv").squeeze("columns")


# --------------------------------
# 2. Display dataset information
# --------------------------------

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())


# -----------------------------------------
# 3. Identify numerical and categorical features
# -----------------------------------------

numerical_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\nNumerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)

print("\nTotal Numerical Features:", len(numerical_features))
print("Total Categorical Features:", len(categorical_features))


# -----------------------------------------
# 4. Define preprocessing pipeline
# -----------------------------------------

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

# Numerical preprocessing
numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both transformations
preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])


# -----------------------------------------
# 5. Define XGBoost model
# -----------------------------------------

from xgboost import XGBClassifier

xgb_model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

# Combine preprocessing and model
model_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", xgb_model)
])

print("\nXGBoost model pipeline created successfully!")


# -----------------------------------------
# 6. Define hyperparameter grid
# -----------------------------------------

param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [3, 5],
    "classifier__learning_rate": [0.05, 0.1],
    "classifier__subsample": [0.8]
}

print("\nHyperparameter Grid:")
print(param_grid)


# -----------------------------------------
# 7. Configure GridSearchCV
# -----------------------------------------

from sklearn.model_selection import GridSearchCV

grid_search = GridSearchCV(
    estimator=model_pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=3,
    verbose=1,
    n_jobs=-1,
    refit=True
)

print("\nGridSearchCV configured successfully!")
print("Total parameter combinations:", 8)
print("Cross-validation folds:", 3)


# -----------------------------------------
# 8. Execute hyperparameter tuning
# -----------------------------------------

print("\nStarting XGBoost hyperparameter tuning...")

# Configured to tuning the model hyperparameter
# grid_search.fit(X_train, y_train)
# print("\nHyperparameter tuning completed!")

# later replaced with below code for run through mlflow
# -----------------------------------------
# 8. Execute training with MLflow tracking
# -----------------------------------------

with mlflow.start_run(run_name="XGBoost_GridSearch"):

    print("\nStarting XGBoost hyperparameter tuning...")

    grid_search.fit(X_train, y_train)

    print("\nHyperparameter tuning completed!")

    # Identify best model
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_cv_score = grid_search.best_score_

    print("\nBest Hyperparameters:")
    print(best_params)

    print("\nBest CV F1 Score:", best_cv_score)

    # Log hyperparameters and CV score
    mlflow.log_params(best_params)
    mlflow.log_metric("best_cv_f1_score", best_cv_score)

    # -----------------------------------------
    # 9. Evaluate best model
    # -----------------------------------------

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        confusion_matrix,
        classification_report
    )

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)

    # Display metrics
    print("\n========== MODEL EVALUATION ==========")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Log evaluation metrics
    mlflow.log_metrics({
        "test_accuracy": accuracy,
        "test_precision": precision,
        "test_recall": recall,
        "test_f1_score": f1,
        "test_roc_auc": roc_auc
    })

    print("\nEvaluation metrics logged to MLflow!")

    # -----------------------------------------
    # 10. Save and log trained model
    # -----------------------------------------

    os.makedirs(DEPLOYMENT_PATH, exist_ok=True)

    MODEL_PATH = os.path.join(
        DEPLOYMENT_PATH,
        "tourism_xgb_model.pkl"
    )

    joblib.dump(best_model, MODEL_PATH)

    print("\n========== MODEL SAVING ==========")
    print("Best model saved successfully!")
    print("Model location:", MODEL_PATH)

    # Log model file as MLflow artifact
    mlflow.log_artifact(
        MODEL_PATH,
        artifact_path="deployment_model"
    )

    print("\nModel artifact logged to MLflow!")

print("\nMLflow run completed successfully!")



