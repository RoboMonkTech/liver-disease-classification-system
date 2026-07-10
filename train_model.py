import os
import warnings
import joblib
import pandas as pd

warnings.filterwarnings("ignore")

from pandas.api.types import (
    is_numeric_dtype,
    is_string_dtype
)

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

print("=" * 70)
print("LIVER DISEASE CLASSIFICATION SYSTEM")
print("=" * 70)

# ======================================================
# LOAD DATASET
# ======================================================

df = pd.read_csv("dataset/train.csv")

print("\nDataset Loaded Successfully")
print("Dataset Shape :", df.shape)

# ======================================================
# REMOVE PATIENT ID
# ======================================================

if "Patient_ID" in df.columns:
    df.drop(columns=["Patient_ID"], inplace=True)

# ======================================================
# HANDLE MISSING VALUES
# ======================================================

df["Alcohol_Consumption"] = df["Alcohol_Consumption"].fillna(
    df["Alcohol_Consumption"].mode()[0]
)

# ======================================================
# CONVERT TO BINARY CLASSIFICATION
# ======================================================

df["Liver_Disease_Type"] = df["Liver_Disease_Type"].replace({

    "Normal": "No Liver Disease",

    "Fatty_Liver": "Liver Disease",

    "Alcoholic_Liver_Disease": "Liver Disease",

    "Cirrhosis": "Liver Disease",

    "Hepatitis_B": "Liver Disease",

    "Hepatitis_C": "Liver Disease"

})

print("\nTarget Distribution")
print(df["Liver_Disease_Type"].value_counts())

# ======================================================
# FEATURES & TARGET
# ======================================================

X = df.drop("Liver_Disease_Type", axis=1)

y = df["Liver_Disease_Type"]

# ======================================================
# SAVE DEFAULT VALUES
# ======================================================

default_values = {}

for column in X.columns:

    if is_numeric_dtype(X[column]):

        default_values[column] = float(
            X[column].median()
        )

    elif is_string_dtype(X[column]):

        default_values[column] = X[column].mode()[0]

    else:

        default_values[column] = X[column].mode()[0]

os.makedirs("models", exist_ok=True)

joblib.dump(
    default_values,
    "models/default_values.pkl"
)

print("\nDefault Values Saved")

# ======================================================
# DETECT FEATURE TYPES
# ======================================================

categorical_features = X.select_dtypes(
    include=["object", "string"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nCategorical Features :", len(categorical_features))
print(categorical_features)

print("\nNumerical Features :", len(numerical_features))
print(numerical_features)

# ======================================================
# TRAIN TEST SPLIT
# ======================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("\nTraining Shape :", X_train.shape)
print("Testing Shape  :", X_test.shape)

# ======================================================
# PREPROCESSING PIPELINE
# ======================================================

numeric_pipeline = Pipeline([

    ("imputer", SimpleImputer(strategy="median")),

    ("scaler", StandardScaler())

])

categorical_pipeline = Pipeline([

    ("imputer", SimpleImputer(strategy="most_frequent")),

    ("encoder", OneHotEncoder(handle_unknown="ignore"))

])

preprocessor = ColumnTransformer([

    ("num", numeric_pipeline, numerical_features),

    ("cat", categorical_pipeline, categorical_features)

])

print("\nPreprocessor Created Successfully")
# ======================================================
# MACHINE LEARNING MODELS
# ======================================================

from sklearn.linear_model import LogisticRegression

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (

    RandomForestClassifier,

    ExtraTreesClassifier,

    GradientBoostingClassifier,

    HistGradientBoostingClassifier

)

from sklearn.metrics import (

    accuracy_score,

    precision_score,

    recall_score,

    f1_score,

    classification_report,

    confusion_matrix

)

# ======================================================
# MODELS
# ======================================================

models = {

    "Logistic Regression":

    LogisticRegression(

        max_iter=5000,

        random_state=42

    ),

    "Decision Tree":

    DecisionTreeClassifier(

        max_depth=12,

        random_state=42

    ),

    "Random Forest":

    RandomForestClassifier(

        n_estimators=300,

        random_state=42,

        n_jobs=-1

    ),

    "Extra Trees":

    ExtraTreesClassifier(

        n_estimators=300,

        random_state=42,

        n_jobs=-1

    ),

    "Gradient Boosting":

    GradientBoostingClassifier(

        n_estimators=250,

        learning_rate=0.10,

        random_state=42

    ),

    "HistGradientBoosting":

    HistGradientBoostingClassifier(

        max_iter=250,

        random_state=42

    )

}

print("\n")
print("=" * 70)
print("MODELS LOADED")
print("=" * 70)

for model in models:

    print("✓", model)

# ======================================================
# VARIABLES
# ======================================================

results = []

best_pipeline = None

best_model_name = ""

best_accuracy = 0.0
# ======================================================
# TRAINING & EVALUATION
# ======================================================

print("\n")
print("=" * 70)
print("MODEL TRAINING")
print("=" * 70)

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        pos_label="Liver Disease"
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label="Liver Disease"
    )

    f1 = f1_score(
        y_test,
        predictions,
        pos_label="Liver Disease"
    )

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    results.append({

        "Model": model_name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1 Score": f1

    })

    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_pipeline = pipeline

        best_model_name = model_name

# ======================================================
# MODEL COMPARISON
# ======================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n")
print("=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

# ======================================================
# BEST MODEL
# ======================================================

print("\n")
print("=" * 70)
print("BEST MODEL")
print("=" * 70)

print("Model :", best_model_name)

print("Accuracy :", round(best_accuracy, 4))

best_predictions = best_pipeline.predict(X_test)

print("\nClassification Report")

print(
    classification_report(
        y_test,
        best_predictions
    )
)

print("\nConfusion Matrix")

print(
    confusion_matrix(
        y_test,
        best_predictions
    )
)

# ======================================================
# SAVE MODEL
# ======================================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    best_pipeline,
    "models/liver_pipeline.pkl"
)

print("\n")
print("=" * 70)
print("MODEL SAVED SUCCESSFULLY")
print("=" * 70)

print("Saved To : models/liver_pipeline.pkl")

print("\nTraining Completed Successfully.")