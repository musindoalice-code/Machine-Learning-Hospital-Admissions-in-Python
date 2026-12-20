# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "seaborn",
# ]
# ///
# MAGIC %md
# MAGIC Patient Readmission Prediction

# COMMAND ----------

# MAGIC %md
# MAGIC Project workflow
# MAGIC 1. Import libraries
# MAGIC 2. Load the dataset
# MAGIC 3. Data inspection and cleaning
# MAGIC 4. Exploratory Data Analysis (EDA)
# MAGIC 5. Feature engineering and encoding
# MAGIC 6. Correlation analysis
# MAGIC 7. Feature scaling
# MAGIC 8. Train-test split
# MAGIC 9. Machine learning model training
# MAGIC 10. Model evaluation and comparison
# MAGIC 11. Final predictions

# COMMAND ----------

# MAGIC %md
# MAGIC Step 1. Import libraries
# MAGIC Purpose: Import all the Python libraries required for data manipulation, visualisation, preprocessing and machine learning.

# COMMAND ----------

# DBTITLE 1,Install seaborn
# MAGIC %pip install seaborn

# COMMAND ----------


# ==========================================
# STEP 1: IMPORT REQUIRED LIBRARIES
# ==========================================

# Data manipulation
import pandas as pd
import numpy as np

# Data visualisation
import matplotlib.pyplot as plt
import seaborn as sns

# Ignore unnecessary warnings
import warnings
warnings.filterwarnings('ignore')

# Data preprocessing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Machine learning algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# Model evaluation metrics
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

print("All libraries imported successfully.")


# COMMAND ----------

# MAGIC %md
# MAGIC Step 2. Data ingestion
# MAGIC
# MAGIC Purpose: Load the patient readmission dataset into a Pandas DataFrame.

# COMMAND ----------


# ==========================================
# STEP 2: LOAD THE DATASET
# ==========================================

# Specify the location of the dataset
data_path = "workspace.default.patient_readmission_data_"

# Load the table from Unity Catalog into a Pandas DataFrame
df = spark.table(data_path).toPandas()

# Display the first five records
display(df.head())


# COMMAND ----------

# MAGIC %md
# MAGIC Step 3. Data inspection and cleaning
# MAGIC
# MAGIC Purpose: Understand the structure of the dataset and identify missing values, duplicate records and incorrect data types.

# COMMAND ----------


# ==========================================
# STEP 3: DATA INSPECTION
# ==========================================

# Check the number of rows and columns
print("Dataset shape:", df.shape)

# Display column names
print("\nColumn names:")
print(df.columns)

# Check data types and non-null records
print("\nDataset information:")
df.info()

# Check missing values in each column
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate records:", df.duplicated().sum())

# Display statistical summary
display(df.describe())


# COMMAND ----------

# MAGIC %md
# MAGIC outcome :
# MAGIC - 3,000 rows.
# MAGIC - 10 columns.
# MAGIC - Seven integer columns and three categorical columns.
# MAGIC - The dataset reports zero missing values.
# MAGIC
# MAGIC A non-null count of 3000 on every row means nothing is missing. This helps you see whether columns are numeric or text and summarises the data. For example, age should be numeric, while gender should be categorical. As shown in the dataset we have 7 Integer colums and 3 objects which are categorical

# COMMAND ----------

#checking the number of null values on the dataset
df.isnull().sum()

# COMMAND ----------

#We check for missing data and duplicates before making changes. If you find none, record that in your report rather than inventing cleaning work.
print("Missing values by column:")
display(df.isna().sum())

print("Fully duplicated rows:", df.duplicated().sum())
print("Duplicate Patient IDs:", df["Patient ID"].duplicated().sum())

# COMMAND ----------

# MAGIC %md
# MAGIC We check for missing data and duplicates before making changes and record the findings in the records than inventing clean work.

# COMMAND ----------

# MAGIC %md
# MAGIC Step 4. Exploratory Data Analysis (EDA)
# MAGIC
# MAGIC Purpose: Understand the distribution of patient information and the target variable.

# COMMAND ----------

# DBTITLE 1,Examine categorical variables

# ==========================================
# STEP 4.1: EXPLORE CATEGORICAL VARIABLES
# ==========================================

# Display unique values and their counts
categorical_columns = ['Gender', 'Admission Type', 'Readmission']

for column in categorical_columns:

    print("\nColumn:", column)

    # Display unique categories
    print("Unique values:", df[column].unique())

    # Count the observations in each category
    print(df[column].value_counts())


# COMMAND ----------

# MAGIC %md
# MAGIC Each categorical column has only its two expected labels, with no spelling variants or stray categories.

# COMMAND ----------

  # compare with the ranges in the brief
  print(df.describe().loc[["min", "max"]]) 

# COMMAND ----------

#This acts as a filter on the summary statistics. Instead of showing all eight rows of data generated by .describe(), it uses label-based indexing to extract and display only the "min" and "max" rows

num_cols = ["Age", "Length of Stay", "Number of Diagnoses",
            "Blood Pressure", "Blood Sugar Levels", "Previous Admissions"]

display(df[num_cols].describe().loc[["min", "max"]])

# COMMAND ----------

before = {"rows": len(df), 
          "missing": int(df.isna().sum().sum()), "duplicates": int(df.duplicated().sum())}

for col in ["Gender", "Admission Type", "Readmission"]:
    df[col] = df[col].str.strip().str.title()

df = df.drop_duplicates()

# COMMAND ----------

after = {"rows": len(df),
          "missing": int(df.isna().sum().sum()), 
          "duplicates": int(df.duplicated().sum())}
print(pd.DataFrame([before, after],
                    index=["before", "after"]))

# COMMAND ----------

# DBTITLE 1,4.2 Visualise gender distribution

# ==========================================
# STEP 4.2: GENDER DISTRIBUTION
# ==========================================

plt.figure(figsize=(6, 4))

sns.countplot(data=df, x='Gender')

plt.title('Distribution of Patients by Gender')
plt.xlabel('Gender')
plt.ylabel('Number of Patients')

plt.tight_layout()
plt.show()

counts = df["Gender"].value_counts()
percentages = (counts / len(df) * 100).round(2)
display(pd.DataFrame({"Count": counts, "Percentage": percentages}))


# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Gender distribution
# MAGIC
# MAGIC Male patients account for 1,555 admissions (51.83%) and Female patients for 1,445 (48.17%). The split is nearly even, so Gender is balanced in the data and needs no rebalancing before modelling.

# COMMAND ----------

# DBTITLE 1,Visualise admission type

# ==========================================
# STEP 4.3: ADMISSION TYPE DISTRIBUTION
# ==========================================

plt.figure(figsize=(6, 4))

sns.countplot(data=df, x='Admission Type')

plt.title('Count of Emergency and Elective Admissions')
plt.xlabel('Admission Type')
plt.ylabel('Number of Patients')

plt.tight_layout()
plt.show()

counts = df["Admission Type"].value_counts()
percentages = (counts / len(df) * 100).round(2)
display(pd.DataFrame({"Count": counts, "Percentage": percentages}))

# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Admission Type distribution
# MAGIC
# MAGIC Admissions are almost evenly split between Elective (1,563; 52.1%) and Emergency (1,437; 47.9%). Both categories are well represented, so Admission_Type can be one-hot encoded without a rare-category problem.

# COMMAND ----------

# DBTITLE 1,Visualise the age distribution
# ==========================================
# STEP 4.5: AGE DISTRIBUTION
# ==========================================

# Age histogram across the full dataset (all 3,000 admissions)
plt.figure(figsize=(8, 5))

plt.hist(df['Age'], bins=20, color='steelblue', edgecolor='black')

plt.title('Figure 1: Distribution of patient age across all 3,000 admissions')
plt.xlabel('Age (years)')
plt.ylabel('Number of Patients')

plt.tight_layout()
plt.show()

# COMMAND ----------

# DBTITLE 1,Examine the readmission target variable

# ==========================================
# STEP 4.4: READMISSION DISTRIBUTION
# ==========================================

plt.figure(figsize=(6, 4))

sns.countplot(data=df, x='Readmission')

plt.title('Figure 2: Class balance of the Readmission target')
plt.xlabel('Readmission (No / Yes)')
plt.ylabel('Number of Patients')

plt.tight_layout()
plt.show()

# Calculate readmission percentages
print("\nReadmission percentages:")
print(df['Readmission'].value_counts(normalize=True) * 100)


# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Readmission (target) distribution
# MAGIC
# MAGIC The target is imbalanced: 2,134 admissions (71.13%) were not readmitted, versus 866 (28.87%) that were. Accuracy alone would be misleading — a model that predicts "No" for everyone would already score about 71%. Precision, recall and AUC are better metrics to watch. The train/test split already uses stratify=y, which preserves this ratio in both sets (about 71/29).

# COMMAND ----------

# DBTITLE 1,Examine numerical variables

# ==========================================
# STEP 4.5: NUMERICAL DATA ANALYSIS
# ==========================================

numerical_columns = [
    'Age',
    'Length of Stay',
    'Number of Diagnoses',
    'Blood Pressure',
    'Blood Sugar Levels',
    'Previous Admissions'
]

# Display numerical records
display(df[numerical_columns].head())

# Generate descriptive statistics
display(numerical_columns and df[numerical_columns].describe().T)


# COMMAND ----------

numeric_columns = ["Age", "Length of Stay", "Number of Diagnoses",
                  "Blood Pressure", "Blood Sugar Levels", "Previous Admissions"]
df[numeric_columns].describe()

# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Numerical data
# MAGIC
# MAGIC All six numeric columns have 3,000 complete values (no missing data), and every min/max sits inside the valid ranges from the brief, so there are no impossible values. Age averages about 53 years (median 53, range 18–89) with a wide, even spread across the full adult range (quartiles 35 and 72). Length_of_Stay averages about 15 days (range 1–29) and Blood_Sugar_Levels about 134 (range 51–199) — both spread broadly rather than clustering. Previous_Admissions averages about 2 per patient (range 0–4), meaning most patients have some prior admission history.

# COMMAND ----------

numeric_columns = numerical_columns

df[numeric_columns].hist(
    figsize=(14, 10),
    bins=20,
    edgecolor="black"
)

plt.suptitle("Figure 2: Distributions of Numeric Patient Variables")
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Step 5. Feature engineering and encoding
# MAGIC
# MAGIC Purpose: Prepare the dataset for machine learning by converting categorical information into numerical representations.

# COMMAND ----------


# ==========================================
# STEP 5: FEATURE ENGINEERING
# ==========================================

# Create a copy to preserve the original dataset
df_model = df.copy()

# Standardise categorical text
df_model['Gender'] = df_model['Gender'].astype(str).str.strip().str.title()

df_model['Admission Type'] = (
    df_model['Admission Type'].astype(str).str.strip().str.title()
)

df_model['Readmission'] = (
    df_model['Readmission'].astype(str).str.strip().str.title()
)

# Encode the target variable
# No = 0, Yes = 1

df_model['Readmission'] = df_model['Readmission'].map({
    'No': 0,
    'Yes': 1
})

# Check that the target was encoded correctly
print(df_model['Readmission'].value_counts(dropna=False))

# Check for unexpected target values
if df_model['Readmission'].isnull().any():
    raise ValueError("Unexpected values found in Readmission.")

# Remove Patient ID
df_model.drop(columns=['Patient ID'], inplace=True)

# Separate predictors and target
X = df_model.drop(columns=['Readmission'])

y = df_model['Readmission']

# Convert categorical predictor variables into dummy variables
X = pd.get_dummies(
    X,
    columns=['Gender', 'Admission Type'],
    drop_first=True,
    dtype=int
)

# Display the prepared features
display(X.head())

print("Target variable:")
print(y.value_counts())


# COMMAND ----------


# ==========================================
# STEP 1: CHECK FEATURES USED IN THE PROJECT
# ==========================================

print("ORIGINAL FEATURE COLUMNS")
print(X.columns.tolist())

print("\nTOTAL NUMBER OF FEATURES:")
print(X.shape[1])

print("\nTRAINING FEATURE DIMENSIONS:")
print(X_train.shape)

print("\nTESTING FEATURE DIMENSIONS:")
print(X_test.shape)

# Check whether identifiers or target leaked into X
print("\nIDENTIFIER CHECK:")
print("Patient ID present:", "Patient ID" in X.columns)

print("\nTARGET CHECK:")
print("Readmission present:", "Readmission" in X.columns)


# COMMAND ----------


# ==========================================
# STEP 2: FEATURE SELECTION AUDIT
# ==========================================

# Check whether correlation analysis removed features
print("FEATURE SELECTION AUDIT")

print("Number of original model features:", X.shape[1])

print("\nFEATURES USED:")
for feature in X.columns:
    print("-", feature)

# Check whether a feature importance object exists
if "feature_importance" in globals():
    print("\nFEATURE IMPORTANCE RESULTS:")
    print(feature_importance)
else:
    print("\nNo saved feature_importance object found.")

print("\nAUDIT COMPLETED")


# COMMAND ----------

#The IQR rule (or 1.5 × IQR rule) identifies potential outliers in a data set by setting lower and upper boundaries outside the middle 50% of the data

num_cols = ["Age", "Length of Stay", "Number of Diagnoses",
            "Blood Pressure", "Blood Sugar Levels", "Previous Admissions"]
#Q₁ (First Quartile): The 25th percentile (median of the lower half of the data).Q₃ (Third Quartile): The 75th percentile (median of the upper half of the data)
for c in num_cols:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = ((df[c] < q1 - 1.5*iqr) | (df[c] > q3 + 1.5*iqr)).sum()
    print(c, "outliers:", n_out)

df[num_cols].plot(kind="box", subplots=True, layout=(2, 3), figsize=(12, 6))
plt.tight_layout(); 
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Outliers (IQR rule)
# MAGIC
# MAGIC No outliers were detected in any of the six numeric columns: every column has 0 records outside the 1.5 × IQR fences. The box plots confirm this — whiskers span the full min–max ranges with no individual points beyond them. Together with the earlier valid-ranges check, the data appears pre-cleaned or synthetically generated, so no outlier treatment (removal or capping) is needed before modelling.

# COMMAND ----------


# ==========================================
# STEP 3: REVIEW FEATURE CORRELATIONS
# ==========================================

correlation_data = X.copy()

correlation_data["Readmission"] = y

correlation_matrix = correlation_data.corr()

# Display correlations with the target
target_correlations = (
    correlation_matrix["Readmission"]
    .drop("Readmission")
    .sort_values(ascending=False)
)

print("FEATURE CORRELATION WITH READMISSION")
display(target_correlations.to_frame())


# COMMAND ----------

# MAGIC %md
# MAGIC Step 6. Correlation analysis
# MAGIC
# MAGIC Purpose: Examine relationships between numerical features and identify potential patterns.

# COMMAND ----------


# ==========================================
# STEP 6: CORRELATION ANALYSIS
# ==========================================

# Combine the features and target
correlation_data = X[numerical_columns].copy()

correlation_data['Readmission'] = y

# Calculate the correlation matrix
correlation_matrix = correlation_data.corr()

# Plot the correlation heatmap
plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    linewidths=0.5,
    vmin=-1,
    vmax=1
)

plt.title('Figure 3: Correlation heatmap of the numeric features and the encoded Readmission target')

plt.tight_layout()
plt.show()

# Display correlation with the target
print("\nCorrelation with Readmission:")

display(
    correlation_matrix['Readmission']
    .sort_values(ascending=False)
)


# COMMAND ----------


# ==========================================
# FINAL FEATURE CORRELATION TABLE
# ==========================================

correlation_data = X.copy()
correlation_data["Readmission"] = y

correlation_results = (
    correlation_data.corr()["Readmission"]
    .drop("Readmission")
    .reset_index()
)

correlation_results.columns = [
    "Feature",
    "Correlation with Readmission"
]

correlation_results["Correlation with Readmission"] = (
    correlation_results["Correlation with Readmission"].round(4)
)

display(
    correlation_results.sort_values(
        by="Correlation with Readmission",
        ascending=False
    )
)


# COMMAND ----------

# DBTITLE 1,Readmission rate by admission type
# ==========================================
# READMISSION RATE BY ADMISSION TYPE
# ==========================================

# Percentage of patients readmitted, elective versus emergency
admission_rate = (
    df.groupby('Admission Type')['Readmission']
    .apply(lambda s: (s == 'Yes').mean() * 100)
)

plt.figure(figsize=(6, 4))

admission_rate.plot(kind='bar', color=['steelblue', 'darkorange'], edgecolor='black')

plt.title('Figure 4: Readmission rate by admission type, elective versus emergency')
plt.xlabel('Admission type')
plt.ylabel('Percentage of patients readmitted (%)')

plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

display(admission_rate.round(2).to_frame('Readmission rate (%)'))

# COMMAND ----------

# MAGIC %md
# MAGIC Step 7. Standardising the data
# MAGIC
# MAGIC Purpose: Put numerical features on a comparable scale so that algorithms such as Logistic Regression, KNN and SVM can work effectively.
# MAGIC
# MAGIC We fit the scaler only on the training data to prevent data leakage.

# COMMAND ----------


# ==========================================
# STEP 7: TRAIN-TEST SPLIT
# ==========================================

# Split the dataset before fitting the scaler
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================
# STEP 7.1: STANDARDISE THE FEATURES
# ==========================================

# Create the scaler
scaler = StandardScaler()

# Fit scaler on training data and transform it
X_train_scaled = scaler.fit_transform(X_train)

# Transform test data using the training scaler
X_test_scaled = scaler.transform(X_test)

# Display the dimensions
print("Training features:", X_train_scaled.shape)
print("Testing features:", X_test_scaled.shape)

print("Data scaling completed.")


# COMMAND ----------

# MAGIC %md
# MAGIC 80% of the records are used for training and 20% for testing. The test data remains unseen during model training.

# COMMAND ----------


# ==========================================
# VERIFY TRAINING AND TESTING DISTRIBUTION
# ==========================================

print("TRAINING READMISSION DISTRIBUTION")

print(
    pd.Series(y_train).value_counts(normalize=True) * 100
)

print("\nTESTING READMISSION DISTRIBUTION")

print(
    pd.Series(y_test).value_counts(normalize=True) * 100
)


# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Target encoding and split
# MAGIC
# MAGIC The target is encoded as Readmission_Flag (1 = Yes, 0 = No), and Patient_ID, Readmission and Readmission_Flag are all excluded from the features, leaving 8 predictor columns. The 80/20 split gives 2,400 training and 600 test admissions (2,400 + 600 = 3,000, matching the full dataset). stratify=y preserves the 71/29 class ratio almost exactly in both sets (71.1/28.9 train vs 71.2/28.8 test), so no information about class balance is lost to the split. random_state=42 makes the split reproducible on every rerun.

# COMMAND ----------

# MAGIC %md
# MAGIC Step 8. Machine learning model training
# MAGIC
# MAGIC Purpose: Train different classification algorithms to determine which model performs best at predicting patient readmission.

# COMMAND ----------


# ==========================================
# STEP 8: DEFINE MACHINE LEARNING MODELS
# ==========================================

models = {

    'Logistic Regression': LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    'Decision Tree': DecisionTreeClassifier(
        random_state=42
    ),

    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    'Support Vector Classifier': SVC(
        probability=True,
        random_state=42
    ),

    'K-Nearest Neighbours': KNeighborsClassifier(
        n_neighbors=5
    ),

    'Naive Bayes': GaussianNB(),

    'Gradient Boosting': GradientBoostingClassifier(
        random_state=42
    )
}

print("Machine learning models prepared.")

# ==========================================
# STEP 8.1: TRAIN AND EVALUATE MODELS
# ==========================================

evaluation_results = {}

for name, model in models.items():

    print("\nTraining:", name)

    # Train the model
    model.fit(X_train_scaled, y_train)

    # Generate predictions
    y_pred = model.predict(X_test_scaled)

    # Calculate evaluation metrics
    evaluation_results[name] = {

        'Accuracy': accuracy_score(y_test, y_pred),

        'Precision': precision_score(
            y_test, y_pred, zero_division=0
        ),

        'Recall': recall_score(
            y_test, y_pred, zero_division=0
        ),

        'F1 Score': f1_score(
            y_test, y_pred, zero_division=0
        ),

        'ROC AUC': roc_auc_score(
            y_test,
            model.predict_proba(X_test_scaled)[:, 1]
        )
    }

    # Print classification report
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

print("\nAll models trained successfully.")


# COMMAND ----------

# MAGIC %md
# MAGIC Step 9. Model evaluation and comparison
# MAGIC
# MAGIC Purpose: Compare the performance of all trained models using accuracy, precision, recall, F1-score and ROC-AUC.

# COMMAND ----------


# ==========================================
# STEP 9: COMPARE MODEL PERFORMANCE
# ==========================================

# Convert evaluation results into a DataFrame
results_df = pd.DataFrame(evaluation_results).T

# Sort models by F1 score
results_df = results_df.sort_values(
    by='F1 Score',
    ascending=False
)

# Display the comparison
print("OVERALL MODEL EVALUATION RESULTS")

display(results_df.round(4))

# Identify the best model based on F1 score
best_model_name = results_df['F1 Score'].idxmax()

best_model = models[best_model_name]

print("\nBest model based on F1 Score:")
print(best_model_name)


# COMMAND ----------

# MAGIC %md
# MAGIC Metric	     What it measures
# MAGIC
# MAGIC - Accuracy	-Overall correct predictions
# MAGIC - Precision	-How many predicted readmissions were correct
# MAGIC - Recall	-How many actual readmissions were identified
# MAGIC - F1-score	-Balance between precision and recall
# MAGIC - ROC-AUC	-Ability to distinguish between the two classes

# COMMAND ----------



# ==========================================
# VERIFY MODEL NAMES AND PERFORMANCE
# ==========================================

# Display model names alongside their metrics
print("MODEL PERFORMANCE WITH NAMES")

for model_name, metrics in evaluation_results.items():

    print("\nModel:", model_name)

    for metric, score in metrics.items():
        print(f"{metric}: {score:.4f}")

# Identify the model with the highest F1 score
best_model_name = max(
    evaluation_results,
    key=lambda name: evaluation_results[name]['F1 Score']
)

print("\nBest model based on F1 Score:", best_model_name)

print(
    "Highest F1 Score:",
    evaluation_results[best_model_name]['F1 Score']
)


# COMMAND ----------

# DBTITLE 1,check the distribution of your target variable.

# ==========================================
# INVESTIGATE TARGET CLASS DISTRIBUTION
# ==========================================

print("READMISSION CLASS DISTRIBUTION")

print(y.value_counts())

print("\nREADMISSION PERCENTAGES")

print(
    y.value_counts(normalize=True).mul(100).round(2)
)

# Visualise class distribution
sns.countplot(x=y)

plt.title("Distribution of Readmission Outcomes")
plt.xlabel("Readmission (0 = No, 1 = Yes)")
plt.ylabel("Number of Patients")

plt.show()


# COMMAND ----------


# ==========================================
# STEP 13: INVESTIGATE MODEL PREDICTIONS
# ==========================================

for name, model in models.items():

    # Generate predictions on test data
    predictions = model.predict(X_test_scaled)

    print("\nMODEL:", name)

    # Count predicted outcomes
    print("Predicted outcomes:")
    print(pd.Series(predictions).value_counts())

    # Display confusion matrix
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Display actual class distribution
    print("\nActual outcomes:")
    print(y_test.value_counts())


# COMMAND ----------


# ==========================================
# STEP 15: TEST CLASS-WEIGHTED MODELS
# ==========================================

weighted_models = {

    'Logistic Regression Weighted':
        LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=42
        ),

    'Decision Tree Weighted':
        DecisionTreeClassifier(
            class_weight='balanced',
            random_state=42
        ),

    'Random Forest Weighted':
        RandomForestClassifier(
            n_estimators=100,
            class_weight='balanced',
            random_state=42
        )
}

weighted_results = {}

for name, model in weighted_models.items():

    # Train model
    model.fit(X_train_scaled, y_train)

    # Generate predictions
    predictions = model.predict(X_test_scaled)

    # Calculate metrics
    weighted_results[name] = {

        'Accuracy': accuracy_score(y_test, predictions),

        'Precision': precision_score(
            y_test, predictions, zero_division=0
        ),

        'Recall': recall_score(
            y_test, predictions, zero_division=0
        ),

        'F1 Score': f1_score(
            y_test, predictions, zero_division=0
        ),

        'ROC AUC': roc_auc_score(
            y_test,
            model.predict_proba(X_test_scaled)[:, 1]
        )
    }

    print("\nMODEL:", name)

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

# Display comparison
weighted_results_df = pd.DataFrame(
    weighted_results
).T.sort_values(
    by='F1 Score',
    ascending=False
)

print("\nWEIGHTED MODEL COMPARISON")

display(weighted_results_df.round(4))


# COMMAND ----------

# MAGIC %md
# MAGIC Step 10. Confusion matrix for the best model
# MAGIC
# MAGIC Purpose: Examine the correct and incorrect predictions made by the selected model.

# COMMAND ----------


# ==========================================
# STEP 10: CONFUSION MATRIX
# ==========================================

# Generate predictions using the best model
y_pred_best = best_model.predict(X_test_scaled)

# Calculate confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred_best,
    labels=[0, 1]
)

# Visualise the confusion matrix
plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['No Readmission', 'Readmission'],
    yticklabels=['No Readmission', 'Readmission']
)

plt.title(f'Confusion Matrix - {best_model_name}')
plt.xlabel('Predicted Values')
plt.ylabel('Actual Values')

plt.tight_layout()
plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC Step 11. Generate final predictions
# MAGIC
# MAGIC Purpose: Use the selected model to generate readmission predictions for the test dataset.

# COMMAND ----------


# ==========================================
# STEP 11: FINAL PREDICTIONS
# ==========================================

# Generate predictions
final_predictions = best_model.predict(X_test_scaled)

# Create a results DataFrame
prediction_results = pd.DataFrame({

    'Actual_Readmission': y_test.values,

    'Predicted_Readmission': final_predictions

})

# Convert numerical predictions into labels
prediction_results['Predicted_Label'] = (
    prediction_results['Predicted_Readmission']
    .map({
        0: 'No',
        1: 'Yes'
    })
)

prediction_results['Actual_Label'] = (
    prediction_results['Actual_Readmission']
    .map({
        0: 'No',
        1: 'Yes'
    })
)

# Display the first ten predictions
display(prediction_results.head(10))

print("\nFinal prediction process completed.")


# COMMAND ----------

# ==========================================
# FULL COMPARISON OF THE TEN MODELS ON THE TEST SET
# ==========================================

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)

# Features are already one-hot encoded (Step 5), so the preprocessing
# step scales the numeric columns only, as in Step 7.
preprocessor = ColumnTransformer(
    [('numeric', StandardScaler(), numerical_columns)],
    remainder='passthrough'
)

ten_models = {

    'Dummy (most_frequent)': DummyClassifier(
        strategy='most_frequent'
    ),

    'Logistic Regression': LogisticRegression(
        max_iter=1000,
        class_weight='balanced'
    ),

    'Decision Tree': DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=20,
        class_weight='balanced',
        random_state=42
    ),

    'Random Forest': RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=10,
        class_weight='balanced',
        random_state=42
    ),

    'Support Vector Classifier': SVC(
        probability=True,
        random_state=42
    ),

    'K-Nearest Neighbours': KNeighborsClassifier(
        n_neighbors=5
    ),

    'Naive Bayes': GaussianNB(),

    'Gradient Boosting': GradientBoostingClassifier(
        random_state=42
    ),

    # Best configuration from the grid search in the Data Prep notebook
    'Tuned Logistic Regression (C=10)': LogisticRegression(
        C=10,
        max_iter=1000,
        class_weight='balanced'
    ),

    # Best configuration from the grid search in the Data Prep notebook
    'Tuned Random Forest (final model)': RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        min_samples_leaf=5,
        class_weight='balanced',
        random_state=42
    )
}

comparison_rows = []

for name, classifier in ten_models.items():

    candidate = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', classifier)
    ])

    candidate.fit(X_train, y_train)

    prediction = candidate.predict(X_test)
    probability = candidate.predict_proba(X_test)[:, 1]

    comparison_rows.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, prediction),
        'Precision': precision_score(y_test, prediction, zero_division=0),
        'Recall': recall_score(y_test, prediction, zero_division=0),
        'F1-score': f1_score(y_test, prediction, zero_division=0),
        'ROC-AUC': roc_auc_score(y_test, probability)
    })

model_comparison = pd.DataFrame(comparison_rows).sort_values(
    'F1-score',
    ascending=False
)

display(model_comparison.round(3))

print("Final model comparison saved successfully.")

# COMMAND ----------

# MAGIC %md
# MAGIC After completing the modelling process, I compared ten models on the held-out test set of 600 admissions: a Dummy baseline that always predicts the majority class, seven machine learning algorithms (Logistic Regression, Decision Tree, Random Forest, Support Vector Classifier, K-Nearest Neighbours, Naive Bayes and Gradient Boosting), and the two tuned winners from the grid searches (Tuned Logistic Regression with C=10 and the final Tuned Random Forest).
# MAGIC
# MAGIC The Dummy baseline achieved 71.2% accuracy simply by predicting "No readmission" for every patient, confirming that accuracy alone is misleading with a 71/29 class imbalance. The Dummy, Support Vector Classifier and Naive Bayes models all predicted "No" for every patient, giving zero recall for the readmitted class.
# MAGIC
# MAGIC The class-balanced Logistic Regression (and its tuned C=10 variant) traded accuracy (49.3%) for recall (47.4%), achieving an F1-score of 35.0%.
# MAGIC
# MAGIC The Decision Tree achieved the highest F1-score of 37.9% with recall of 51.4%, and its ROC-AUC of 0.541 was the only score clearly above chance.
# MAGIC
# MAGIC The final model, the Tuned Random Forest, was selected using cross-validated ROC-AUC on the training set (0.529 versus 0.494 for the tuned Logistic Regression). On the test set it achieved 61.0% accuracy, 22.0% recall and an F1-score of 24.5%, although its test ROC-AUC (0.465) fell below the cross-validated estimate.
# MAGIC
# MAGIC Gradient Boosting reached 71.0% accuracy but identified only 1.7% of readmitted patients.
# MAGIC
# MAGIC Overall, the ROC-AUC scores remained close to 0.50, suggesting that the models had limited ability to distinguish between the two outcomes — consistent with the weak correlations between the recorded features and readmission.
# MAGIC
# MAGIC Further work is needed to improve predictive performance. Possible areas include feature investigation, model optimisation, threshold selection and testing on independent datasets.
# MAGIC
# MAGIC The project demonstrated why model selection should consider the problem being investigated and why accuracy alone is not sufficient when evaluating healthcare classification models.

# COMMAND ----------

# ==========================================
# FIGURE 5: TEST-SET F1 AND ROC-AUC — ALL TEN MODELS
# ==========================================

metrics_plot = model_comparison.set_index('Model')[['F1-score', 'ROC-AUC']]

metrics_plot.plot(
    kind='bar',
    figsize=(13, 6),
    width=0.8
)

plt.axhline(
    0.5,
    color='black',
    linestyle='--',
    linewidth=1,
    label='Chance (ROC-AUC = 0.5)'
)

plt.title('Figure 5: Test-set F1 score and ROC-AUC for all ten models')
plt.xlabel('Model')
plt.ylabel('Score')

plt.xticks(rotation=45, ha='right')
plt.legend()
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Step 12. Save the results
# MAGIC
# MAGIC Purpose: Export the model comparison and prediction results for documentation and further analysis.

# COMMAND ----------


# ==========================================
# STEP 12: EXPORT RESULTS
# ==========================================

# Saving model comparison
results_df.to_csv(
    'model_evaluation_results.csv',
    index=True
)

# Saving prediction results
prediction_results.to_csv(
    'patient_readmission_predictions.csv',
    index=False
)

print("Results exported successfully.")

print("1. model_evaluation_results.csv")
print("2. patient_readmission_predictions.csv")


# COMMAND ----------

# DBTITLE 1,Patient Readmission Analysis: Key Insights and Recommendations
# MAGIC %md
# MAGIC # Patient Readmission Analysis: Key Insights and Recommendations
# MAGIC
# MAGIC ## Executive summary
# MAGIC
# MAGIC This analysis examined 3,000 hospital admissions to predict 30-day readmission. Readmission is common — 28.9% of patients (866 of 3,000) returned after discharge. However, none of the recorded patient characteristics meaningfully separate readmitted patients from the rest: every feature's correlation with the outcome is below 0.03, and all ten models tested achieve ROC-AUC between 0.47 and 0.51 — indistinguishable from chance. The strongest experimental candidate, class-weighted Logistic Regression (F1 0.354, recall 0.480), only shifts the accuracy–recall trade-off; it does not create predictive signal. The binding constraint is the data, not the algorithm: richer clinical information is required before readmission risk can be predicted reliably. The recommendations below prioritise feature enrichment, triage-style use of any interim model, and evaluation practices that avoid the accuracy trap this project demonstrated.
# MAGIC
# MAGIC ## 1. Cohort profile and data quality
# MAGIC
# MAGIC The dataset covers 3,000 admissions across 10 columns with zero missing values. The modelling cohort was prepared carefully: categorical text was standardised, the target was encoded (No = 0, Yes = 1) with an explicit guard against unexpected values, the Patient ID identifier was dropped to prevent leakage, and categorical predictors were one-hot encoded. :citation[notebook_cell.705d2588-b27d-4a35-a690-e16074df1e6a] :citation[notebook_cell.a8bb40f0-3fab-4197-af35-c10b52921111]
# MAGIC
# MAGIC - **Gender:** 1,555 male (51.8%) and 1,445 female (48.2%) patients. :citation[notebook_cell.41d19f6a-152d-436c-bfc1-ec569d6c58bc]
# MAGIC - **Admission type:** 1,563 elective (52.1%) and 1,437 emergency (47.9%) admissions. :citation[notebook_cell.41d19f6a-152d-436c-bfc1-ec569d6c58bc]
# MAGIC - **Clinical profile:** patients average 53.5 years of age (18–89), stay about 15 days (1–29), and carry roughly five diagnoses; blood pressure averages 119 and blood sugar 134, with two prior admissions on average. :citation[notebook_cell.401fc284-aabe-4573-8119-872cc6bbe76c]
# MAGIC
# MAGIC Data quality is therefore not the problem. The modelling failed for a substantive reason — the absence of predictive signal — which makes the findings below more important, not less.
# MAGIC
# MAGIC ## 2. Readmission affects nearly three in ten patients
# MAGIC
# MAGIC 866 of 3,000 patients (28.9%) were readmitted, a 2.5-to-1 imbalance against the majority "No" class. :citation[notebook_cell.fa904561-1958-45e2-b635-a5d43cde1bb1]
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/fa904561-1958-45e2-b635-a5d43cde1bb1/result/0
# MAGIC :::
# MAGIC
# MAGIC This imbalance has a direct consequence for evaluation: a model that predicts "No" for every patient scores 71.1% accuracy without identifying a single readmission. Three of the seven original models — Logistic Regression, the Support Vector Classifier and Naive Bayes — did exactly that on the 600-patient test set, matching the majority-class rate to four decimal places (71.17% accuracy, zero recall). :citation[notebook_cell.d62110f5-20b2-456a-8479-8791ede8d19a] :citation[notebook_cell.081595bc-de7f-4044-908b-ca30ccdc3178] Accuracy alone is a misleading yardstick for this problem.
# MAGIC
# MAGIC ## 3. The recorded features carry almost no predictive signal
# MAGIC
# MAGIC Every feature's correlation with readmission is negligible. Age shows the strongest (still trivial) association at 0.029, followed by length of stay at 0.021 and blood sugar at 0.017; emergency admission correlates at −0.012 and prior admissions at −0.007. :citation[notebook_cell.143064d9-9db2-453b-965f-5f4af35f2ee4] :citation[notebook_cell.f0c1ff0f-690b-4f8f-8816-16584b4824ec]
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/1a588944-d931-4e2d-9dbe-75fe965b0bc2/result/0
# MAGIC :::
# MAGIC
# MAGIC Complementary statistical testing in the companion Data Prep and Feature Insights notebook corroborates this: chi-square tests find no significant association for gender (p = 0.31) or admission type (p = 0.11); t-tests across all six numeric features return p-values above 0.22 with effect sizes no larger than 0.06; and mutual information is effectively zero for every feature. Readmission risk in this cohort is not explained by demographics, admission characteristics or the recorded vital-sign summaries — the outcome appears to depend on information the dataset does not capture.
# MAGIC
# MAGIC ## 4. Model results: discrimination is near chance across ten experiments
# MAGIC
# MAGIC Seven algorithms were trained on the scaled training split (80% train / 20% test, stratified) and three class-weighted variants were added in a follow-up experiment. :citation[notebook_cell.661247ba-5dbd-41a9-9894-d71541a3dab7] :citation[notebook_cell.a61f4aae-d477-4675-bbcb-c42d3e8af94a] :citation[notebook_cell.c9b4566e-1c4c-4b04-99f6-aced8806e719] The full comparison, ranked by F1 score:
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/ff262b9d-8b01-4e22-ad2b-7ba033caaf9f/result/0
# MAGIC :::
# MAGIC
# MAGIC - **No model separates the classes.** Every ROC-AUC sits between 0.47 and 0.51, meaning no configuration ranks readmitted patients above non-readmitted ones better than a coin flip. :citation[notebook_cell.e705499-29b4-4b4e-8e92-8f2d81e72beb]
# MAGIC - **The best original model by F1 was the Decision Tree** (F1 0.304, accuracy 0.595, recall 0.306). Its confusion matrix shows why this is still weak: it flagged 176 patients but caught only 53 of the 173 true readmissions while raising 123 false alarms. :citation[notebook_cell.a039d768-387b-46cf-88a7-10ccc16c66dd]
# MAGIC - **High precision without coverage is not useful either.** Gradient Boosting reached precision 0.43 but recalled just 1.7% of readmissions; Random Forest recalled 1.2%. :citation[notebook_cell.d62110f5-20b2-456a-8479-8791ede8d19a]
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/a039d768-387b-46cf-88a7-10ccc16c66dd/result/0
# MAGIC :::
# MAGIC
# MAGIC ## 5. Class weighting identifies the best candidate — and its trade-off
# MAGIC
# MAGIC Weighting the minority class changed behaviour where the underlying signal was weakest. Weighted Logistic Regression raised recall from 0.000 to 0.480 and achieved the highest F1 across all ten experiments (0.354), at the cost of precision (0.280) and accuracy (0.495). Weighted Random Forest collapsed almost entirely (recall 0.006), and weighted Decision Tree offered no gain over its unweighted form. :citation[notebook_cell.c9b4566e-1c4c-4b04-99f6-aced8806e719] Selecting weighted Logistic Regression as the strongest experimental candidate on F1 is a sound choice, and the project's own conclusion rightly notes that its near-50% ROC-AUC means substantial improvement is still required before real-world use. :citation[notebook_cell.e3c73d69-1be7-4c33-b7c1-3eb7c57bd8b8]
# MAGIC
# MAGIC ## 6. Recommendations
# MAGIC
# MAGIC 1. **Do not deploy the current model as a clinical predictor.** ROC-AUC ≈ 0.5 means the model cannot rank patients by risk; any apparent accuracy is an artefact of the class imbalance.
# MAGIC 2. **Enrich the feature set — this is the highest-impact action.** Add longitudinal and clinical depth the current snapshot lacks: laboratory results and their trends, diagnosis codes and comorbidity burden, medication information, discharge destination, Emergency Department visits and the timing of prior admissions, and social-determinant variables. The correlations and mutual-information results show the current nine predictors are exhausted. :citation[notebook_cell.f0c1ff0f-690b-4f8f-8816-16584b4824ec]
# MAGIC 3. **If an interim model is used, treat it as a triage flag, not a diagnosis.** Weighted Logistic Regression's operating point (precision 0.28, recall 0.48) is suited to flagging a review list, and the decision threshold should be tuned to the care team's review capacity rather than fixed at 0.5.
# MAGIC 4. **Evaluate with ranking metrics and per-class recall — never accuracy alone.** This project's most instructive result is that three models scored 71.2% accuracy while missing every readmission. :citation[notebook_cell.d62110f5-20b2-456a-8479-8791ede8d19a] Report ROC-AUC and precision–recall AUC alongside the confusion matrix for any future iteration.
# MAGIC 5. **Tune properly and validate robustly.** Apply hyperparameter tuning with cross-validation (a single 80/20 split on 600 test patients makes F1 sensitive to a handful of patients), test resampling techniques such as SMOTE alongside class weighting, and benchmark stronger boosted ensembles (e.g. XGBoost, LightGBM).
# MAGIC 6. **Validate on independent data before any pilot.** Test on an out-of-time cohort or a different facility, and involve clinical stakeholders in reviewing false-negative and false-positive patterns before any operational use.
# MAGIC
# MAGIC ## 7. Limitations
# MAGIC
# MAGIC The analysis uses a single 3,000-record snapshot with nine modelled predictors, one random 80/20 split, and no time dimension for post-discharge follow-up. With a 28.9% positive rate, test-set metrics rest on 173 readmissions, so small metric differences between models are not reliable. These limitations do not weaken the central finding — near-chance discrimination was consistent across all ten experiments — but they do mean any improved model should be re-validated on larger, richer data.
# MAGIC
# MAGIC ## Conclusion
# MAGIC
# MAGIC The project delivers a clear, well-supported insight: with the information currently recorded, hospital readmission in this cohort cannot be predicted — not because the modelling was flawed (the pipeline was methodologically careful, and the class-weighting experiment correctly diagnosed the imbalance) but because the data lacks the clinical signals that drive readmission. The path forward is data enrichment first, honest ranking-based evaluation second, and cautious triage-style deployment only after independent validation.
