# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "seaborn",
# ]
# ///
# MAGIC %md
# MAGIC Step 1: Import Necessary Dependencies
# MAGIC In this step, we will import the necessary libraries such as:
# MAGIC
# MAGIC - For Linear Algebra: Numpy
# MAGIC - For Data Preprocessing, and CSV File I/O: Pandas
# MAGIC - For Model Building and Evaluation: Scikit-Learn
# MAGIC - For Data Visualization: Matplotlib, and Seaborn, etc.

# COMMAND ----------

# DBTITLE 1,Install seaborn
# MAGIC %pip install seaborn

# COMMAND ----------

# MAGIC %md
# MAGIC Task 1 — Data preprocessing and cleanup

# COMMAND ----------

# MAGIC %md
# MAGIC Loads the libraries :
# MAGIC
# MAGIC - pandas (tables),
# MAGIC - NumPy (maths),
# MAGIC - Matplotlib/Seaborn (charts),
# MAGIC - SciPy (statistical tests),
# MAGIC - scikit-learn (modelling)

# COMMAND ----------

# DBTITLE 1,Load the dataset
import pandas as pd, numpy as np
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay,
    PrecisionRecallDisplay)


# COMMAND ----------

# MAGIC %md
# MAGIC Data Ingestion

# COMMAND ----------

file_path = "workspace.default.patient_readmission_data_"

#The table is loaded from Unity Catalog into a DataFrame called df. The head() command shows the first five admissions
df = spark.table(file_path).toPandas()

print("Rows and columns:", df.shape)
display(df.head())

# COMMAND ----------

# MAGIC %md
# MAGIC the dataset has 3000 rows and 10 columns

# COMMAND ----------

# MAGIC %md
# MAGIC Step 2: Study the Data

# COMMAND ----------

# DBTITLE 1,Inspect the columns and data types

#This helps you see whether columns are numeric or text and summarises the data. For example, age should be numeric, while gender should be categorical.

df.info()

display(df.describe(include="all").T)

# COMMAND ----------

# MAGIC %md
# MAGIC A non-null count of 3000 on every row means nothing is missing. This helps you see whether columns are numeric or text and summarises the data. For example, age should be numeric, while gender should be categorical. As shown in the dataset we have 7 Integer colums and 3 objects which are categorical

# COMMAND ----------

#checking the number of null values on the dataset
df.isnull().sum()

# COMMAND ----------

# DBTITLE 1,Check missing values and duplicates

#We check for missing data and duplicates before making changes. If you find none, record that in your report rather than inventing cleaning work.
print("Missing values by column:")
display(df.isna().sum())

print("Fully duplicated rows:", df.duplicated().sum())
print("Duplicate Patient IDs:", df["Patient ID"].duplicated().sum())

# COMMAND ----------

# MAGIC %md
# MAGIC We check for missing data and duplicates before making changes and record the findings in the records than inventing clean work.

# COMMAND ----------

# Check and print the number of fully duplicated rows
duplicate_count = df.duplicated().sum()
print(f"Fully duplicated rows: {duplicate_count}")

# COMMAND ----------

#checking the count on fully duplicated Patient ID's
id_col = "Patient_ID" if "Patient_ID" in df.columns else "Patient ID"
duplicate_ids = df[id_col].duplicated().sum()
print(f"Duplicate Patient IDs: {duplicate_ids}")

# COMMAND ----------

path = "workspace.default.patient_readmission_data_"
df = spark.table(path).toPandas()

# rename columns 
df.columns = df.columns.str.strip().str.replace(" ", "_")

print(df.shape)
print(df.dtypes)
display(df.head())
display(df.describe(include="all"))

# COMMAND ----------

# MAGIC %md
# MAGIC Exploring Data

# COMMAND ----------

# DBTITLE 1,Check categories and valid ranges
#The brief gives expected ranges for the numeric fields. This code identifies records outside those ranges; it does not automatically delete them

print("Gender values:", df["Gender"].unique())


# COMMAND ----------

print("Readmission values:", df["Readmission"].unique())

# COMMAND ----------

print("Admission Type values:", df["Admission_Type"].unique())

# COMMAND ----------

valid_ranges = {
    "Age": (18, 89),
    "Length_of_Stay": (1, 29),
    "Number_of_Diagnoses": (1, 9),
    "Blood_Pressure": (60, 179),
    "Blood_Sugar_Levels": (51, 199),
    "Previous_Admissions": (0, 4)
}

for col, (minimum, maximum) in valid_ranges.items():
    invalid = df[~df[col].between(minimum, maximum)]
    print(col, "invalid records:", len(invalid))

# COMMAND ----------

#This removes unnecessary spaces and standardises capitalisation. 
df["Gender"] = df["Gender"].astype("string").str.strip().str.title()

df["Admission_Type"] = (
    df["Admission_Type"].astype("string").str.strip().str.title()
)

df["Readmission"] = df["Readmission"].astype("string").str.strip().str.title()

print("Gender:", df["Gender"].unique())
print("Admission Type:", df["Admission_Type"].unique())
print("Readmission:", df["Readmission"].unique())

# COMMAND ----------

# check spelling / case / spaces
print("Duplicate Patient IDs:", df["Patient_ID"].duplicated().sum())

for col in ["Gender", "Admission_Type", "Readmission"]:
    print(col, df[col].unique()) 

# COMMAND ----------

  # compare with the ranges in the brief
  print(df.describe().loc[["min", "max"]]) 

# COMMAND ----------

#This acts as a filter on the summary statistics. Instead of showing all eight rows of data generated by .describe(), it uses label-based indexing to extract and display only the "min" and "max" rows

num_cols = ["Age", "Length_of_Stay", "Number_of_Diagnoses",
            "Blood_Pressure", "Blood_Sugar_Levels", "Previous_Admissions"]

display(df[num_cols].describe().loc[["min", "max"]])

# COMMAND ----------

# DBTITLE 1,clean text labels
before = {"rows": len(df), 
          "missing": int(df.isna().sum().sum()), "duplicates": int(df.duplicated().sum())}

for col in ["Gender", "Admission_Type", "Readmission"]:
    df[col] = df[col].str.strip().str.title()

df = df.drop_duplicates()

# COMMAND ----------

after = {"rows": len(df),
          "missing": int(df.isna().sum().sum()), 
          "duplicates": int(df.duplicated().sum())}
print(pd.DataFrame([before, after],
                    index=["before", "after"]))

# COMMAND ----------

print("Admission Type values:", df["Admission Type"].unique())

sns.countplot(data=df, x="Admission Type")
plt.title("Distribution of Admission Types")
plt.xlabel("Admission Type")
plt.ylabel("Number of admissions")
plt.tight_layout()
plt.show()

counts = df["Admission Type"].value_counts()
percentages = (counts / len(df) * 100).round(2)
display(pd.DataFrame({"Count": counts, "Percentage": percentages}))


# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Admission Type distribution
# MAGIC
# MAGIC Admissions are almost evenly split between Elective (1,563; 52.1%) and Emergency (1,437; 47.9%).
# MAGIC Both categories are well represented, so Admission_Type can be one-hot encoded without a rare-category problem.

# COMMAND ----------

# DBTITLE 1,Gender distribution chart
print("Gender values:", df["Gender"].unique())

sns.countplot(data=df, x="Gender")
plt.title("Distribution of Genders")
plt.xlabel("Gender")
plt.ylabel("Number of admissions")
plt.tight_layout()
plt.show()

counts = df["Gender"].value_counts()
percentages = (counts / len(df) * 100).round(2)
display(pd.DataFrame({"Count": counts, "Percentage": percentages}))

# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Gender distribution
# MAGIC
# MAGIC Male patients account for 1,555 admissions (51.83%) and Female patients for 1,445 (48.17%).
# MAGIC The split is nearly even, so Gender is balanced in the data and needs no rebalancing before modelling.

# COMMAND ----------

print("Readmission values:", df["Readmission"].unique())

sns.countplot(data=df, x="Readmission")
plt.title("Distribution of Readmission Values")
plt.xlabel("Readmitted within 30 days")
plt.ylabel("Number of admissions")
plt.tight_layout()
plt.show()

counts = df["Readmission"].value_counts()
percentages = (counts / len(df) * 100).round(2)
display(pd.DataFrame({"Count": counts, "Percentage": percentages}))



# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Readmission (target) distribution
# MAGIC
# MAGIC The target is imbalanced: 2,134 admissions (71.13%) were not readmitted, versus 866 (28.87%) that were.
# MAGIC Accuracy alone would be misleading — a model that predicts "No" for everyone would already score about 71%. Precision, recall and AUC are better metrics to watch.
# MAGIC The train/test split already uses stratify=y, which preserves this ratio in both sets (about 71/29).

# COMMAND ----------

# MAGIC %md
# MAGIC Understanding numerial data

# COMMAND ----------

numeric_columns = ["Age", "Length_of_Stay", "Number_of_Diagnoses",
                  "Blood_Pressure", "Blood_Sugar_Levels", "Previous_Admissions"]
df[numeric_columns].describe()

# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Numerical data
# MAGIC
# MAGIC All six numeric columns have 3,000 complete values (no missing data), and every min/max sits inside the valid ranges from the brief, so there are no impossible values.
# MAGIC Age averages about 53 years (median 53, range 18–89) with a wide, even spread across the full adult range (quartiles 35 and 72).
# MAGIC Length_of_Stay averages about 15 days (range 1–29) and Blood_Sugar_Levels about 134 (range 51–199) — both spread broadly rather than clustering.
# MAGIC Previous_Admissions averages about 2 per patient (range 0–4), meaning most patients have some prior admission history.

# COMMAND ----------

#The IQR rule (or 1.5 × IQR rule) identifies potential outliers in a data set by setting lower and upper boundaries outside the middle 50% of the data

num_cols = ["Age", "Length_of_Stay", "Number_of_Diagnoses",
            "Blood_Pressure", "Blood_Sugar_Levels", "Previous_Admissions"]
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
# MAGIC No outliers were detected in any of the six numeric columns: every column has 0 records outside the 1.5 × IQR fences.
# MAGIC The box plots confirm this — whiskers span the full min–max ranges with no individual points beyond them.
# MAGIC Together with the earlier valid-ranges check, the data appears pre-cleaned or synthetically generated, so no outlier treatment (removal or capping) is needed before modelling.

# COMMAND ----------

# DBTITLE 1,encode target and split (split before scaling)
df["Readmission_Flag"] = (df["Readmission"] == "Yes").astype(int)

X = df.drop(columns=["Patient_ID", "Readmission", "Readmission_Flag"])
y = df["Readmission_Flag"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

print(X_train.shape, X_test.shape)
print("Train balance:\n", y_train.value_counts(normalize=True))
print("Test balance:\n", y_test.value_counts(normalize=True))

# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Target encoding and split
# MAGIC
# MAGIC The target is encoded as Readmission_Flag (1 = Yes, 0 = No), and Patient_ID, Readmission and Readmission_Flag are all excluded from the features, leaving 8 predictor columns.
# MAGIC The 80/20 split gives 2,400 training and 600 test admissions (2,400 + 600 = 3,000, matching the full dataset).
# MAGIC stratify=y preserves the 71/29 class ratio almost exactly in both sets (71.1/28.9 train vs 71.2/28.8 test), so no information about class balance is lost to the split.
# MAGIC random_state=42 makes the split reproducible on every rerun.

# COMMAND ----------

# DBTITLE 1,Split the data before fitting preprocessing
#This creates a training set and a held-out test set while preserving the approximate proportion of readmissions in both. With 3,000 rows and an 80/20 split, you should have 2,400 training rows and 600 test rows.

from sklearn.model_selection import train_test_split

numeric_features = [
    "Age",
    "Length_of_Stay",
    "Number_of_Diagnoses",
    "Blood_Pressure",
    "Blood_Sugar_Levels",
    "Previous_Admissions"
]

categorical_features = ["Gender", "Admission_Type"]
feature_columns = numeric_features + categorical_features

X = df[feature_columns].copy()
y = df["Readmission"].map({"No": 0, "Yes": 1})

if y.isna().any():
    raise ValueError("Unexpected Readmission label. Check the labels in Step 4.")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))



# COMMAND ----------

print("Training target proportions:")
display(y_train.value_counts(normalize=True))



# COMMAND ----------

# DBTITLE 1,Build the preprocessing pipeline
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

print("Preprocessing pipeline created.")

#The median fills missing numeric values if any appear in future data.
#The most frequent category fills missing categorical values.
#One-hot encoding converts categories into numerical features.
#Standard scaling puts numeric features on comparable scales.
#The pipeline ensures that the imputer, scaler and encoder are fitted using training data when the model is trained.

# COMMAND ----------

# MAGIC %md
# MAGIC Task 2 — Exploratory data analysis

# COMMAND ----------

# DBTITLE 1,Check the balance of the target
eda = X_train.copy()
eda["Readmission"] = y_train.map({0: "No", 1: "Yes"})

target_counts = eda["Readmission"].value_counts()
target_percentages = eda["Readmission"].value_counts(normalize=True) * 100

display(pd.DataFrame({
    "Number of admissions": target_counts,
    "Percentage": target_percentages.round(2)
}))

sns.countplot(data=eda, x="Readmission")
plt.title("Figure 1: Distribution of 30-Day Readmission")
plt.xlabel("Readmitted within 30 days")
plt.ylabel("Number of admissions")
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Figure 1: Readmission count (training set)
# MAGIC
# MAGIC For every 100 patients in the training data, about 71 did not come back and about 29 did. So being readmitted is the less common outcome.
# MAGIC This matters when we judge the models later: always guessing "no readmission" would already be right 7 times out of 10. So a useful model has to do better than 71% accuracy to prove it learned anything.
# MAGIC The averages for the training patients look just like the full dataset (age around 54, stays around 15 days, about 2 previous admissions), so the training set is a fair sample — nothing odd happened in the split.

# COMMAND ----------

# DBTITLE 1,Plot numeric distributions
numeric_columns = numeric_features

eda[numeric_columns].hist(
    figsize=(14, 10),
    bins=20,
    edgecolor="black"
)

plt.suptitle("Figure 2: Distributions of Numeric Patient Variables")
plt.tight_layout()
plt.show()

# COMMAND ----------

# DBTITLE 1,Compare readmission rates by category
gender_data = X_train[["Gender"]].copy()
gender_data["Readmission"] = y_train

gender_data["Readmission"] = gender_data["Readmission"].map(
    {0: "No", 1: "Yes"}
)

gender_rates = (
    gender_data.assign(Readmitted=gender_data["Readmission"].eq("Yes"))
    .groupby("Gender")["Readmitted"]
    .mean()
    .mul(100)
    .reset_index(name="Readmission rate (%)")
)

sns.barplot(data=gender_rates, x="Gender", y="Readmission rate (%)")
plt.title("Figure 3: Readmission Rate by Gender")
plt.ylabel("Readmission rate (%)")
plt.xlabel("Gender")
plt.tight_layout()
plt.show()

display(gender_rates.round(2))

# COMMAND ----------

# DBTITLE 1,Compare readmission rates by Admission Type
admission_data = X_train[["Admission_Type"]].copy()
admission_data["Readmitted"] = y_train.eq(1).to_numpy()

admission_rates = (
    admission_data.groupby("Admission_Type")["Readmitted"]
    .mean()
    .mul(100)
    .reset_index(name="Readmission rate (%)")
)

sns.barplot(
    data=admission_rates,
    x="Admission_Type",
    y="Readmission rate (%)"
)
plt.title("Figure 4: Readmission Rate by Admission Type")
plt.ylabel("Readmission rate (%)")
plt.xlabel("Admission Type")
plt.tight_layout()
plt.show()

display(admission_rates.round(2))

# COMMAND ----------

# DBTITLE 1,Compare numeric variables by outcome
plot_data = X_train.copy()
plot_data["Readmission"] = y_train.map({0: "No", 1: "Yes"})

for col in ["Age", "Length of Stay", "Previous Admissions"]:
    plt.figure(figsize=(7, 4))
    sns.boxplot(data=plot_data, x="Readmission", y=col)
    plt.title(f"Figure: {col} by Readmission Outcome")
    plt.xlabel("Readmitted within 30 days")
    plt.ylabel(col)
    plt.tight_layout()
    plt.show()

# COMMAND ----------

fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, c in zip(axes.ravel(), num_cols):
    sns.histplot(X_train[c], bins=20, ax=ax)
    ax.set_title(c); ax.set_ylabel("Count")
plt.suptitle("Figure 2: Distribution of numeric variables")
plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Figure 2: Distribution of numeric variables
# MAGIC
# MAGIC None of the six numeric measures pile up in one place or have strange gaps — patient ages, stay lengths, blood pressure, blood sugar, number of diagnoses and previous admissions are all spread fairly evenly across their realistic ranges.
# MAGIC In everyday terms: the training set contains a natural mix of patients — young and old, short stays and long stays, mild and complex cases — rather than one dominant type.
# MAGIC Because the values are evenly spread, there are no extreme spikes to distort the models, and no single "typical patient" the data is biased towards.

# COMMAND ----------

# DBTITLE 1,readmission rate by category
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, c in zip(axes, ["Gender", "Admission_Type", "Number_of_Diagnoses", "Previous_Admissions"]):
    df.groupby(c)["Readmission_Flag"].mean().plot(kind="bar", ax=ax)
    ax.set_title(f"Readmission rate by {c}"); ax.set_ylabel("Rate")
plt.suptitle("Figure 3: Readmission rate by group")
plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Figure 3: Readmission rate by group
# MAGIC
# MAGIC The differences between groups are small. Men come back slightly more often than women (about 30% vs 28%), and elective patients slightly more often than emergency ones (about 30% vs 27%).
# MAGIC As the number of diagnoses grows, the readmission rate edges up (from about 25% to 33%), and previous admissions show a similar mild pattern (27% to 31%).
# MAGIC In plain terms: no single factor on its own strongly separates patients who come back from patients who don't. The groups overlap heavily, so the models will need to combine several weak signals — which is a realistic but harder prediction problem.

# COMMAND ----------

fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, c in zip(axes, ["Age", "Length_of_Stay", "Blood_Pressure", "Blood_Sugar_Levels"]):
    sns.boxplot(x="Readmission_Flag", y=c, data=df, ax=ax)
    ax.set_xlabel("Readmitted (0 = No, 1 = Yes)")
plt.suptitle("Figure 4: Numeric variables by readmission outcome")
plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Figure 4: Numeric variables by readmission outcome
# MAGIC
# MAGIC For every measurement, the boxes for patients who came back (1) and patients who did not (0) sit at almost the same height. Their medians, spreads and ranges overlap almost completely.
# MAGIC In plain language: on paper, a patient who gets readmitted looks statistically like one who doesn't — no single measurement visibly separates the two groups.
# MAGIC This tells us any useful prediction will have to come from subtle combinations of factors rather than one obvious red flag.

# COMMAND ----------

# MAGIC %md
# MAGIC Understanding Numerical Data by creating a correlation matrix

# COMMAND ----------

plt.figure(figsize=(8, 6))
sns.heatmap(df[num_cols + ["Readmission_Flag"]].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Figure 5: Correlation matrix")
plt.show()

#class balance, which variables look related to the outcome and how strongly, and any redundant pairs. Don’t call a correlation of about 0.03 a “relationship”.

# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Figure 5: Correlation matrix
# MAGIC
# MAGIC Every correlation between a measurement and readmission is essentially zero — the closest is Age at about 0.03, and as the brief warns, that is not a relationship worth calling one.
# MAGIC No two measurements tell the same story either: the strongest pair (Length_of_Stay and Number_of_Diagnoses) is only about 0.03, so there are no redundant columns to drop.
# MAGIC In plain terms: none of these numbers, alone or in pairs, meaningfully drives readmission. Combined with the small group differences in Figure 3, we should expect the models to find only modest signal — and we should be careful not to over-claim any single factor as a cause of readmission.
# MAGIC Gender and Admission Type are deliberately left out of this matrix because correlation only works on numbers — they are text categories. Their link to readmission is measured the proper way instead: group rates in Figure 3 and a chi-square test in Task 3 (Gender p = 0.31, well within chance).

# COMMAND ----------

# DBTITLE 1,Explore numeric correlations
correlation_data = X_train[numeric_features].copy()

plt.figure(figsize=(10, 7))
sns.heatmap(
    correlation_data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Figure 5: Correlation Between Numeric Predictors")
plt.tight_layout()
plt.show()

# COMMAND ----------

# DBTITLE 1,Summarise the numeric data
display(X_train[numeric_features].describe().T)

# COMMAND ----------

# DBTITLE 1,Summarise the numeric data
eda[numeric_columns].describe()

# COMMAND ----------

# MAGIC %md
# MAGIC **Previous Admissions**: Most patients have been here before. The average patient has been admitted roughly 2 times previously. 
# MAGIC **Length of Stay**: Patients stay in the hospital for an average of 15 days

# COMMAND ----------

import pandas as pd

# 1. (Optional) Recreating the summary data DataFrame for context
# Replacing this with actual DataFrame variable name, e.g., df = eda[numeric_columns]
columns = ['Age', 'Length of Stay', 'Number of Diagnoses', 'Blood Pressure', 'Blood Sugar Levels', 'Previous Admissions']

# 2. This Automatically find and count outliers using the IQR rule
print("--- OUTLIER ANALYSIS ---")

outlier_counts = {}

for col in columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    
    # Define bounds
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Filter outliers
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    outlier_counts[col] = len(outliers)
    
    print(f"{col}: Found {len(outliers)} outliers (Limits: {lower_bound:.1f} to {upper_bound:.1f})")



# COMMAND ----------

# MAGIC %md
# MAGIC Task 3 — Feature selection

# COMMAND ----------

# MAGIC %md
# MAGIC Feature Selection involves identifying and choosing the most relevant variables (features) from your dataset to build efficient, accurate, and interpretable machine learning models.

# COMMAND ----------

# MAGIC %md
# MAGIC Common Techniques:
# MAGIC
# MAGIC - Correlation (numerical data): Pearson, Spearman correlation.
# MAGIC - Chi-Square Test (categorical features, classification problems).
# MAGIC - Mutual Information (classification and regression).

# COMMAND ----------

df["Readmission"] = df["Readmission"].map({
    "Yes": 1,
    "No": 0
})

#Convert Readmission into numerical values

numerical_df = df.select_dtypes(include=["int64", "float64"])

# COMMAND ----------

correlation_matrix = numerical_df.corr(method="pearson")
display(correlation_matrix)

# COMMAND ----------

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Pearson Correlation Matrix")
plt.show()

# COMMAND ----------

target_correlation = correlation_matrix["Readmission"]

display(target_correlation.sort_values(ascending=False))
#we want to know which features are associated with the target variable.

# COMMAND ----------

# DBTITLE 1,Identify weak and strong correlations
weak_features = target_correlation[
    target_correlation.abs() < 0.10
]

strong_features = target_correlation[
    target_correlation.abs() >= 0.30
]

print("Weakly correlated features:")
display(weak_features)

print("Strongly correlated features:")
display(strong_features)

# COMMAND ----------

# MAGIC %md
# MAGIC The Pearson correlation analysis was used to examine the linear relationship between the numerical features and the Readmission target variable. Features with correlation values close to zero showed weak linear associations with readmission. Previous Admissions and Number of Diagnoses were examined as potentially important predictors because of their observed correlations. Age and Gender were also evaluated to determine their statistical contribution.
# MAGIC
# MAGIC Features were not removed based on correlation alone. Further feature selection and model performance testing were used to determine which variables should be retained.

# COMMAND ----------

# DBTITLE 1,display candidate features
numerical_column = df[num_cols + ["Readmission"]]
features = numerical_column.drop("Readmission", axis=1)
y = numerical_column["Readmission"]
display(num_cols + ["Gender", "Admission_Type"])

print("numerical_column — first 5 rows:")
display(numerical_column.head())

print("features — first 5 rows:")
display(features.head())

print("y — target values:")
display(y.value_counts())

# COMMAND ----------

# DBTITLE 1,X and y for feature importance
# Readmission_Flag is a copy of the target and Patient_ID is only an identifier — both must be
# excluded, otherwise the models "cheat" by seeing the answer (target leakage).
X = df.drop(columns=["Readmission", "Readmission_Flag", "Patient_ID"])

y = df["Readmission"]

# COMMAND ----------

X = pd.get_dummies(X, drop_first=True)

# COMMAND ----------

# DBTITLE 1,Test numeric features
from scipy.stats import mannwhitneyu

test_data = X_train.copy()
test_data["target"] = y_train

numeric_test_results = []

for col in numeric_features:
    no_group = test_data.loc[test_data["target"] == 0, col]
    yes_group = test_data.loc[test_data["target"] == 1, col]

    statistic, p_value = mannwhitneyu(
        no_group,
        yes_group,
        alternative="two-sided"
    )

    numeric_test_results.append({
        "Feature": col,
        "No median": no_group.median(),
        "Yes median": yes_group.median(),
        "U statistic": statistic,
        "p-value": p_value
    })

numeric_tests = pd.DataFrame(numeric_test_results)
display(numeric_tests.round(4))

# COMMAND ----------

# DBTITLE 1,Testing categorical features
from scipy.stats import chi2_contingency

categorical_test_results = []

for col in categorical_features:
    table = pd.crosstab(X_train[col], y_train)
    chi2, p_value, dof, expected = chi2_contingency(table)

    categorical_test_results.append({
        "Feature": col,
        "Chi-square": chi2,
        "Degrees of freedom": dof,
        "p-value": p_value
    })

categorical_tests = pd.DataFrame(categorical_test_results)
display(categorical_tests.round(4))

# COMMAND ----------

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X, y)

# COMMAND ----------

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

# COMMAND ----------

# DBTITLE 1,sort feature importance
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

display(feature_importance)

# COMMAND ----------

# DBTITLE 1,Visualise feature Importance
plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.show()

# COMMAND ----------

# DBTITLE 1,Calculating mutual information
from sklearn.feature_selection import mutual_info_classif

mi_preprocessor = preprocessor.fit(X_train)

X_train_transformed = mi_preprocessor.transform(X_train)
transformed_names = mi_preprocessor.get_feature_names_out()

mi_scores = mutual_info_classif(
    X_train_transformed,
    y_train,
    random_state=42
)

mi_results = pd.DataFrame({
    "Feature": transformed_names,
    "Mutual information": mi_scores
}).sort_values("Mutual information", ascending=False)

display(mi_results)

#Mutual information estimates how much information each transformed feature provides about the target, including some non-linear relationships. A score near zero suggests little detected information by this measure; it does not prove that a variable is useless

# COMMAND ----------

# DBTITLE 1,Examining Random Forest feature importance
from sklearn.ensemble import RandomForestClassifier

importance_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

importance_model.fit(X_train, y_train)

rf = importance_model.named_steps["classifier"]
names = importance_model.named_steps["preprocessor"].get_feature_names_out()

importance_results = pd.DataFrame({
    "Feature": names,
    "Importance": rf.feature_importances_
}).sort_values("Importance", ascending=False)

display(importance_results)

plt.figure(figsize=(9, 5))
sns.barplot(
    data=importance_results.head(10),
    x="Importance",
    y="Feature"
)
plt.title("Figure 6: Top 10 Random Forest Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

#These scores show how the fitted forest used its features. They are not causal effects, and importance can be divided across related features.

# COMMAND ----------

def classify_importance(score):

    if score >= 0.15:
        return "High Significance"

    elif score >= 0.05:
        return "Moderate Significance"

    else:
        return "Very Low Significance"

# COMMAND ----------

feature_importance["Significance"] = feature_importance[
    "Importance"
].apply(classify_importance)

display(feature_importance)

# COMMAND ----------

# DBTITLE 1,Create a keep/drop decision table
decision_table = pd.DataFrame({
    "Feature": [
        "Patient ID",
        "Age",
        "Gender",
        "Admission Type",
        "Length of Stay",
        "Number of Diagnoses",
        "Blood Pressure",
        "Blood Sugar Levels",
        "Previous Admissions"
    ],
    "Initial decision": [
        "Drop",
        "Review evidence",
        "Review evidence",
        "Review evidence",
        "Review evidence",
        "Review evidence",
        "Review evidence",
        "Review evidence",
        "Review evidence"
    ],
    "Reason": [
        "Identifier, not a meaningful predictor",
        "Assess statistical and clinical relevance",
        "Assess relevance and fairness implications",
        "Assess relevance to readmission",
        "Assess relevance and timing of availability",
        "Assess relevance and redundancy",
        "Assess relevance and data quality",
        "Assess relevance and data quality",
        "Assess relevance to prior healthcare use"
    ]
})

display(decision_table)

# COMMAND ----------

# DBTITLE 1,Feature Important decision
feature_importance["Decision"] = feature_importance[
    "Significance"
].apply(
    lambda x: "Keep" if x != "Very Low Significance" else "Review"
)

display(feature_importance)

# COMMAND ----------

# MAGIC %md
# MAGIC The four strongest are Blood Sugar Levels (0.206), Blood Pressure (0.205), Age (0.189) and Length of Stay (0.164); the two categorical flags carry the least (Admission Type 0.030, Gender 0.027) — the same broad order as the chi-square tests and the permutation importance in Figure 6.

# COMMAND ----------

# MAGIC %md
# MAGIC Task 4 — Model building

# COMMAND ----------

# DBTITLE 1,The baseline model
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

baseline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DummyClassifier(strategy="most_frequent"))
])

baseline_scores = cross_val_score(
    baseline,
    X_train,
    y_train,
    cv=cv,
    scoring="roc_auc"
)

print("Baseline ROC-AUC mean:", round(baseline_scores.mean(), 3))
print("Baseline ROC-AUC standard deviation:", round(baseline_scores.std(), 3))

#Cross-validation divides the training data into five parts. Each part is held out once while the model is trained on the others. The mean and standard deviation show average performance and how much it varies across folds.

# COMMAND ----------

# DBTITLE 1,Comparing three models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42
    )
}

cv_results = []

for name, classifier in models.items():
    candidate = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    scores = cross_val_score(
        candidate,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc"
    )

    cv_results.append({
        "Model": name,
        "Mean ROC-AUC": scores.mean(),
        "Standard deviation": scores.std()
    })

cv_table = pd.DataFrame(cv_results).sort_values(
    "Mean ROC-AUC",
    ascending=False
)

display(cv_table.round(3))

# COMMAND ----------

# DBTITLE 1,Tuning Logistic Regression
from sklearn.model_selection import GridSearchCV

logistic_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

logistic_grid = {
    "classifier__C": [0.01, 0.1, 1, 10]
}

logistic_search = GridSearchCV(
    logistic_pipeline,
    param_grid=logistic_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1
)

logistic_search.fit(X_train, y_train)

print("Best logistic parameters:", logistic_search.best_params_)
print("Best logistic CV ROC-AUC:", round(logistic_search.best_score_, 3))

#C controls the strength of regularisation. The grid search tests the specified values using cross-validation on the training set

# COMMAND ----------

# DBTITLE 1,Tuning Random Forest
forest_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        class_weight="balanced",
        random_state=42
    ))
])

forest_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [5, 8, None],
    "classifier__min_samples_leaf": [5, 10]
}

forest_search = GridSearchCV(
    forest_pipeline,
    param_grid=forest_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1
)

forest_search.fit(X_train, y_train)

print("Best forest parameters:", forest_search.best_params_)
print("Best forest CV ROC-AUC:", round(forest_search.best_score_, 3))

#This searches 12 combinations of tree count, maximum depth and minimum leaf size. Limiting depth and requiring more observations in a leaf can help control overfitting.

# COMMAND ----------

# DBTITLE 1,Choosing the final model
tuned_models = {
    "Logistic Regression": logistic_search.best_estimator_,
    "Random Forest": forest_search.best_estimator_
}

tuned_results = pd.DataFrame([
    {
        "Model": name,
        "Best CV ROC-AUC": search.best_score_,
        "Best parameters": search.best_params_
    }
    for name, search in [
        ("Logistic Regression", logistic_search),
        ("Random Forest", forest_search)
    ]
]).sort_values("Best CV ROC-AUC", ascending=False)

display(tuned_results)

best_name = max(
    tuned_models,
    key=lambda name: (
        logistic_search.best_score_
        if name == "Logistic Regression"
        else forest_search.best_score_
    )
)

final_model = tuned_models[best_name]

print("Selected model:", best_name)

# COMMAND ----------

# DBTITLE 1,chi-square (categoricals) and t-test + effect size (numerics)
rows = []
for c in ["Gender", "Admission_Type"]:
    chi2, p, _, _ = stats.chi2_contingency(pd.crosstab(X_train[c], y_train))
    rows.append({"feature": c, "test": "chi-square", "statistic": chi2, "p_value": p})



stat_results = pd.DataFrame(rows)
display(stat_results.round(4))

# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Chi-square tests (categorical features)
# MAGIC
# MAGIC Neither Gender (p = 0.31) nor Admission Type (p = 0.11) shows a statistically meaningful link with readmission — both p-values sit well above the usual 0.05 threshold.
# MAGIC In plain language: whether a patient is male or female, or came in electively rather than as an emergency, does not meaningfully change the chance of coming back. The small rate gaps seen in Figure 3 are within what chance alone would produce.

# COMMAND ----------

for c in num_cols:
    a = X_train.loc[y_train == 1, c]; b = X_train.loc[y_train == 0, c]
    t, p = stats.ttest_ind(a, b, equal_var=False)
    d = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)   # Cohen's d = effect size
    rows.append({"feature": c, "test": "t-test", "statistic": t, "p_value": p, "effect_size_d": d})

stat_results = pd.DataFrame(rows)
display(stat_results.round(4))

# COMMAND ----------

# MAGIC %md
# MAGIC Observations — T-tests with effect size (numeric features)
# MAGIC
# MAGIC On every numeric measurement, readmitted and non-readmitted patients are statistically indistinguishable: all p-values range from 0.22 to 0.91, far above the 0.05 threshold.
# MAGIC The effect sizes are tiny — Cohen's d is at most 0.06 (Age), with the rest around 0.01–0.05. For context, 0.2 is considered a small effect, so these are negligible.
# MAGIC In plain language: no single feature passes a statistical test for a link with readmission. Combined with the chi-square results above, this confirms the EDA story — the models will have to look for subtle combinations of factors, and we should expect only modest predictive power.

# COMMAND ----------

X_enc = pd.get_dummies(X_train, columns=["Gender", "Admission_Type"], drop_first=True)

mi = pd.Series(mutual_info_classif(X_enc, y_train, random_state=42), index=X_enc.columns)

rf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42,
                            class_weight="balanced").fit(X_enc, y_train)
perm = permutation_importance(rf, X_enc, y_train, n_repeats=10, random_state=42, scoring="roc_auc")
perm_imp = pd.Series(perm.importances_mean, index=X_enc.columns)

importance = pd.DataFrame({"mutual_info": mi, "perm_importance": perm_imp}).sort_values("perm_importance")
display(importance.round(4))

importance["perm_importance"].plot(kind="barh", figsize=(7, 4))
plt.title("Figure 6: Permutation importance (training set)")
plt.xlabel("Drop in ROC-AUC when shuffled")
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Figure 6: Mutual information and permutation importance
# MAGIC
# MAGIC Permutation importance tells us how much the model's score drops when a feature's values are shuffled. The biggest drop is Blood Sugar Levels (about 0.14 in ROC-AUC), followed by Length of Stay (0.11) — but even the top feature is worth only ~0.14 AUC on a model sitting near the 0.5 coin-flip baseline, so no single feature carries the prediction.
# MAGIC The two categorical dummies rank last (Gender_Male about 0.03, Admission_Type_Emergency about 0.03), which matches the chi-square verdict that Gender and Admission Type carry almost no signal.
# MAGIC Mutual information is essentially zero for most features (highest is Number_of_Diagnoses at only 0.013) — a second, independent method confirming there is barely any one-to-one relationship with readmission.
# MAGIC Reading both methods together with the t-tests and chi-square above: every feature contributes a little, none contributes a lot, so the sensible call is to keep all eight features and let the models look for combinations. One caution: these importances are measured on the training set, where the forest can lean on noise, so treat the ranking as indicative rather than exact.

# COMMAND ----------

#Patient ID is dropped because it is an identifier, not a patient characteristic

final_num = ["Age", "Length_of_Stay", "Number_of_Diagnoses",
             "Blood_Pressure", "Blood_Sugar_Levels", "Previous_Admissions"]   # edit after analysis
final_cat = ["Gender", "Admission_Type"]                                  # edit after analysis
final_features = final_num + final_cat

final_feature_table = pd.DataFrame({
    "Feature": final_features,
    "Type": ["Numeric"] * len(final_num) + ["Categorical"] * len(final_cat),
    "Decision": ["Keep"] * len(final_features)
})

display(final_feature_table)
print(f"Final feature set: {len(final_features)} features "
      f"({len(final_num)} numeric, {len(final_cat)} categorical); Patient ID dropped as an identifier")

# COMMAND ----------

# MAGIC %md
# MAGIC Observations — Final feature set
# MAGIC
# MAGIC The final feature set keeps all eight candidate features: six numeric measurements (Age, Length_of_Stay, Number_of_Diagnoses, Blood_Pressure, Blood_Sugar_Levels, Previous_Admissions) plus the two categorical ones (Gender, Admission_Type).
# MAGIC Patient ID is the only column dropped — it is just an identifier with no clinical meaning, and keeping it would risk the model memorising patients rather than learning patterns.
# MAGIC Why keep everything else? The statistical tests and Figure 6 showed that no single feature is useless either: every one carries at least a little signal, and none is so weak that removing it would simplify the model without losing information.
# MAGIC In plain language: with a weak-signal dataset like this, the safest choice is to let the models weigh all eight factors and find combinations themselves rather than pre-deciding which single factor matters.

# COMMAND ----------

# MAGIC %md
# MAGIC Task 5 — Model evaluation and testing

# COMMAND ----------

baseline_model = DummyClassifier(
    strategy="stratified",
    random_state=42
)

# COMMAND ----------

# DBTITLE 1,Evaluate the final model on the test set
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

final_model.fit(X_train, y_train)

y_probability = final_model.predict_proba(X_test)[:, 1]
y_prediction = (y_probability >= 0.5).astype(int)

metrics = {
    "Accuracy": accuracy_score(y_test, y_prediction),
    "Precision": precision_score(y_test, y_prediction, zero_division=0),
    "Recall": recall_score(y_test, y_prediction, zero_division=0),
    "F1-score": f1_score(y_test, y_prediction, zero_division=0),
    "ROC-AUC": roc_auc_score(y_test, y_probability)
}

display(pd.DataFrame({
    "Metric": list(metrics.keys()),
    "Score": list(metrics.values())
}).round(3))

print(classification_report(
    y_test,
    y_prediction,
    target_names=["Not readmitted", "Readmitted"],
    zero_division=0
))

#Accuracy: How many predictions were correct overall?
#Precision: Of the patients flagged as likely to return, how many actually returned?
#Recall: Of all patients who returned, how many did the model identify?
#F1-score: A balance between precision and recall.
#ROC-AUC: How well the model ranks readmitted patients above non-readmitted patients across thresholds.

# COMMAND ----------

# DBTITLE 1,Compare all ten models on the test set
# ==========================================
# FULL COMPARISON OF THE TEN MODELS ON THE TEST SET
# ==========================================

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)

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

    'Tuned Logistic Regression (C=10)': logistic_search.best_estimator_,

    'Tuned Random Forest (final model)': forest_search.best_estimator_
}

comparison_rows = []

for name, classifier in ten_models.items():

    # Tuned models are already full pipelines
    candidate = classifier if name.startswith('Tuned') else Pipeline([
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

# COMMAND ----------

# DBTITLE 1,Chart the ten-model comparison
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

# DBTITLE 1,ROC curves for the decision tree and final model
# ==========================================
# FIGURE 6: ROC CURVES — DECISION TREE VS FINAL TUNED RANDOM FOREST
# ==========================================

from sklearn.metrics import roc_curve, auc

roc_models = {
    'Decision Tree': Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=20,
            class_weight='balanced',
            random_state=42
        ))
    ]),
    'Tuned Random Forest (final model)': forest_search.best_estimator_
}

plt.figure(figsize=(8, 6))

for name, pipeline in roc_models.items():
    pipeline.fit(X_train, y_train)
    probability = pipeline.predict_proba(X_test)[:, 1]
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probability)
    plt.plot(
        false_positive_rate,
        true_positive_rate,
        label=f'{name} (AUC = {auc(false_positive_rate, true_positive_rate):.3f})'
    )

# Diagonal dashed reference line: chance-level performance
plt.plot([0, 1], [0, 1], 'k--', label='Chance')

plt.title('Figure 6: ROC curves on the test set — decision tree and final tuned random forest')
plt.xlabel('False positive rate')
plt.ylabel('True positive rate')

plt.legend()
plt.tight_layout()
plt.show()

# COMMAND ----------

# DBTITLE 1,Displaying the confusion matrix
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_prediction, labels=[0, 1])

display(pd.DataFrame(
    cm,
    index=["Actual: No", "Actual: Yes"],
    columns=["Predicted: No", "Predicted: Yes"]
))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not readmitted", "Readmitted"]
).plot()

plt.title("Figure 7: Confusion Matrix on the Test Set")
plt.tight_layout()
plt.show()

# COMMAND ----------

# DBTITLE 1,Ploting the ROC curve and precision–recall curve
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay

RocCurveDisplay.from_predictions(y_test, y_probability)
plt.title("Figure 8: ROC Curve on the Test Set")
plt.tight_layout()
plt.show()

PrecisionRecallDisplay.from_predictions(y_test, y_probability)
plt.title("Figure 9: Precision–Recall Curve on the Test Set")
plt.tight_layout()
plt.show()

# COMMAND ----------

# DBTITLE 1,Choosing a decision threshold
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve

oof_probability = cross_val_predict(
    final_model,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_train,
    oof_probability
)

# Prefer the highest precision among thresholds with recall >= 80%
eligible = np.where(recall[:-1] >= 0.80)[0]

if len(eligible) > 0:
    best_index = eligible[np.argmax(precision[eligible])]
    chosen_threshold = thresholds[best_index]
else:
    # If 80% recall is not achievable, choose the best F1 threshold
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )
    chosen_threshold = thresholds[np.argmax(f1_values)]

print("Chosen threshold:", round(chosen_threshold, 3))

# COMMAND ----------

# DBTITLE 1,Prediction threshold
y_prediction_threshold = (
    y_probability >= chosen_threshold
).astype(int)

print("Recall:", round(
    recall_score(y_test, y_prediction_threshold, zero_division=0), 3
))

print("Precision:", round(
    precision_score(y_test, y_prediction_threshold, zero_division=0), 3
))

print("F1-score:", round(
    f1_score(y_test, y_prediction_threshold, zero_division=0), 3
))

# COMMAND ----------

plt.figure(figsize=(8, 5))
plt.plot(thresholds, precision[:-1], label="Precision")
plt.plot(thresholds, recall[:-1], label="Recall")
plt.axvline(
    chosen_threshold,
    linestyle="--",
    label="Chosen threshold"
)
plt.xlabel("Decision threshold")
plt.ylabel("Score")
plt.title("Figure 10: Precision and Recall by Threshold")
plt.legend()
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC An 80% recall target is an illustrative choice for this exercise, not a clinical standard. A hospital would need to agree on an appropriate target based on resources and patient-safety considerations.

# COMMAND ----------

# DBTITLE 1,Checking for overfitting
# Overfitting happens when a model performs well on training data but substantially worse on unseen data.

from sklearn.metrics import roc_auc_score

train_probability = final_model.predict_proba(X_train)[:, 1]
test_probability = final_model.predict_proba(X_test)[:, 1]

train_auc = roc_auc_score(y_train, train_probability)
test_auc = roc_auc_score(y_test, test_probability)

print("Training ROC-AUC:", round(train_auc, 3))
print("Testing ROC-AUC:", round(test_auc, 3))
print("Train-test gap:", round(train_auc - test_auc, 3))

# COMMAND ----------

# MAGIC %md
# MAGIC A large positive gap can indicate overfitting, while a small gap suggests more consistent ranking performance. Neither result alone proves that a model generalises well.

# COMMAND ----------

# DBTITLE 1,Save final model
import joblib

joblib.dump(final_model, "/tmp/patient_readmission_model.joblib")

print("Final model saved.")
