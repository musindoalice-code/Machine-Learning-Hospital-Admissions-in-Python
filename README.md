### Feature Engineering and Correlation Analysis

During data preparation, I converted the original dataset into a format suitable for machine learning.

I removed Patient ID because it was an identifier rather than a meaningful predictive variable. I also converted the Readmission outcome into a binary target and applied one-hot encoding to categorical variables.

After preparation, the modelling dataset contained eight features:

- Age
- Length of Stay
- Number of Diagnoses
- Blood Pressure
- Blood Sugar Levels
- Previous Admissions
- Gender_Male
- Admission Type_Emergency

I also conducted correlation analysis to investigate the relationships between the available features and readmission.

The correlation coefficients were close to zero, indicating weak individual linear relationships with the target variable.

I retained all eight features for the modelling experiments. I did not perform formal feature selection or remove variables based on their correlation scores.

This allowed me to compare the classification models using a consistent set of input features.
