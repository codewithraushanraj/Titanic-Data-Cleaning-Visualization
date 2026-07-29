# ============================================================
# TITANIC DATA CLEANING & VISUALIZATION PROJECT
# PART 1 - DATA LOADING & PREPROCESSING
# ============================================================
import os

print("Current Working Directory:", os.getcwd())
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------
# Create images folder automatically
# ------------------------------------------------------------

if not os.path.exists("images"):
    os.makedirs("images")

# ------------------------------------------------------------
# Load Dataset
# ------------------------------------------------------------

print("="*60)
print("Loading Dataset...")
print("="*60)

df = pd.read_csv("titanic.csv")

print("\nDataset Loaded Successfully!\n")


# ------------------------------------------------------------
# Display Dataset
# ------------------------------------------------------------

print("="*60)
print("FIRST 10 ROWS")
print("="*60)

print(df.head(10))

# ------------------------------------------------------------
# Shape
# ------------------------------------------------------------

print("\nRows and Columns")
print(df.shape)

print("\nTotal Rows :", df.shape[0])
print("Total Columns :", df.shape[1])

# ------------------------------------------------------------
# Columns
# ------------------------------------------------------------

print("\nColumn Names")

for col in df.columns:
    print(col)

# ------------------------------------------------------------
# Dataset Information
# ------------------------------------------------------------

print("\nDataset Information")

print(df.info())

# ------------------------------------------------------------
# Statistical Summary
# ------------------------------------------------------------

print("\nStatistical Summary")

print(df.describe())

# ------------------------------------------------------------
# Missing Values
# ------------------------------------------------------------

print("\nMissing Values")

print(df.isnull().sum())

# ------------------------------------------------------------
# Duplicate Records
# ------------------------------------------------------------

duplicates = df.duplicated().sum()

print("\nDuplicate Rows :", duplicates)

# ------------------------------------------------------------
# Remove Duplicate Records
# ------------------------------------------------------------

df = df.drop_duplicates()

print("Duplicate Records Removed Successfully.")

# ------------------------------------------------------------
# Handling Missing Values
# ------------------------------------------------------------

print("\nHandling Missing Values...")

# Age -> Median

age_median = df["Age"].median()

df["Age"] = df["Age"].fillna(age_median)

print("Age Missing Values Filled.")

# Embarked -> Mode

embarked_mode = df["Embarked"].mode()[0]

df["Embarked"] = df["Embarked"].fillna(embarked_mode)

print("Embarked Missing Values Filled.")

# Cabin -> Too many missing values

df = df.drop(columns=["Cabin"])

print("Cabin Column Removed.")

# ------------------------------------------------------------
# Verify Missing Values
# ------------------------------------------------------------

print("\nRemaining Missing Values")

print(df.isnull().sum())

# ------------------------------------------------------------
# Data Types
# ------------------------------------------------------------

print("\nData Types")

print(df.dtypes)

# ------------------------------------------------------------
# Convert Gender into Numerical Values
# ------------------------------------------------------------

df["Sex"] = df["Sex"].map({
    "male":0,
    "female":1
})

print("\nGender Converted Successfully.")

# ------------------------------------------------------------
# Convert Embarked
# ------------------------------------------------------------

df["Embarked"] = df["Embarked"].map({
    "S":0,
    "C":1,
    "Q":2
})

print("Embarked Converted Successfully.")

# ------------------------------------------------------------
# Check Again
# ------------------------------------------------------------

print("\nUpdated Dataset")

print(df.head())

# ------------------------------------------------------------
# Outlier Detection using IQR
# ------------------------------------------------------------

print("\nChecking Outliers...")

numerical_columns = [
    "Age",
    "Fare",
    "SibSp",
    "Parch"
]

for column in numerical_columns:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower) |
        (df[column] > upper)
    ]

    print(column, ":", len(outliers))

print("\nData Cleaning Completed Successfully!")

# ------------------------------------------------------------
# Save Clean Dataset
# ------------------------------------------------------------

df.to_csv("cleaned_titanic.csv", index=False)

print("\nClean Dataset Saved.")

# ------------------------------------------------------------
# Final Shape
# ------------------------------------------------------------

print("\nFinal Dataset Shape")

print(df.shape)

print("\nProject Part-1 Completed Successfully.")

# ============================================================
# PART 2 - EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

print("\n")
print("="*60)
print("STARTING DATA VISUALIZATION")
print("="*60)

sns.set_style("whitegrid")

# ------------------------------------------------------------
# 1. Survival Count
# ------------------------------------------------------------

plt.figure(figsize=(6,5))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.savefig("images/01_survival_count.png")
plt.show()

# ------------------------------------------------------------
# 2. Gender Count
# ------------------------------------------------------------

plt.figure(figsize=(6,5))
sns.countplot(x="Sex", data=df)
plt.title("Gender Distribution")
plt.savefig("images/02_gender_distribution.png")
plt.show()

# ------------------------------------------------------------
# 3. Passenger Class
# ------------------------------------------------------------

plt.figure(figsize=(6,5))
sns.countplot(x="Pclass", data=df)
plt.title("Passenger Class")
plt.savefig("images/03_passenger_class.png")
plt.show()

# ------------------------------------------------------------
# 4. Age Distribution
# ------------------------------------------------------------

plt.figure(figsize=(8,5))
sns.histplot(df["Age"], bins=30, kde=True)
plt.title("Age Distribution")
plt.savefig("images/04_age_distribution.png")
plt.show()

# ------------------------------------------------------------
# 5. Fare Distribution
# ------------------------------------------------------------

plt.figure(figsize=(8,5))
sns.histplot(df["Fare"], bins=30, kde=True)
plt.title("Fare Distribution")
plt.savefig("images/05_fare_distribution.png")
plt.show()

# ------------------------------------------------------------
# 6. Boxplot of Age
# ------------------------------------------------------------

plt.figure(figsize=(8,5))
sns.boxplot(x=df["Age"])
plt.title("Age Boxplot")
plt.savefig("images/06_age_boxplot.png")
plt.show()

# ------------------------------------------------------------
# 7. Boxplot of Fare
# ------------------------------------------------------------

plt.figure(figsize=(8,5))
sns.boxplot(x=df["Fare"])
plt.title("Fare Boxplot")
plt.savefig("images/07_fare_boxplot.png")
plt.show()

# ------------------------------------------------------------
# 8. Survival by Gender
# ------------------------------------------------------------

plt.figure(figsize=(7,5))
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Survival by Gender")
plt.savefig("images/08_survival_gender.png")
plt.show()

# ------------------------------------------------------------
# 9. Survival by Passenger Class
# ------------------------------------------------------------

plt.figure(figsize=(7,5))
sns.countplot(x="Pclass", hue="Survived", data=df)
plt.title("Survival by Passenger Class")
plt.savefig("images/09_survival_pclass.png")
plt.show()

# ------------------------------------------------------------
# 10. Survival by Embarked
# ------------------------------------------------------------

plt.figure(figsize=(7,5))
sns.countplot(x="Embarked", hue="Survived", data=df)
plt.title("Survival by Embarked")
plt.savefig("images/10_survival_embarked.png")
plt.show()

# ------------------------------------------------------------
# 11. Correlation Heatmap
# ------------------------------------------------------------

plt.figure(figsize=(10,8))
corr = df.corr(numeric_only=True)
sns.heatmap(corr,
            annot=True,
            cmap="coolwarm",
            linewidths=0.5)

plt.title("Correlation Heatmap")
plt.savefig("images/11_heatmap.png")
plt.show()

# ------------------------------------------------------------
# 12. Pair Plot
# ------------------------------------------------------------

pair = sns.pairplot(
    df[
        [
            "Age",
            "Fare",
            "Pclass",
            "Survived"
        ]
    ],
    hue="Survived"
)

pair.savefig("images/12_pairplot.png")
plt.show()

# ------------------------------------------------------------
# 13. Age vs Fare
# ------------------------------------------------------------

plt.figure(figsize=(8,6))
sns.scatterplot(
    x="Age",
    y="Fare",
    hue="Survived",
    data=df
)

plt.title("Age vs Fare")
plt.savefig("images/13_age_vs_fare.png")
plt.show()

# ------------------------------------------------------------
# 14. Family Members Distribution
# ------------------------------------------------------------

df["FamilySize"] = df["SibSp"] + df["Parch"]

plt.figure(figsize=(8,5))
sns.histplot(df["FamilySize"], bins=10)
plt.title("Family Size Distribution")
plt.savefig("images/14_family_size.png")
plt.show()

# ------------------------------------------------------------
# 15. Survival Percentage Pie Chart
# ------------------------------------------------------------

survival = df["Survived"].value_counts()

plt.figure(figsize=(6,6))
plt.pie(
    survival,
    labels=["Not Survived","Survived"],
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Survival Percentage")
plt.savefig("images/15_survival_pie.png")
plt.show()

print("\n")
print("="*60)
print("EDA COMPLETED SUCCESSFULLY")
print("="*60)

print("\nAll graphs have been saved inside the 'images' folder.")

print("\nTotal Graphs Generated : 15")

# ============================================================
# PART 3 - DATA ANALYSIS & INSIGHTS
# ============================================================

print("\n")
print("="*70)
print("TITANIC DATA ANALYSIS")
print("="*70)

# ------------------------------------------------------------
# Survival Rate
# ------------------------------------------------------------

survival_rate = df["Survived"].mean() * 100

print(f"\nOverall Survival Rate : {survival_rate:.2f}%")

# ------------------------------------------------------------
# Male vs Female Survival
# ------------------------------------------------------------

gender_survival = df.groupby("Sex")["Survived"].mean() * 100

print("\nSurvival Rate by Gender")

print("-"*40)

print(f"Male   : {gender_survival[0]:.2f}%")
print(f"Female : {gender_survival[1]:.2f}%")

# ------------------------------------------------------------
# Passenger Class Survival
# ------------------------------------------------------------

print("\nSurvival Rate by Passenger Class")

class_survival = df.groupby("Pclass")["Survived"].mean()*100

for i in class_survival.index:
    print(f"Class {i} : {class_survival[i]:.2f}%")

# ------------------------------------------------------------
# Average Age
# ------------------------------------------------------------

print("\nAverage Age")

print(df["Age"].mean())

# ------------------------------------------------------------
# Average Fare
# ------------------------------------------------------------

print("\nAverage Fare")

print(df["Fare"].mean())

# ------------------------------------------------------------
# Oldest Passenger
# ------------------------------------------------------------

print("\nOldest Passenger")

print(df["Age"].max())

# ------------------------------------------------------------
# Youngest Passenger
# ------------------------------------------------------------

print("\nYoungest Passenger")

print(df["Age"].min())

# ------------------------------------------------------------
# Passenger Class Count
# ------------------------------------------------------------

print("\nPassengers in Each Class")

print(df["Pclass"].value_counts())

# ------------------------------------------------------------
# Gender Count
# ------------------------------------------------------------

print("\nGender Count")

gender = df["Sex"].replace({
    0:"Male",
    1:"Female"
})

print(gender.value_counts())

# ------------------------------------------------------------
# Embarked Count
# ------------------------------------------------------------

embarked = df["Embarked"].replace({
    0:"Southampton",
    1:"Cherbourg",
    2:"Queenstown"
})

print("\nEmbarked Count")

print(embarked.value_counts())

# ------------------------------------------------------------
# Correlation Values
# ------------------------------------------------------------

print("\nCorrelation Matrix")

print(df.corr(numeric_only=True))

# ------------------------------------------------------------
# Automatic Insights
# ------------------------------------------------------------

print("\n")
print("="*70)
print("AUTOMATIC INSIGHTS")
print("="*70)

print("""
1. Female passengers had a much higher survival rate.

2. First-class passengers survived more often
   than second and third-class passengers.

3. Most passengers boarded from Southampton.

4. Fare contains several high-value outliers.

5. Cabin column had too many missing values,
   so it was removed.

6. Age missing values were replaced using
   the median.

7. Embarked missing values were replaced
   using the mode.

8. Passenger Class has a strong relationship
   with survival.

9. Gender is one of the most important
   factors affecting survival.

10. Data cleaning improved dataset quality.
""")

# ------------------------------------------------------------
# Save Summary
# ------------------------------------------------------------

summary = open("Project_Summary.txt","w")

summary.write("TITANIC DATA ANALYSIS\n\n")

summary.write(f"Rows : {df.shape[0]}\n")
summary.write(f"Columns : {df.shape[1]}\n\n")

summary.write(f"Overall Survival : {survival_rate:.2f}%\n")

summary.write("\nPassenger Class Survival\n")

summary.write(str(class_survival))

summary.write("\n\nGender Survival\n")

summary.write(str(gender_survival))

summary.write("\n\nAverage Age\n")

summary.write(str(df["Age"].mean()))

summary.write("\n\nAverage Fare\n")

summary.write(str(df["Fare"].mean()))

summary.close()

print("\nProject Summary Saved Successfully.")

print("\nPART 3 COMPLETED.")
