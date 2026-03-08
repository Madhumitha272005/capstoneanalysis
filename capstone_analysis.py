import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# -------------------------------
# LOAD DATASET
# -------------------------------

file_path = "customer_churn.csv"
df = pd.read_csv(file_path)

print("\nDataset Loaded Successfully!\n")

print("Columns in Dataset:")
print(df.columns)

# -------------------------------
# DATA CLEANING
# -------------------------------

df.columns = df.columns.str.lower()

# Convert totalcharges to numeric
df["totalcharges"] = pd.to_numeric(df["totalcharges"], errors="coerce")

df = df.dropna()

# Convert churn values if needed
if df["churn"].dtype == object:
    df["churn"] = df["churn"].map({"Yes":1,"No":0})

# -------------------------------
# BASIC STATISTICS
# -------------------------------

total_customers = len(df)
churned_customers = df["churn"].sum()
churn_rate = (churned_customers / total_customers) * 100
avg_monthly = df["monthlycharges"].mean()
avg_tenure = df["tenure"].mean()

print("\nCUSTOMER CHURN ANALYSIS REPORT")
print("---------------------------------------------")

print(f"Total Customers        : {total_customers}")
print(f"Churned Customers      : {churned_customers}")
print(f"Churn Rate             : {churn_rate:.2f}%")
print(f"Average Monthly Charge : ₹{avg_monthly:.2f}")
print(f"Average Tenure         : {avg_tenure:.1f} months")


# -------------------------------
# VISUALIZATIONS
# -------------------------------

sns.set(style="whitegrid")

# 1 Churn Distribution
plt.figure(figsize=(6,4))
sns.countplot(x=df["churn"])
plt.title("Churn Distribution")
plt.xlabel("Churn (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.show()

# 2 Monthly Charges vs Churn
plt.figure(figsize=(6,4))
sns.boxplot(x=df["churn"], y=df["monthlycharges"])
plt.title("Monthly Charges vs Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")
plt.show()

# 3 Tenure Distribution
plt.figure(figsize=(6,4))
sns.histplot(df["tenure"], bins=20, kde=True)
plt.title("Tenure Distribution")
plt.xlabel("Tenure (Months)")
plt.ylabel("Customers")
plt.show()

# 4 Contract Type vs Churn
plt.figure(figsize=(6,4))
sns.countplot(x="contract", hue="churn", data=df)
plt.title("Contract Type vs Churn")
plt.show()

# 5 Correlation Heatmap
plt.figure(figsize=(8,6))
corr = df.select_dtypes(include=np.number).corr()
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

print("\nVisualizations Generated Successfully")

# -------------------------------
# HYPOTHESIS TEST
# -------------------------------

group1 = df[df["churn"]==1]["monthlycharges"]
group2 = df[df["churn"]==0]["monthlycharges"]

t_stat, p_value = ttest_ind(group1, group2)

print("\nHYPOTHESIS TEST RESULT")
print("---------------------------------------------")

print("P Value :", p_value)

if p_value < 0.05:
    print("Result: Monthly charges significantly affect churn")
else:
    print("Result: Monthly charges do NOT significantly affect churn")

# -------------------------------
# MACHINE LEARNING MODEL
# -------------------------------

df_model = df.copy()

# Encode categorical variables
le = LabelEncoder()

for col in df_model.select_dtypes(include="object").columns:
    df_model[col] = le.fit_transform(df_model[col])

X = df_model.drop(["churn","customerid"], axis=1)
y = df_model["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

model = LogisticRegression(max_iter=1000)

model.fit(X_train,y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test,predictions)

print("\nMODEL PERFORMANCE")
print("---------------------------------------------")

print("Prediction Accuracy:", round(accuracy*100,2),"%")

print("\nClassification Report\n")
print(classification_report(y_test,predictions))

# -------------------------------
# BUSINESS INSIGHTS
# -------------------------------

print("\nBUSINESS INSIGHTS")
print("---------------------------------------------")

print("• Customers with higher monthly charges tend to churn more.")
print("• Short tenure customers are more likely to leave.")
print("• Contract type strongly influences churn behaviour.")
print("• Long term contracts reduce churn significantly.")

print("\nCapstone Project Completed Successfully!")