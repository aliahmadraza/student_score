import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#load dataset
df=pd.read_csv("D:\Student Performance Data1 (1).csv")
print(df)

#preview
print(df.head(),df.tail())
#shape of dataset
print(df.shape)
#column names
print(df.columns)
#datatypes and info
print(df.dtypes,df.info())
#statistical summary
print(df.describe())
#unique values in each column
print(df.nunique())
#check categorical columns manually
print(df['Motivation_Level'].unique())
print(df['Teacher_Quality'].unique())
print(df['School_Type'].unique())
#missing values
print(df.isnull())
print(df.isnull().sum())
#duplicate rows
print(df.duplicated())
print(df.duplicated().sum())

df["Teacher_Quality"]=df["Teacher_Quality"].fillna(df["Teacher_Quality"].mode()[0])
print(df)
df["Parental_Education_Level"]=df["Parental_Education_Level"].fillna(df["Parental_Education_Level"].mode()[0])
print(df)
df["Distance_from_Home"]=df["Distance_from_Home"].fillna(df["Distance_from_Home"].median())
print(df)
print(df['Motivation_Level'].unique())
df['Motivation_Level']=df["Motivation_Level"].str.lower()
df['Motivation_Level']=df["Motivation_Level"].str.capitalize()
print(df)
print(df['Motivation_Level'])

num_cols=df.select_dtypes(include=["int64","float64"]).columns
print(num_cols)

# Set figure size
plt.figure(figsize=(18, 12))

# Loop and create subplots
for i, col in enumerate(num_cols, 1):
    plt.subplot(4, 5, i)   # adjust grid based on columns
    sns.boxplot(x=df[col])
    
    plt.title(col, fontsize=10)
    plt.xlabel("")
    
# Adjust layout
plt.tight_layout()

# Add main title
plt.suptitle("Boxplots for Detecting Outliers", fontsize=18, y=1.02)
plt.savefig('boxplot.png')
plt.show()

Q1=df["Hours_Studied"].quantile(0.25)
Q3=df["Hours_Studied"].quantile(0.75)
IQR=Q3-Q1
lower=Q1-1.5*IQR
upper=Q3+1.5*IQR
df["Hours_Studied"]=np.where(df["Hours_Studied"]>upper,upper,df["Hours_Studied"])
df["Hours_Studied"]=np.where(df["Hours_Studied"]<lower,lower,df["Hours_Studied"])
print(df)

Q1=df["Sleep_Hours"].quantile(0.25)
Q3=df["Sleep_Hours"].quantile(0.75)
IQR=Q3-Q1
lower=Q1-1.5*IQR
upper=Q3+1.5*IQR
df["Sleep_Hours"]=np.where(df["Sleep_Hours"]>upper,upper,df["Sleep_Hours"])
df["Sleep_Hours"]=np.where(df["Sleep_Hours"]<lower,lower,df["Sleep_Hours"])
print(df)

#Modern style
plt.style.use("fivethirtyeight")
sns.set_palette("Set2")
plt.figure(figsize=(8,5))
plt.hist(df["Exam_Score"],bins=20,edgecolor="black",alpha=0.7)
plt.title("Distribution of exam score",fontsize=14,fontweight="bold")
plt.xlabel("Exam score",fontsize=12)
plt.ylabel("Number of students",fontsize=12)
plt.grid(axis="y",linestyle="--",alpha=0.7)
plt.show()

#Box plot
plt.figure(figsize=(6,4))
sns.boxplot(x=df["Exam_Score"],color="skyblue",linewidth=2)
plt.title("Box plot for exam score",fontsize=13,fontweight="bold")
plt.show()

#Scatter plot
plt.figure(figsize=(7,5))
plt.scatter(df["Hours_Studied"],df["Exam_Score"],color="purple",alpha=0.6,edgecolor="black")
plt.title("Study hours VS Exam score",fontsize=14,fontweight="bold")
plt.xlabel("hours_studied")
plt.ylabel("Exam score")
plt.grid(True,linestyle="--",alpha=0.5)
plt.show()

plt.figure(figsize=(7,5))
plt.scatter(df["Sleep_Hours"],df["Exam_Score"],color="green",alpha=0.6,edgecolor="black")
plt.title("Sleep hours VS Exam score",fontsize=14,fontweight="bold")
plt.xlabel("Sleep hours")
plt.ylabel("Exam score")
plt.grid(True,linestyle="--",alpha=0.5)
plt.show()

#Box plot of motivation level vs exam score
plt.figure(figsize=(7,5))
sns.boxplot(x="Motivation_Level",y="Exam_Score",hue="Motivation_Level",data=df,palette="coolwarm",legend=False)
plt.title("motivation level vs exam score",fontsize=14,fontweight="bold")
plt.show()

#Box plot
plt.figure(figsize=(7,5))
#calculate mean manually
grouped=df.groupby("Motivation_Level")['Exam_Score'].mean()
#Plot
plt.bar(grouped.index,grouped.values)
plt.title("Motivation level VS exam score (Mean)",fontsize=14,fontweight="bold")
plt.xlabel("Motivation_Level")
plt.ylabel("Average exam score")
plt.grid(axis="y",linestyle="--",alpha=0.2)
plt.show() 

plt.figure(figsize=(7,5))
# Prepare data for each category
low = df[df['Motivation_Level'] == 'Low']['Exam_Score']
medium = df[df['Motivation_Level'] == 'Medium']['Exam_Score']
high = df[df['Motivation_Level'] == 'High']['Exam_Score']
plt.boxplot([low, medium, high], labels=['Low', 'Medium', 'High'])
plt.title("Motivation Level vs Exam Score (Boxplot)", fontsize=14, fontweight='bold')
plt.xlabel("Motivation Level")
plt.ylabel("Exam Score")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.show()

plt.figure(figsize=(5,5))
#convert categories to numbers 
mapping={"Low":1,"Medium":2,"High":3}
x=df["Motivation_Level"].map(mapping)
plt.scatter(x,df["Exam_Score"],alpha=0.5)
plt.xticks([1,2,3],["Low","Medium","High"])
plt.title("Motivation VS Exam score",fontsize=14,fontweight="bold")
plt.xlabel("Motivatiion level")
plt.ylabel("Exam score")
plt.grid(True,linestyle="--",alpha=0.5)
plt.show()

plt.figure(figsize=(8,5))
plt.hist(df["Exam_Score"],bins=20,edgecolor="black",alpha=0.7)
plt.title("Distribution of exam score",fontsize=14,fontweight="bold")

plt.xlabel("examscore")
plt.ylabel("Frequency")
plt.grid(axis="y",linestyle="--",alpha=0.6)
plt.show()

plt.figure(figsize=(7,5))
plt.scatter(df["Hours_Studied"],df["Exam_Score"],alpha=0.6)
plt.title("Hours studied VS Exam score",fontsize=14,fontweight="bold")
plt.xlabel("Hours studied")
plt.ylabel("Exam score")
plt.grid(True,linestyle="--",alpha=0.5)
plt.show()

sorted_df = df.sort_values(by='Hours_Studied')
plt.figure(figsize=(7,5))
plt.plot(
    sorted_df['Hours_Studied'],
    sorted_df['Exam_Score'])
plt.title("Trend: Study Hours vs Score", fontsize=14, fontweight='bold')
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.grid(True)
plt.show()

plt.figure(figsize=(7,5))
sns.boxplot(x="School_Type",y="Exam_Score",data=df)
plt.title("School type VS Exam Score",fontsize=14,fontweight="bold")
plt.show()

plt.figure(figsize=(7,5))
sns.countplot(x="Motivation_Level",data=df)
plt.title("Count of students by motivation level",fontsize=14,fontweight="bold")
plt.show()

plt.figure(figsize=(7,5))
sns.violinplot(x='Parental_Involvement',y="Exam_Score",data=df,inner="box")
plt.title("parental involvement vs exam score",fontsize=14,fontweight="bold")
plt.show()

plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True),annot=True,cmap="coolwarm")
plt.title("Correlation heat map",fontsize=14,fontweight="bold")
plt.show()

plt.figure(figsize=(8,5))
sns.kdeplot(df["Exam_Score"],fill=True)
plt.title("Density plot of exam score",fontsize=14,fontweight="bold")
plt.show()

print(df.corr(numeric_only=True)["Exam_Score"].sort_values(ascending=False))


# =========================
# IMPORT LIBRARIES
# =========================
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# =========================
# REMOVE MISSING VALUES
# =========================
df = df.dropna()

# =========================
# DEFINE X AND y
# =========================
X = df.drop('Exam_Score', axis=1)
y = df['Exam_Score']

# =========================
# ENCODING
# =========================
X = pd.get_dummies(X, drop_first=True)

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# MODEL
# =========================
model = LinearRegression()
model.fit(X_train, y_train)

# =========================
# PREDICTION
# =========================
y_pred = model.predict(X_test)

# =========================
# METRICS
# =========================
print("📊 MODEL PERFORMANCE")
print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))

# =========================
# SAVE MODEL
# =========================
joblib.dump(model, "student_score_model.pkl")

# =========================
# GRAPH
# =========================
plt.figure(figsize=(7,5))

plt.scatter(y_test, y_pred, alpha=0.6)
plt.xlabel("Actual Score")
plt.ylabel("Predicted Score")

plt.title("Actual vs Predicted Exam Score",
          fontsize=14,
          fontweight='bold')

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()]
)

plt.grid(True, linestyle='--', alpha=0.5)

plt.show()


# =========================
# SAVE MODEL
# =========================
joblib.dump(model, "student_model.pkl")
joblib.dump(X.columns, "model_columns.pkl")

print("\n✅ Model saved successfully!")