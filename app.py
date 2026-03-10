import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB


# ==============================
# STREAMLIT PAGE SETUP
# ==============================

st.set_page_config(page_title="Diabetes Detection ML App", layout="wide")
st.title("🩺 Diabetes Detection Machine Learning Dashboard")

# ==============================
# LOAD DATASET
# ==============================

df = pd.read_csv("diabetes.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head())

# ==============================
# DATASET SUMMARY
# ==============================

st.subheader("Dataset Summary")

col1, col2 = st.columns(2)

with col1:
    st.write("Shape:", df.shape)
    st.write("Columns:", list(df.columns))

with col2:
    st.write(df.describe())

st.write("Null values present:", df.isnull().values.any())

# ==============================
# FEATURE DISTRIBUTIONS
# ==============================

st.subheader("Feature Distributions")

fig, ax = plt.subplots(figsize=(10,8))
df.hist(ax=ax)
st.pyplot(fig)

# ==============================
# CORRELATION HEATMAP
# ==============================

st.subheader("Correlation Heatmap")

fig, ax = plt.subplots(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax)
st.pyplot(fig)

# ==============================
# OUTCOME DISTRIBUTION
# ==============================

st.subheader("Outcome Distribution")

fig, ax = plt.subplots()
sns.countplot(x=df["Outcome"], palette="Set2", ax=ax)
st.pyplot(fig)

# ==============================
# OUTLIER REMOVAL
# ==============================

st.subheader("Outlier Removal using IQR")

Q1 = df.quantile(0.25)
Q3 = df.quantile(0.75)

IQR = Q3 - Q1

df_clean = df[~((df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR))).any(axis=1)]

st.write("Original Shape:", df.shape)
st.write("After Removing Outliers:", df_clean.shape)

# ==============================
# PAIRPLOT
# ==============================

st.subheader("Pairplot After Outlier Removal")

pair = sns.pairplot(df_clean, hue="Outcome")
st.pyplot(pair.fig)

# ==============================
# FEATURE / TARGET SPLIT
# ==============================

X = df_clean.drop("Outcome", axis=1)
y = df_clean["Outcome"]

# ==============================
# TRAIN TEST SPLIT
# ==============================

train_X, test_X, train_y, test_y = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# FEATURE SCALING
# ==============================

scaler = StandardScaler()

train_X = scaler.fit_transform(train_X)
test_X = scaler.transform(test_X)

# ==============================
# MODELS
# ==============================

models = {

    "Logistic Regression": LogisticRegression(max_iter=1000),

    "SVM": SVC(kernel="linear", probability=True),

    "KNN": KNeighborsClassifier(n_neighbors=5),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_split=5,
        min_samples_leaf=3,
        max_features="sqrt",
        random_state=42
    ),

    "Naive Bayes": GaussianNB(),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3
    )
}

# ==============================
# MODEL PERFORMANCE
# ==============================

st.subheader("Model Performance Comparison")

results = []

for name, model in models.items():

    model.fit(train_X, train_y)

    y_pred = model.predict(test_X)

    acc = accuracy_score(test_y, y_pred)
    roc = roc_auc_score(test_y, y_pred)
    precision = precision_score(test_y, y_pred)
    recall = recall_score(test_y, y_pred)

    results.append({
        "Model": name,
        "Accuracy": acc,
        "ROC AUC": roc,
        "Precision": precision,
        "Recall": recall
    })

results_df = pd.DataFrame(results)

st.dataframe(results_df)

# ==============================
# BEST MODEL
# ==============================

best_row = results_df.loc[results_df["Accuracy"].idxmax()]
best_model_name = best_row["Model"]

st.success(f"🏆 Best Performing Model: {best_model_name}")

best_model = models[best_model_name]

# ==============================
# CONFUSION MATRIX
# ==============================

st.subheader("Confusion Matrix for Best Model")

y_pred_best = best_model.predict(test_X)

cm = confusion_matrix(test_y, y_pred_best)

fig, ax = plt.subplots()

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Diabetes", "Diabetes"],
    yticklabels=["No Diabetes", "Diabetes"],
    ax=ax
)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

st.pyplot(fig)

# ==============================
# ACCURACY COMPARISON
# ==============================

st.subheader("Accuracy Comparison")

fig, ax = plt.subplots()

ax.bar(results_df["Model"], results_df["Accuracy"])

plt.xticks(rotation=45)

ax.set_ylabel("Accuracy")

st.pyplot(fig)

# ==============================
# USER PREDICTION SYSTEM
# ==============================

st.subheader("Predict Diabetes Risk")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies",0,20)
    glucose = st.number_input("Glucose",0,200)
    blood_pressure = st.number_input("Blood Pressure",0,150)
    skin_thickness = st.number_input("Skin Thickness",0,100)

with col2:
    insulin = st.number_input("Insulin",0,900)
    bmi = st.number_input("BMI",0.0,70.0)
    dpf = st.number_input("Diabetes Pedigree Function",0.0,3.0)
    age = st.number_input("Age",1,120)

input_data = np.array([[pregnancies, glucose, blood_pressure,
                        skin_thickness, insulin, bmi, dpf, age]])

input_data = scaler.transform(input_data)

if st.button("Predict Diabetes"):

    prediction = best_model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠ High Risk of Diabetes")
    else:
        st.success("✅ Low Risk of Diabetes")