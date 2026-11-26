#import pandas as pd
#import numpy as np
#import seaborn as sns
#import matplotlib.pyplot as plt

#fraud_data = pd.read_csv("C:/Users/Ritu Mishra/Downloads/creditcard.csv.zip")
#print(fraud_data)

# view raw data

#fraud_data.head()


#fraud_data.tail()

#fraud_data.info()*/

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc

# -----------------------------
# STEP 1: Load and prepare data
# -----------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("C:/Users/Shruti/Downloads/creditcard.csv.zip")  # dataset file should be in same folder
    return data

data = load_data()

# Features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = RandomForestClassifier(
    n_estimators=100, random_state=42, class_weight="balanced"
)
model.fit(X_train, y_train)

# -----------------------------
# STEP 2: Streamlit UI
# -----------------------------
st.title("💳 Credit Card Fraud Detection System")
st.write("A machine learning app to detect fraudulent transactions.")

# -----------------------------
# Dataset Overview
# -----------------------------
st.subheader("📊 Dataset Overview")
st.write(f"Shape of dataset: {data.shape}")
st.write("Fraud vs Legit transaction distribution:")
fraud_counts = data["Class"].value_counts()
st.bar_chart(fraud_counts)

# -----------------------------
# Model Performance
# -----------------------------
st.subheader("✅ Model Performance")

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
st.write(f"**Model Accuracy:** {acc:.2f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"], ax=ax)
plt.xlabel("Predicted")
plt.ylabel("Actual")
st.pyplot(fig)

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
roc_auc = auc(fpr, tpr)
fig2, ax2 = plt.subplots()
ax2.plot(fpr, tpr, color="blue", label=f"ROC Curve (AUC = {roc_auc:.2f})")
ax2.plot([0, 1], [0, 1], color="red", linestyle="--")
ax2.set_xlabel("False Positive Rate")
ax2.set_ylabel("True Positive Rate")
ax2.set_title("ROC Curve")
ax2.legend()
st.pyplot(fig2)

# -----------------------------
# User Prediction
# -----------------------------
st.subheader("🔍 Test Your Own Transaction")

amount = st.number_input("Transaction Amount", min_value=0.0, max_value=5000.0, value=100.0)
time = st.number_input("Transaction Time (seconds)", min_value=0, max_value=200000, value=5000)
v1 = st.slider("V1 Feature", -30.0, 30.0, 0.0)
v2 = st.slider("V2 Feature", -30.0, 30.0, 0.0)
v3 = st.slider("V3 Feature", -30.0, 30.0, 0.0)

# Create input vector (with only selected features for demo)
input_data = np.zeros(X.shape[1])
input_data[0] = time   # assuming 'Time' is first col
input_data[1] = v1
input_data[2] = v2
input_data[3] = v3
input_data[-1] = amount  # 'Amount' is last col

if st.button("Predict Transaction"):
    input_scaled = scaler.transform([input_data])
    prediction = model.predict(input_scaled)[0]
    prob = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.error(f"⚠️ Transaction is **Fraudulent**! (Probability: {prob:.2f})")
    else:
        st.success(f"✅ Transaction is **Legit**. (Probability: {1-prob:.2f})")

# -----------------------------
# Show Sample Data
# -----------------------------
st.subheader("🔎 Sample Dataset Preview")
st.dataframe(data.sample(5))