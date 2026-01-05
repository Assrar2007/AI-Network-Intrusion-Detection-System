# AI-Powered Network Intrusion Detection System (NIDS)

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI-Powered NIDS",
    layout="wide"
)

st.title("🔐 AI-Powered Network Intrusion Detection System")
st.markdown("""
This application uses **Machine Learning (Random Forest Algorithm)**  
to detect **malicious network traffic** in real-time.
""")

# ---------------- DATA GENERATION ----------------
@st.cache_data
def load_data():
    np.random.seed(42)
    n_samples = 5000

    data = {
        "Destination_Port": np.random.randint(1, 65535, n_samples),
        "Flow_Duration": np.random.randint(1, 100000, n_samples),
        "Total_Fwd_Packets": np.random.randint(1, 100, n_samples),
        "Packet_Length_Mean": np.random.uniform(10, 1500, n_samples),
        "Active_Mean": np.random.uniform(0, 1000, n_samples),
        "Label": np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3])
    }

    df = pd.DataFrame(data)

    # Simulate attack patterns
    df.loc[df["Label"] == 1, "Total_Fwd_Packets"] += np.random.randint(50, 200, size=df[df["Label"] == 1].shape[0])
    df.loc[df["Label"] == 1, "Flow_Duration"] = np.random.randint(1, 1000, size=df[df["Label"] == 1].shape[0])

    return df

df = load_data()

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙ Control Panel")
train_size = st.sidebar.slider("Training Data Size (%)", 50, 90, 80)
n_estimators = st.sidebar.slider("Number of Trees", 10, 200, 100)

# ---------------- PREPROCESSING ----------------
X = df.drop("Label", axis=1)
y = df["Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=(100 - train_size) / 100, random_state=42
)

# ---------------- MODEL TRAINING ----------------
st.subheader("1️⃣ Model Training")

if st.button("Train Model"):
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    model.fit(X_train, y_train)
    st.session_state["model"] = model
    st.success("✅ Model trained successfully!")

# ---------------- EVALUATION ----------------
st.subheader("2️⃣ Performance Metrics")

if "model" in st.session_state:
    model = st.session_state["model"]
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    st.metric("Accuracy", f"{acc * 100:.2f}%")

    st.write("### Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)
else:
    st.info("Please train the model first.")

# ---------------- LIVE TRAFFIC TEST ----------------
st.subheader("3️⃣ Live Traffic Detection")

col1, col2, col3, col4 = st.columns(4)

flow_duration = col1.number_input("Flow Duration", 0, 100000, 500)
total_packets = col2.number_input("Total Packets", 0, 500, 100)
packet_length = col3.number_input("Packet Length Mean", 0, 1500, 500)
active_mean = col4.number_input("Active Mean Time", 0, 1000, 50)

if st.button("Analyze Traffic"):
    if "model" in st.session_state:
        model = st.session_state["model"]

        input_data = np.array([[80, flow_duration, total_packets, packet_length, active_mean]])
        prediction = model.predict(input_data)

        if prediction[0] == 1:
            st.error("🚨 MALICIOUS TRAFFIC DETECTED!")
        else:
            st.success("✅ Traffic is BENIGN (Safe)")
    else:
        st.warning("Train the model before analysis.")
