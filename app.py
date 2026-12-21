import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Mobile Price Range Predictor", page_icon="📱", layout="wide")

DEFAULT_CSV = "Mobile_Price_Range_100_Records.csv"
TARGET = "Price_Range"
LABELS = {0: "Low", 1: "Medium", 2: "High", 3: "Very High"}

st.title("📱 Mobile Price Range Prediction")
st.caption("Random Forest classifier: predicts Low / Medium / High / Very High from phone specs.")


# ---------- Data ----------
@st.cache_data
def load_csv(path_or_file):
    return pd.read_csv(path_or_file)


df = None
if os.path.exists(DEFAULT_CSV):
    df = load_csv(DEFAULT_CSV)
else:
    up = st.sidebar.file_uploader("Upload the mobile price CSV", type="csv")
    if up is not None:
        df = load_csv(up)

if df is None:
    st.info(f"Place `{DEFAULT_CSV}` next to app.py, or upload the CSV in the sidebar.")
    st.stop()

if TARGET not in df.columns:
    st.error(f"Column '{TARGET}' not found. Columns: {list(df.columns)}")
    st.stop()

df = df.drop_duplicates().dropna()
X = df.drop(columns=[TARGET])
y = df[TARGET]

# ---------- Sidebar settings ----------
st.sidebar.header("Model settings")
n_estimators = st.sidebar.slider("Number of trees", 10, 500, 100, 10)
test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2, 0.05)


# ---------- Model ----------
@st.cache_resource
def train(data, n_estimators, test_size):
    X = data.drop(columns=[TARGET])
    y = data[TARGET]
    try:
        split = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    except ValueError:  # class too small to stratify
        split = train_test_split(X, y, test_size=test_size, random_state=42)
    X_tr, X_te, y_tr, y_te = split
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    rf.fit(X_tr, y_tr)
    return rf, X_te, y_te


rf, X_test, y_test = train(df, n_estimators, test_size)
y_pred = rf.predict(X_test)

tab_data, tab_eval, tab_feat, tab_pred = st.tabs(
    ["📊 Data", "✅ Evaluation", "⭐ Feature importance", "🔮 Predict"]
)

# ---------- Data ----------
with tab_data:
    st.write(f"**{df.shape[0]} rows × {df.shape[1]} columns**")
    st.dataframe(df.head(), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Statistics")
        st.dataframe(df.describe(), width="stretch")
    with c2:
        st.subheader("Price range distribution")
        counts = y.map(LABELS).value_counts()
        st.bar_chart(counts)

# ---------- Evaluation ----------
with tab_eval:
    m = st.columns(4)
    m[0].metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")
    m[1].metric("Precision", f"{precision_score(y_test, y_pred, average='weighted', zero_division=0):.3f}")
    m[2].metric("Recall", f"{recall_score(y_test, y_pred, average='weighted', zero_division=0):.3f}")
    m[3].metric("F1-score", f"{f1_score(y_test, y_pred, average='weighted', zero_division=0):.3f}")

    classes = sorted(y.unique())
    names = [LABELS.get(c, str(c)) for c in classes]
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    st.pyplot(fig)
    st.caption("Small dataset: results change with a different train/test split.")

# ---------- Feature importance ----------
with tab_feat:
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=imp.values, y=imp.index, ax=ax, color="#4c78a8")
    ax.set_xlabel("Importance")
    ax.set_ylabel("")
    st.pyplot(fig)
    st.write(f"Most important feature: **{imp.index[0]}**")

# ---------- Predict ----------
with tab_pred:
    st.write("Set the specs of a phone (unset values default to the dataset median).")
    values = {}
    cols = st.columns(3)
    for i, col in enumerate(X.columns):
        s = X[col]
        with cols[i % 3]:
            if set(s.unique()) <= {0, 1}:
                values[col] = st.selectbox(col, [0, 1], index=int(s.median()), key=col)
            elif pd.api.types.is_integer_dtype(s):
                values[col] = st.number_input(
                    col, int(s.min()), int(s.max()) * 2, int(s.median()), key=col)
            else:
                values[col] = st.number_input(
                    col, float(s.min()), float(s.max()) * 2, float(s.median()), key=col)

    if st.button("Predict price range", type="primary"):
        row = pd.DataFrame([values])[X.columns]
        pred = rf.predict(row)[0]
        proba = rf.predict_proba(row)[0]
        st.success(f"Predicted class: **{pred}** → **{LABELS.get(pred, pred)}**")
        st.bar_chart(pd.Series(proba, index=[LABELS.get(c, str(c)) for c in rf.classes_]))
