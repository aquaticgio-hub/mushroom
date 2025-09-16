import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, auc, confusion_matrix, precision_recall_curve
)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# Load data
@st.cache_data
def load_data():
    data = pd.read_csv("mushroom_data_all.csv")
    label = LabelEncoder()
    for col in data.columns:
        data[col] = label.fit_transform(data[col])
    return data


# Train model
def train_model(model_name, X_train, y_train, params):
    if model_name == "Support Vector Classifier":
        model = SVC(
            C=params["C"],
            kernel=params["kernel"],
            gamma=params["gamma"],
            probability=True
        )
    elif model_name == "Logistic Regression":
        model = LogisticRegression(
            C=params["C"],
            max_iter=params["max_iter"]
        )
    elif model_name == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            bootstrap=params["bootstrap"],
            random_state=42
        )
    else:
        raise ValueError("Unknown model")

    model.fit(X_train, y_train)
    return model


# Evaluate model
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    fpr, tpr, _ = roc_curve(y_test, y_prob) if y_prob is not None else (None, None, None)
    auc_score = auc(fpr, tpr) if y_prob is not None else None

    pr, rc, _ = precision_recall_curve(y_test, y_prob) if y_prob is not None else (None, None, None)

    cm = confusion_matrix(y_test, y_pred)
    return acc, prec, rec, f1, fpr, tpr, auc_score, cm, pr, rc


# Streamlit App
def main():
    st.set_page_config(page_title="Binary Classification Web App Mushroom", layout="wide", initial_sidebar_state="expanded")

    st.title("🍄 Mushroom Classification App")
    st.write("Are your mushrooms edible or poisonus?")

    data = load_data()

    # Sidebar controls
    st.sidebar.header("Model Settings")

    classifier_name = st.sidebar.selectbox(
        "Choose classifier",
        ("Support Vector Classifier", "Logistic Regression", "Random Forest")
    )

    params = {}

    # Logistic Regression hyperparameters
    if classifier_name == "Logistic Regression":
        params["C"] = st.sidebar.number_input("Regularization (C)", 0.01, 10.0, 1.0, step=0.1)
        params["max_iter"] = st.sidebar.slider("Max iterations", 100, 500, 300, step=50)

    # SVM hyperparameters
    elif classifier_name == "Support Vector Classifier":
        params["C"] = st.sidebar.number_input("Regularization (C)", 0.01, 10.0, 1.0, step=0.1)
        params["kernel"] = st.sidebar.selectbox("Kernel", ("rbf", "linear"))
        params["gamma"] = st.sidebar.selectbox("Gamma", ("scale", "auto"))

    # Random Forest hyperparameters
    elif classifier_name == "Random Forest":
        params["n_estimators"] = st.sidebar.number_input("Number of trees", 10, 500, 100, step=10)
        params["max_depth"] = st.sidebar.number_input("Max depth", 1, 50, 5, step=1)
        params["bootstrap"] = st.sidebar.selectbox("Bootstrap samples", (True, False))

    # Metrics selection (multi)
    metrics = st.sidebar.multiselect(
        "Choose metrics to plot",
        ["Confusion Matrix", "ROC Curve", "Precision-Recall Curve"],
        default=["Confusion Matrix"]
    )

    # Checkbox to show raw data
    if st.sidebar.checkbox("Show raw data"):
        st.subheader("Raw Dataset")
        st.dataframe(data)

    # Split dataset (fixed test size and random_state)
    X = data.drop("type", axis=1)
    y = data["type"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

    # Classify button
    if st.sidebar.button("Classify"):
        model = train_model(classifier_name, X_train, y_train, params)

        acc, prec, rec, f1, fpr, tpr, auc_score, cm, pr, rc = evaluate_model(model, X_test, y_test)

        st.subheader(f"Results with {classifier_name}")
        st.write(f"**Accuracy:** {acc:.2f}")
        st.write(f"**Precision:** {prec:.2f}")
        st.write(f"**Recall:** {rec:.2f}")
        st.write(f"**F1 Score:** {f1:.2f}")
        if auc_score:
            st.write(f"**AUC:** {auc_score:.2f}")

        # Generate selected plots
        if "Confusion Matrix" in metrics:
            fig, ax = plt.subplots()
            ax.matshow(cm, cmap="Blues", alpha=0.7)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
            ax.set_title(f"Confusion Matrix - {classifier_name}")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)

        if "ROC Curve" in metrics and fpr is not None:
            fig, ax = plt.subplots()
            ax.plot(fpr, tpr, label=f"AUC = {auc_score:.2f}")
            ax.plot([0, 1], [0, 1], "k--")
            ax.set_title(f"ROC Curve - {classifier_name}")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.legend()
            st.pyplot(fig)

        if "Precision-Recall Curve" in metrics and pr is not None:
            fig, ax = plt.subplots()
            ax.plot(rc, pr, label="Precision-Recall")
            ax.set_title(f"Precision-Recall Curve - {classifier_name}")
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.legend()
            st.pyplot(fig)


if __name__ == "__main__":
    main()
