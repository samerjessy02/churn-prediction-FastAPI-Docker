import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import logging
import joblib
import os

# ==================================================
# Paths (Docker + Windows Safe)
# ==================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "model")

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "GradientBoostingClassifier.joblib"
)

ENCODER_PATH = os.path.join(
    MODEL_DIR,
    "encoders.joblib"
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

encoders = {}
_model = None



def problamatic_rows(df, col_name):

    prob_inds = []

    for idx, val in enumerate(df[col_name]):
        try:
            float(val)
        except:
            prob_inds.append(idx)

    return prob_inds



def preprocess(df):

    df.drop(columns=["customerID"], inplace=True)

    prob_inds = problamatic_rows(df, "TotalCharges")

    df.iloc[
        prob_inds,
        np.where(df.columns == "TotalCharges")[0][0]
    ] = np.nan

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    df["TotalCharges"].fillna(
        df["TotalCharges"].median(),
        inplace=True
    )

    cat_cols = df.columns[df.dtypes == "object"]

    for col in cat_cols:

        le = LabelEncoder()

        df[col] = le.fit_transform(df[col])

        encoders[col] = le

    return df



def setup_mlflow_experiment(
    experiment_name: str,
    tracking_uri: str = "http://localhost:5000"
):

    mlflow.set_tracking_uri(tracking_uri)

    exp = mlflow.set_experiment(
        experiment_name=experiment_name
    )

    return exp.experiment_id


def rf_train_model(X_train, y_train):

    rf = RandomForestClassifier(random_state=6)

    param_grid = {
        "n_estimators": [200, 400, 700],
        "max_depth": [10, 20, 30],
        "criterion": ["gini", "entropy"],
        "max_leaf_nodes": [50, 100]
    }

    grid = GridSearchCV(
        rf,
        param_grid,
        cv=5,
        n_jobs=-1,
        scoring="accuracy"
    )

    model = grid.fit(X_train, y_train)

    return model



def lr_train_model(X_train, y_train):

    lr = LogisticRegression()

    param_grid = {
        "C": [100, 10, 1, 0.1, 0.01],
        "penalty": ["l1", "l2"],
        "solver": ["liblinear"]
    }

    grid = GridSearchCV(
        lr,
        param_grid,
        cv=5,
        n_jobs=-1,
        scoring="accuracy"
    )

    model = grid.fit(X_train, y_train)

    return model



def gb_train_model(X_train, y_train):

    gb = GradientBoostingClassifier()

    param_grid = {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.1, 0.2],
        "max_depth": [3, 5, 7]
    }

    grid = GridSearchCV(
        gb,
        param_grid,
        cv=5,
        n_jobs=-1,
        scoring="accuracy"
    )

    model = grid.fit(X_train, y_train)

    return model



def log_model_mlflow(model_name, exp_id, X_test, y_test, model):

    with mlflow.start_run(
        experiment_id=exp_id,
        run_name=model_name
    ):

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)

        mlflow.log_metric("accuracy", acc)

        mlflow.log_params(model.best_params_)

        mlflow.sklearn.log_model(
            model.best_estimator_,
            name=model_name
        )



def train():

    logging.basicConfig(level=logging.INFO)

    logging.info("Reading dataset...")

    df = pd.read_csv(DATA_PATH)

    df = preprocess(df)

    os.makedirs(MODEL_DIR, exist_ok=True)

    # Save encoders
    joblib.dump(
        encoders,
        ENCODER_PATH
    )

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=46
    )

    exp_id = setup_mlflow_experiment(
        "Churn Prediction Classification"
    )

    # Random Forest
    logging.info("Training Random Forest...")
    rf_model = rf_train_model(X_train, y_train)

    log_model_mlflow(
        "Random Forest",
        exp_id,
        X_test,
        y_test,
        rf_model
    )

    # Logistic Regression
    logging.info("Training Logistic Regression...")
    lr_model = lr_train_model(X_train, y_train)

    log_model_mlflow(
        "Logistic Regression",
        exp_id,
        X_test,
        y_test,
        lr_model
    )

    # Gradient Boosting
    logging.info("Training Gradient Boosting...")
    gb_model = gb_train_model(X_train, y_train)

    log_model_mlflow(
        "Gradient Boosting",
        exp_id,
        X_test,
        y_test,
        gb_model
    )

    # Gradient Boosting model
    joblib.dump(
        gb_model.best_estimator_,
        MODEL_PATH
    )

    logging.info("Gradient Boosting model saved.")
    logging.info("Training complete.")



def load_artifacts():

    global _model
    global encoders

    if os.path.exists(MODEL_PATH):
        _model = joblib.load(MODEL_PATH)

    if os.path.exists(ENCODER_PATH):
        encoders = joblib.load(ENCODER_PATH)


load_artifacts()


def predict(data: dict):

    if _model is None:
        raise Exception("Model not found. Run train() first.")

    df = pd.DataFrame([data])

    for col in encoders:

        if col in df.columns:

            df[col] = encoders[col].transform(df[col])

    prob = _model.predict_proba(df)[0][1]

    label = int(prob >= 0.5)

    return {
        "churn": bool(label),
        "churn_probability": round(float(prob), 4),
        "risk_level":
            "high" if prob > 0.7
            else "medium" if prob > 0.4
            else "low"
    }


if __name__ == "__main__":
    train()