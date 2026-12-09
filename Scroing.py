
"""
Credit Scoring Model - CodeAlpha ML Internship (Task 1)

Algorithms:
1. Logistic Regression
2. Random Forest
3. Gradient Boosting

Features:
- German Credit Dataset
- Feature Engineering
- Cross Validation
- Hyperparameter Tuning
- Cost-Based Threshold
- Model Evaluation
- SHAP Background Data
- Automatic Report Generation

Run:
python Scroing.py
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    roc_auc_score,
    accuracy_score
)

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split
)

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)


# ==================================================
# CONFIGURATION
# ==================================================

SEED = 42

COST_BAD_APPROVED = 3
COST_GOOD_REJECTED = 1

MODEL_PATH = Path("models/credit_model.joblib")
REPORT_DIR = Path("reports")


# ==================================================
# LOAD DATASET
# ==================================================

def load_data():

    print("\nLoading German Credit Dataset...")

    data = fetch_openml(
        "credit-g",
        version=1,
        as_frame=True
    )

    X = data.data.copy()

    y = (data.target == "good").astype(int)

    print("Dataset loaded successfully.")

    print("Total Rows:", X.shape[0])
    print("Total Features:", X.shape[1])

    print("Good Credit:", int(y.sum()))
    print("Bad Credit:", int((y == 0).sum()))

    return X, y


# ==================================================
# FEATURE ENGINEERING
# ==================================================

def add_features(X: pd.DataFrame) -> pd.DataFrame:

    X = X.copy()

    X["credit_per_month"] = (
        X["credit_amount"] / X["duration"]
    )

    X["log_credit_amount"] = np.log1p(
        X["credit_amount"]
    )

    return X


# ==================================================
# PREPROCESSING
# ==================================================

def build_preprocessor(X):

    numeric_cols = X.select_dtypes(
        include="number"
    ).columns

    categorical_cols = X.select_dtypes(
        exclude="number"
    ).columns

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numeric_cols
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_cols
            )
        ]
    )

    return preprocessor


# ==================================================
# MACHINE LEARNING MODELS
# ==================================================

def candidate_models():

    return {

        "logreg": (

            LogisticRegression(
                max_iter=2000,
                class_weight="balanced"
            ),

            {
                "model__C": np.logspace(
                    -2,
                    2,
                    20
                )
            }
        ),

        "random_forest": (

            RandomForestClassifier(
                class_weight="balanced",
                random_state=SEED
            ),

            {
                "model__n_estimators": [
                    200,
                    400
                ],

                "model__max_depth": [
                    4,
                    6,
                    8,
                    None
                ],

                "model__min_samples_leaf": [
                    1,
                    3,
                    5
                ]
            }
        ),

        "grad_boost": (

            GradientBoostingClassifier(
                random_state=SEED
            ),

            {
                "model__n_estimators": [
                    100,
                    200
                ],

                "model__learning_rate": [
                    0.03,
                    0.05,
                    0.1
                ],

                "model__max_depth": [
                    2,
                    3
                ]
            }
        )
    }


# ==================================================
# BUSINESS COST FUNCTION
# ==================================================

def business_cost(
    y_true,
    proba,
    threshold
):

    pred = proba >= threshold

    fp = (
        (pred == 1) &
        (y_true == 0)
    ).sum()

    fn = (
        (pred == 0) &
        (y_true == 1)
    ).sum()

    cost = (
        COST_BAD_APPROVED * fp +
        COST_GOOD_REJECTED * fn
    )

    return cost


# ==================================================
# GENERATE REPORTS
# ==================================================

def save_reports(
    best,
    X_test,
    y_test,
    proba,
    pred
):

    print("\nGenerating Reports...")

    # ROC CURVE

    RocCurveDisplay.from_predictions(
        y_test,
        proba
    )

    plt.title("Credit Model ROC Curve")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "roc_curve.png",
        dpi=150
    )

    plt.close()


    # CONFUSION MATRIX

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        pred,
        display_labels=[
            "Bad Credit",
            "Good Credit"
        ]
    )

    plt.title("Credit Model Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "confusion_matrix.png",
        dpi=150
    )

    plt.close()


    # FEATURE IMPORTANCE

    print("Calculating Feature Importance...")

    importance = permutation_importance(
        best,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=SEED
    )

    series = pd.Series(
        importance.importances_mean,
        index=X_test.columns
    ).sort_values()

    series.tail(10).plot.barh(
        title="Top 10 Feature Importance"
    )

    plt.xlabel("Importance")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "feature_importance.png",
        dpi=150
    )

    plt.close()

    print("Reports generated successfully.")


# ==================================================
# MAIN FUNCTION
# ==================================================

def main():

    print("\n" + "=" * 55)

    print("       CREDIT SCORING MACHINE LEARNING")

    print("=" * 55)


    # CREATE DIRECTORIES

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # LOAD DATA

    X, y = load_data()


    # FEATURE ENGINEERING

    print("\nApplying Feature Engineering...")

    X = add_features(X)


    # TRAIN TEST SPLIT

    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=0.2,

        random_state=SEED,

        stratify=y
    )

    print("\nTraining Samples:", len(X_train))
    print("Testing Samples:", len(X_test))


    # PREPROCESSOR

    pre = build_preprocessor(X)


    # CROSS VALIDATION

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )


    # MODEL TRAINING AND TUNING

    print("\nStarting Model Training...")

    results = {}

    for name, (model, grid) in candidate_models().items():

        print("\nTraining:", name)

        pipe = Pipeline([

            ("pre", pre),

            ("model", model)

        ])

        search = RandomizedSearchCV(

            pipe,

            grid,

            n_iter=8,

            scoring="roc_auc",

            cv=cv,

            random_state=SEED,

            n_jobs=-1

        )

        search.fit(
            X_train,
            y_train
        )

        results[name] = search

        print(
            f"{name} CV ROC-AUC: "
            f"{search.best_score_:.4f}"
        )


    # SELECT BEST MODEL

    best_name = max(

        results,

        key=lambda k: results[k].best_score_

    )

    best = results[best_name].best_estimator_

    print("\n" + "=" * 55)

    print("BEST MODEL:", best_name)

    print("=" * 55)


    # COST BASED THRESHOLD

    print("\nCalculating Decision Threshold...")

    oof = cross_val_predict(

        best,

        X_train,

        y_train,

        cv=cv,

        method="predict_proba"

    )[:, 1]


    thresholds = np.arange(
        0.10,
        0.95,
        0.05
    )


    best_t = float(

        min(

            thresholds,

            key=lambda t: business_cost(
                y_train.values,
                oof,
                t
            )

        )

    )

    print(
        "Selected Threshold:",
        round(best_t, 2)
    )


    # TEST SET PREDICTION

    print("\nEvaluating Final Model...")

    proba = best.predict_proba(
        X_test
    )[:, 1]

    pred = (
        proba >= best_t
    ).astype(int)


    # PERFORMANCE METRICS

    auc = roc_auc_score(
        y_test,
        proba
    )

    accuracy = accuracy_score(
        y_test,
        pred
    )

    report = classification_report(

        y_test,

        pred,

        target_names=[
            "bad",
            "good"
        ],

        output_dict=True

    )


    print("\nClassification Report")

    print(
        classification_report(
            y_test,
            pred,
            target_names=[
                "bad",
                "good"
            ]
        )
    )

    print("Test ROC-AUC:", round(auc, 4))

    print("Accuracy:", round(accuracy, 4))


    # GENERATE VISUAL REPORTS

    save_reports(
        best,
        X_test,
        y_test,
        proba,
        pred
    )


    # SAVE METRICS

    metrics = {

        "best_model": best_name,

        "cv_roc_auc": {
            k: float(v.best_score_)
            for k, v in results.items()
        },

        "test_roc_auc": float(auc),

        "accuracy": float(accuracy),

        "threshold": float(best_t),

        "report": report

    }


    with open(
        REPORT_DIR / "metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )


    # SAVE BACKGROUND DATA FOR SHAP

    print("\nPreparing SHAP Background Data...")

    background_data = X_train.sample(

        n=min(100, len(X_train)),

        random_state=SEED

    ).copy()


    # SAVE TRAINED MODEL AND BACKGROUND DATA

    print("\nSaving Model...")

    joblib.dump(

        {

            "model": best,

            "threshold": best_t,

            "background": background_data

        },

        MODEL_PATH

    )


    # FINAL OUTPUT

    print("\n" + "=" * 55)

    print("       TRAINING COMPLETED SUCCESSFULLY")

    print("=" * 55)

    print("\nBest Model:", best_name)

    print("Test Accuracy:", round(accuracy * 100, 2), "%")

    print("Test ROC-AUC:", round(auc, 4))

    print("Decision Threshold:", round(best_t, 2))

    print("\nModel Saved:", MODEL_PATH)

    print("Reports Saved:", REPORT_DIR)

    print("\nNow run your dashboard:")

    print("python -m streamlit run app.py")


# ==================================================
# RUN PROGRAM
# ==================================================

if __name__ == "__main__":

    main()
