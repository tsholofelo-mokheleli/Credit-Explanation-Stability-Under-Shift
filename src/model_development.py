import pandas as pd
import numpy as np
import time
import joblib

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils.validation import check_is_fitted

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)


def build_model_pipeline(model, impute=False, scale=False):
    """
    Construct a model-specific preprocessing and classification pipeline.
    """

    steps = []

    if impute:
        steps.append((
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ))

    if scale:
        steps.append((
            "scaler",
            StandardScaler()
        ))

    steps.append(("classifier", model))

    return Pipeline(steps)

def calculate_class_weights(y):
    """
    Calculate balanced class weights and the positive class weight
    using the training target distribution.
    """

    classes = np.array([0, 1])

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y
    )

    balanced_weights = dict(zip(classes, class_weights))

    negative_count = int((y == 0).sum())
    positive_count = int((y == 1).sum())

    scale_pos_weight = negative_count / positive_count

    return balanced_weights, scale_pos_weight

def train_model(model, X_train, y_train):
    """
    Fit a model pipeline and record its training duration.
    """

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    return model, training_time

def verify_fitted_models(trained_models, model_features):
    """
    Verify fitted classifiers, predictor dimensions,
    predictor ordering and target classes.
    """

    results = []

    for model_name, model in trained_models.items():

        classifier = model.named_steps["classifier"]

        check_is_fitted(classifier)

        results.append({
            "Model": model_name,
            "Expected Predictors": len(model_features),
            "Pipeline Predictors": model.n_features_in_,
            "Classifier Predictors": classifier.n_features_in_,
            "Predictor Order Valid": (
                list(model.feature_names_in_) == model_features
            ),
            "Target Classes Valid": (
                np.array_equal(classifier.classes_, [0, 1])
            ),
            "Fitted": True
        })

    return pd.DataFrame(results)

def evaluate_training_performance(trained_models, X, y):
    """
    Evaluate in-sample predictive discrimination
    for fitted model pipelines.
    """

    results = []
    prevalence = float(y.mean())

    for model_name, model in trained_models.items():

        y_score = model.predict_proba(X)[:, 1]

        assert np.isfinite(y_score).all(), (
            f"Invalid prediction scores: {model_name}"
        )

        auroc = roc_auc_score(y, y_score)
        ap = average_precision_score(y, y_score)

        results.append({
            "Model": model_name,
            "Population": "Train",
            "Observations": len(y),
            "Defaults": int((y == 1).sum()),
            "Default Prevalence": prevalence,
            "AUROC": auroc,
            "Average Precision": ap,
            "AP-to-Prevalence Ratio": ap / prevalence
        })

        del y_score

    return pd.DataFrame(results)

def get_lightgbm_predictor_activity(model, model_features):
    """
    Extract native LightGBM split and gain importance
    and identify model-active predictors.
    """

    classifier = model.named_steps["classifier"]

    check_is_fitted(classifier)

    booster = classifier.booster_

    # Verify predictor alignment
    assert booster.feature_name() == list(model_features), (
        "LightGBM predictor ordering does not match model features."
    )

    # Extract native feature importance
    split_importance = booster.feature_importance(
        importance_type="split"
    )

    gain_importance = booster.feature_importance(
        importance_type="gain"
    )

    # Construct predictor activity table
    predictor_activity = pd.DataFrame({
        "Feature": model_features,
        "Split Count": split_importance,
        "Total Gain": gain_importance
    })

    # Define model activity
    predictor_activity["Active"] = (
        predictor_activity["Split Count"] > 0
    )

    predictor_activity["Activity Status"] = np.where(
        predictor_activity["Active"],
        "Active",
        "Inactive"
    )

    return predictor_activity

def verify_saved_models(
    trained_models,
    model_files,
    models_dir,
    X_verification,
    model_features
):
    """
    Verify that saved model pipelines preserve their fitted
    structure and predictive outputs after reloading.
    """

    results = []

    for model_name, original_model in trained_models.items():

        model_path = models_dir / model_files[model_name]

        # Reload saved model
        loaded_model = joblib.load(model_path)

        classifier = loaded_model.named_steps["classifier"]

        check_is_fitted(classifier)

        # Generate prediction scores
        original_scores = original_model.predict_proba(
            X_verification
        )

        loaded_scores = loaded_model.predict_proba(
            X_verification
        )

        # Compare prediction scores
        maximum_difference = float(
            np.max(np.abs(original_scores - loaded_scores))
        )

        predictions_match = np.allclose(
            original_scores,
            loaded_scores,
            rtol=0,
            atol=1e-12
        )

        results.append({
            "Model": model_name,
            "File Exists": model_path.exists(),
            "Reload Successful": True,
            "Predictor Count Valid": (
                loaded_model.n_features_in_ == len(model_features)
            ),
            "Predictor Order Valid": (
                list(loaded_model.feature_names_in_)
                == list(model_features)
            ),
            "Target Classes Valid": (
                np.array_equal(classifier.classes_, [0, 1])
            ),
            "Predictions Match": predictions_match,
            "Maximum Prediction Difference": maximum_difference
        })

        del loaded_model

    return pd.DataFrame(results)