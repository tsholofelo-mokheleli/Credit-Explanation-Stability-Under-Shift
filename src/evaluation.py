import pandas as pd
import numpy as np
import joblib
import time
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

def load_frozen_models(model_files, models_dir):
    """
    Load previously fitted model pipelines.
    """

    frozen_models = {}

    for model_name, filename in model_files.items():

        model_path = models_dir / filename

        frozen_models[model_name] = joblib.load(model_path)

        print(f"{model_name} loaded successfully.")

    return frozen_models

def load_evaluation_population(population, evaluation_files):
    """
    Load an individual processed evaluation population.
    """

    file_path = evaluation_files[population]

    df = pd.read_parquet(file_path)

    return df

def verify_evaluation_population(
    df,
    population,
    expected_summary,
    candidate_features,
    model_features,
    identifier,
    target
):
    """
    Verify a processed evaluation population against
    its expected structure and outcome distribution.
    """

    expected_columns = [
        identifier,
        target,
        *candidate_features
    ]

    target_valid = (
        df[target].notna().all()
        and set(df[target].unique()) == {0, 1}
    )

    numeric_predictors = all(
        pd.api.types.is_numeric_dtype(df[feature])
        for feature in model_features
    )

    checks = {
        "Observation Count": (
            len(df) == expected_summary["Observations"]
        ),

        "Column Count": (
            df.shape[1] == len(expected_columns)
        ),

        "Column Order": (
            df.columns.tolist() == expected_columns
        ),

        "Unique Columns": (
            df.columns.is_unique
        ),

        "Modelling Predictor Availability": (
            set(model_features).issubset(df.columns)
        ),

        "Modelling Predictor Order": (
            [
                column for column in df.columns
                if column in set(model_features)
            ] == model_features
        ),

        "Identifier Completeness": (
            df[identifier].notna().all()
        ),

        "Identifier Uniqueness": (
            df[identifier].is_unique
        ),

        "Binary Target": target_valid,

        "Default Count": (
            int((df[target] == 1).sum())
            == expected_summary["Defaults"]
        ),

        "Non-default Count": (
            int((df[target] == 0).sum())
            == expected_summary["Non-defaults"]
        ),

        "Numeric Predictors": numeric_predictors,

        "Identifier Excluded from Predictors": (
            identifier not in model_features
        ),

        "Target Excluded from Predictors": (
            target not in model_features
        )
    }

    validation = pd.DataFrame([
        {
            "Population": population,
            "Validation Check": check,
            "Passed": bool(passed)
        }
        for check, passed in checks.items()
    ])

    validation["Status"] = np.where(
        validation["Passed"],
        "PASS",
        "FAIL"
    )

    return validation

def generate_prediction_scores(model, df, model_features, batch_size=25000):
    """
    Generate positive-class prediction scores in batches
    using a frozen model pipeline.
    """

    classifier = model.named_steps["classifier"]

    # Identify the positive-class column
    positive_class_index = np.where(
        classifier.classes_ == 1
    )[0]

    assert len(positive_class_index) == 1

    positive_class_index = positive_class_index[0]

    # Initialise prediction array
    prediction_scores = np.empty(len(df), dtype=np.float64)

    # Generate predictions in batches
    for start in range(0, len(df), batch_size):

        end = min(start + batch_size, len(df))

        X_batch = df.iloc[start:end][model_features]

        prediction_scores[start:end] = model.predict_proba(
            X_batch
        )[:, positive_class_index]

    return prediction_scores

def generate_population_predictions(
    df,
    population,
    frozen_models,
    model_features,
    prediction_columns,
    identifier,
    target,
    batch_size=25000
):
    """
    Generate observation-level prediction scores for
    all frozen classifiers within an evaluation population.
    """

    predictions = df[[identifier, target]].copy()

    predictions["Population"] = population

    prediction_times = []

    for model_name, model in frozen_models.items():

        print(f"Generating {model_name} predictions...")

        start_time = time.perf_counter()

        scores = generate_prediction_scores(
            model=model,
            df=df,
            model_features=model_features,
            batch_size=batch_size
        )

        elapsed_time = time.perf_counter() - start_time

        predictions[prediction_columns[model_name]] = scores

        prediction_times.append({
            "Population": population,
            "Model": model_name,
            "Observations": len(df),
            "Prediction Time (Seconds)": elapsed_time,
            "Prediction Time (Minutes)": elapsed_time / 60
        })

        print(f"Completed in {elapsed_time:.2f} seconds.")

    return predictions, pd.DataFrame(prediction_times)

def verify_population_predictions(
    df,
    predictions,
    population,
    prediction_columns,
    identifier,
    target
):
    """
    Verify the integrity and observation-level alignment
    of generated prediction scores.
    """

    score_columns = list(prediction_columns.values())

    expected_columns = [
        identifier,
        target,
        "Population",
        *score_columns
    ]

    scores = predictions[score_columns].to_numpy()

    checks = {
        "Observation Count": (
            len(predictions) == len(df)
        ),

        "Column Order": (
            predictions.columns.tolist() == expected_columns
        ),

        "Identifier Completeness": (
            predictions[identifier].notna().all()
        ),

        "Identifier Uniqueness": (
            predictions[identifier].is_unique
        ),

        "Identifier Alignment": (
            predictions[identifier].equals(df[identifier])
        ),

        "Target Alignment": (
            predictions[target].equals(df[target])
        ),

        "Binary Target": (
            predictions[target].notna().all()
            and set(predictions[target].unique()) == {0, 1}
        ),

        "Population Alignment": (
            predictions["Population"].eq(population).all()
        ),

        "Prediction Completeness": (
            predictions[score_columns].notna().all().all()
        ),

        "Finite Prediction Scores": (
            np.isfinite(scores).all()
        ),

        "Prediction Score Range": (
            ((scores >= 0) & (scores <= 1)).all()
        ),

        "Non-constant Prediction Scores": (
            predictions[score_columns].nunique().gt(1).all()
        )
    }

    validation = pd.DataFrame([
        {
            "Population": population,
            "Validation Check": check,
            "Passed": bool(passed)
        }
        for check, passed in checks.items()
    ])

    validation["Status"] = np.where(
        validation["Passed"],
        "PASS",
        "FAIL"
    )

    return validation

def summarise_prediction_scores(
    predictions,
    population,
    prediction_columns
):
    """
    Generate descriptive statistics for positive-class
    prediction scores.
    """

    results = []

    for model_name, score_column in prediction_columns.items():

        scores = predictions[score_column]

        results.append({
            "Population": population,
            "Model": model_name,
            "Observations": len(scores),
            "Minimum": scores.min(),
            "Maximum": scores.max(),
            "Mean": scores.mean(),
            "Standard Deviation": scores.std(),
            "25th Percentile": scores.quantile(0.25),
            "Median": scores.median(),
            "75th Percentile": scores.quantile(0.75),
            "Unique Scores": scores.nunique()
        })

    return pd.DataFrame(results)

def calculate_discrimination_metrics(y_true, y_score):
    """
    Calculate threshold-independent discrimination metrics
    and prevalence-relative Average Precision.
    """

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    assert y_true.ndim == 1
    assert y_score.ndim == 1
    assert len(y_true) == len(y_score)
    assert set(np.unique(y_true)) == {0, 1}
    assert np.isfinite(y_score).all()

    prevalence = float(y_true.mean())

    auroc = roc_auc_score(y_true, y_score)

    average_precision = average_precision_score(
        y_true,
        y_score
    )

    return {
        "Observations": len(y_true),
        "Defaults": int((y_true == 1).sum()),
        "Default Prevalence": prevalence,
        "AUROC": auroc,
        "Average Precision": average_precision,
        "AP-to-Prevalence Ratio": (
            average_precision / prevalence
        )
    }

def evaluate_population_performance(
    predictions,
    population,
    prediction_columns,
    target
):
    """
    Evaluate all frozen classifiers within an
    individual evaluation population.
    """

    results = []

    y_true = predictions[target].to_numpy()

    for model_name, score_column in prediction_columns.items():

        y_score = predictions[score_column].to_numpy()

        metrics = calculate_discrimination_metrics(
            y_true,
            y_score
        )

        results.append({
            "Model": model_name,
            "Population": population,
            **metrics
        })

    return pd.DataFrame(results)

def prepare_bootstrap_rankings(y_true, y_score):
    """
    Prepare descending score rankings and tied-score
    groups for efficient bootstrap metric calculations.
    """

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    assert y_true.ndim == 1
    assert y_score.ndim == 1
    assert len(y_true) == len(y_score)
    assert set(np.unique(y_true)) == {0, 1}
    assert np.isfinite(y_score).all()

    # Sort prediction scores in descending order
    order = np.argsort(
        -y_score,
        kind="stable"
    )

    sorted_scores = y_score[order]
    sorted_targets = y_true[order]

    # Identify the beginning of each tied-score group
    group_starts = np.r_[
        0,
        np.flatnonzero(
            sorted_scores[1:] != sorted_scores[:-1]
        ) + 1
    ]

    return {
        "order": order,
        "sorted_targets": sorted_targets,
        "group_starts": group_starts
    }


def calculate_weighted_discrimination(rankings, sample_weights):
    """
    Calculate AUROC and Average Precision using bootstrap
    observation frequencies and precomputed score rankings.
    """

    # Recover precomputed rankings
    order = rankings["order"]
    sorted_targets = rankings["sorted_targets"]
    group_starts = rankings["group_starts"]

    # Align bootstrap frequencies with score rankings
    sorted_weights = sample_weights[order]

    # Weighted positive and negative observations
    positive_weights = sorted_weights * sorted_targets

    negative_weights = (
        sorted_weights * (1 - sorted_targets)
    )

    # Aggregate observations with identical scores
    group_positives = np.add.reduceat(
        positive_weights,
        group_starts
    )

    group_negatives = np.add.reduceat(
        negative_weights,
        group_starts
    )

    # Calculate cumulative positive and negative counts
    cumulative_positives = np.cumsum(
        group_positives,
        dtype=np.float64
    )

    cumulative_negatives = np.cumsum(
        group_negatives,
        dtype=np.float64
    )

    total_positives = cumulative_positives[-1]
    total_negatives = cumulative_negatives[-1]

    assert total_positives > 0
    assert total_negatives > 0

    # Calculate ROC coordinates
    tpr = np.r_[
        0.0,
        cumulative_positives / total_positives
    ]

    fpr = np.r_[
        0.0,
        cumulative_negatives / total_negatives
    ]

    # Calculate AUROC using trapezoidal integration
    auroc = np.sum(
        np.diff(fpr) * (tpr[:-1] + tpr[1:]) / 2
    )

    # Calculate precision at each score threshold
    cumulative_total = (
        cumulative_positives + cumulative_negatives
    )

    precision = np.divide(
        cumulative_positives,
        cumulative_total,
        out=np.zeros_like(cumulative_positives),
        where=cumulative_total > 0
    )

    # Calculate recall increments
    recall_increments = (
        group_positives / total_positives
    )

    # Calculate Average Precision
    average_precision = np.sum(
        precision * recall_increments
    )

    prevalence = (
        total_positives
        / (total_positives + total_negatives)
    )

    return {
        "Default Prevalence": float(prevalence),
        "AUROC": float(auroc),
        "Average Precision": float(average_precision),
        "AP-to-Prevalence Ratio": float(
            average_precision / prevalence
        )
    }

def bootstrap_population_performance(
    predictions,
    population,
    prediction_columns,
    target,
    n_bootstraps,
    seed_sequence
):
    """
    Generate paired bootstrap performance replicates
    for all classifiers within an evaluation population.
    """

    rng = np.random.default_rng(seed_sequence)

    y_true = predictions[target].to_numpy()

    n_observations = len(y_true)

    # Prepare model-specific score rankings
    model_rankings = {
        model_name: prepare_bootstrap_rankings(
            y_true,
            predictions[score_column].to_numpy()
        )
        for model_name, score_column
        in prediction_columns.items()
    }

    results = []

    start_time = time.perf_counter()

    for repetition in range(n_bootstraps):

        # Generate a bootstrap sample
        sample_indices = rng.integers(
            0,
            n_observations,
            size=n_observations
        )

        # Represent repeated observations using frequencies
        sample_weights = np.bincount(
            sample_indices,
            minlength=n_observations
        )

        # Verify bootstrap sample size
        assert sample_weights.sum() == n_observations

        # Use the same sample across all classifiers
        for model_name, rankings in model_rankings.items():

            metrics = calculate_weighted_discrimination(
                rankings,
                sample_weights
            )

            results.append({
                "Population": population,
                "Model": model_name,
                "Bootstrap": repetition + 1,
                **metrics
            })

        # Report progress
        if (repetition + 1) % 100 == 0:

            elapsed_time = time.perf_counter() - start_time

            print(
                f"{population}: "
                f"{repetition + 1}/{n_bootstraps} repetitions "
                f"({elapsed_time / 60:.2f} minutes)"
            )

    return pd.DataFrame(results)

def summarise_bootstrap_confidence_intervals(
    bootstrap_replicates,
    heldout_performance,
    metrics,
    confidence_level=0.95
):
    """
    Calculate percentile bootstrap confidence intervals
    for held-out predictive performance metrics.
    """

    alpha = 1 - confidence_level

    results = []

    for (population, model_name), group in (
        bootstrap_replicates.groupby(
            ["Population", "Model"],
            sort=False
        )
    ):

        point_estimates = heldout_performance.loc[
            (heldout_performance["Population"] == population)
            & (heldout_performance["Model"] == model_name)
        ]

        assert len(point_estimates) == 1

        point_estimates = point_estimates.iloc[0]

        for metric in metrics:

            values = group[metric].to_numpy()

            lower_bound, upper_bound = np.quantile(
                values,
                [alpha / 2, 1 - alpha / 2]
            )

            results.append({
                "Population": population,
                "Model": model_name,
                "Metric": metric,
                "Point Estimate": point_estimates[metric],
                "Bootstrap Mean": values.mean(),
                "Bootstrap Standard Error": values.std(ddof=1),
                "CI Lower": lower_bound,
                "CI Upper": upper_bound,
                "CI Width": upper_bound - lower_bound,
                "Bootstrap Repetitions": len(values)
            })

    return pd.DataFrame(results)

def plot_performance_confidence_intervals(
    confidence_intervals,
    metric,
    model_order,
    population_order,
    ylabel,
    title,
    reference_value=None,
    population_references=None
):
    """
    Visualise performance point estimates and percentile
    bootstrap confidence intervals.
    """

    fig, ax = plt.subplots(figsize=(10, 6))

    positions = np.arange(len(population_order))

    offsets = np.linspace(
        -0.2,
        0.2,
        len(model_order)
    )

    for offset, model_name in zip(offsets, model_order):

        model_results = (
            confidence_intervals.loc[
                (confidence_intervals["Metric"] == metric)
                & (confidence_intervals["Model"] == model_name)
            ]
            .set_index("Population")
            .loc[population_order]
        )

        x_positions = positions + offset

        # Plot point estimates
        points = ax.scatter(
            x_positions,
            model_results["Point Estimate"],
            s=50,
            label=model_name,
            zorder=3
        )

        # Plot confidence intervals
        ax.vlines(
            x_positions,
            model_results["CI Lower"],
            model_results["CI Upper"],
            colors=points.get_facecolor(),
            linewidth=1.5
        )

        # Add confidence interval caps
        for x, lower, upper in zip(
            x_positions,
            model_results["CI Lower"],
            model_results["CI Upper"]
        ):

            ax.hlines(
                [lower, upper],
                x - 0.035,
                x + 0.035,
                colors=points.get_facecolor(),
                linewidth=1.5
            )

    # Add common random-ranking reference
    if reference_value is not None:

        ax.axhline(
            reference_value,
            color="black",
            linestyle="--",
            linewidth=1,
            label="Random-Ranking Reference"
        )

    # Add population-specific prevalence references
    if population_references is not None:

        for position, population in enumerate(population_order):

            ax.hlines(
                population_references[population],
                position - 0.35,
                position + 0.35,
                colors="black",
                linestyles="--",
                linewidth=1.2,
                label="Default Prevalence" if position == 0 else None
            )

    ax.set_xticks(positions)
    ax.set_xticklabels(population_order)

    ax.set_xlabel("Evaluation Population")
    ax.set_ylabel(ylabel)
    # ax.set_title(title)

    ax.legend(title=None, loc="best")

    fig.tight_layout()

    return fig, ax

def calculate_performance_differences(
    performance,
    reference_population,
    comparison_populations,
    metrics
):
    """
    Calculate signed performance differences relative
    to a specified reference population.
    """

    results = []

    for model_name in performance["Model"].unique():

        model_performance = (
            performance.loc[
                performance["Model"] == model_name
            ]
            .set_index("Population")
        )

        for population in comparison_populations:

            for metric in metrics:

                reference_value = model_performance.loc[
                    reference_population,
                    metric
                ]

                comparison_value = model_performance.loc[
                    population,
                    metric
                ]

                difference = comparison_value - reference_value

                relative_change = (
                    difference / reference_value * 100
                    if reference_value != 0
                    else np.nan
                )

                results.append({
                    "Model": model_name,
                    "Metric": metric,
                    "Reference Population": reference_population,
                    "Comparison Population": population,
                    "Comparison": (
                        f"{reference_population} to {population}"
                    ),
                    "Reference Performance": reference_value,
                    "Comparison Performance": comparison_value,
                    "Performance Difference": difference,
                    "Relative Change (%)": relative_change
                })

    return pd.DataFrame(results)

def calculate_bootstrap_differences(
    bootstrap_replicates,
    reference_population,
    comparison_populations,
    metrics
):
    """
    Calculate performance differences using independently
    generated population-level bootstrap replicates.
    """

    results = []

    reference_replicates = bootstrap_replicates.loc[
        bootstrap_replicates["Population"] == reference_population,
        ["Model", "Bootstrap", *metrics]
    ]

    for population in comparison_populations:

        comparison_replicates = bootstrap_replicates.loc[
            bootstrap_replicates["Population"] == population,
            ["Model", "Bootstrap", *metrics]
        ]

        # Align bootstrap repetitions and classifiers
        merged = reference_replicates.merge(
            comparison_replicates,
            on=["Model", "Bootstrap"],
            suffixes=("_Reference", "_Comparison"),
            how="inner",
            validate="one_to_one"
        )

        assert len(merged) == len(reference_replicates)
        assert len(merged) == len(comparison_replicates)

        for metric in metrics:

            metric_differences = pd.DataFrame({
                "Model": merged["Model"],
                "Bootstrap": merged["Bootstrap"],
                "Metric": metric,
                "Reference Population": reference_population,
                "Comparison Population": population,
                "Comparison": (
                    f"{reference_population} to {population}"
                ),
                "Reference Performance": merged[
                    f"{metric}_Reference"
                ],
                "Comparison Performance": merged[
                    f"{metric}_Comparison"
                ]
            })

            metric_differences["Performance Difference"] = (
                metric_differences["Comparison Performance"]
                - metric_differences["Reference Performance"]
            )

            results.append(metric_differences)

    return pd.concat(
        results,
        ignore_index=True
    )

def summarise_difference_confidence_intervals(
    bootstrap_differences,
    performance_differences,
    confidence_level=0.95
):
    """
    Calculate percentile bootstrap confidence intervals
    for signed cross-population performance differences.
    """

    alpha = 1 - confidence_level

    results = []

    grouped = bootstrap_differences.groupby(
        ["Model", "Metric", "Comparison"],
        sort=False
    )

    for (model_name, metric, comparison), group in grouped:

        values = group["Performance Difference"].to_numpy()

        point_estimate = performance_differences.loc[
            (performance_differences["Model"] == model_name)
            & (performance_differences["Metric"] == metric)
            & (performance_differences["Comparison"] == comparison)
        ]

        assert len(point_estimate) == 1

        point_estimate = point_estimate.iloc[0]

        lower_bound, upper_bound = np.quantile(
            values,
            [alpha / 2, 1 - alpha / 2]
        )

        if upper_bound < 0:
            interpretation = "Decrease"

        elif lower_bound > 0:
            interpretation = "Increase"

        else:
            interpretation = "Inconclusive"

        results.append({
            "Model": model_name,
            "Metric": metric,
            "Reference Population": point_estimate[
                "Reference Population"
            ],
            "Comparison Population": point_estimate[
                "Comparison Population"
            ],
            "Comparison": comparison,
            "Reference Performance": point_estimate[
                "Reference Performance"
            ],
            "Comparison Performance": point_estimate[
                "Comparison Performance"
            ],
            "Performance Difference": point_estimate[
                "Performance Difference"
            ],
            "Relative Change (%)": point_estimate[
                "Relative Change (%)"
            ],
            "Bootstrap Mean Difference": values.mean(),
            "Bootstrap Standard Error": values.std(ddof=1),
            "CI Lower": lower_bound,
            "CI Upper": upper_bound,
            "CI Width": upper_bound - lower_bound,
            "Bootstrap Repetitions": len(values),
            "CI Interpretation": interpretation
        })

    return pd.DataFrame(results)

def plot_performance_difference_intervals(
    difference_ci,
    metric,
    model_order,
    comparison_populations,
    xlabel,
    title
):
    """
    Visualise signed performance differences and
    percentile bootstrap confidence intervals.
    """

    fig, ax = plt.subplots(figsize=(10, 6))

    positions = np.arange(len(model_order))

    offsets = np.linspace(
        -0.15,
        0.15,
        len(comparison_populations)
    )

    for offset, population in zip(
        offsets,
        comparison_populations
    ):

        results = (
            difference_ci.loc[
                (difference_ci["Metric"] == metric)
                & (
                    difference_ci["Comparison Population"]
                    == population
                )
            ]
            .set_index("Model")
            .loc[model_order]
        )

        y_positions = positions + offset

        # Plot point estimates
        points = ax.scatter(
            results["Performance Difference"],
            y_positions,
            s=55,
            label=f"OOS to {population}",
            zorder=3
        )

        # Plot confidence intervals
        ax.hlines(
            y_positions,
            results["CI Lower"],
            results["CI Upper"],
            colors=points.get_facecolor(),
            linewidth=1.8
        )

        # Add confidence interval caps
        for y, lower, upper in zip(
            y_positions,
            results["CI Lower"],
            results["CI Upper"]
        ):

            ax.vlines(
                [lower, upper],
                y - 0.04,
                y + 0.04,
                colors=points.get_facecolor(),
                linewidth=1.5
            )

    # Zero-difference reference
    ax.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
        label="No Difference"
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(model_order)

    ax.invert_yaxis()

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Model")
    # ax.set_title(title)

    ax.legend(title=None, loc="best")

    fig.tight_layout()

    return fig, ax

def verify_evaluation_artefacts(
    filenames,
    directory,
    artefact_type
):
    """
    Verify the existence and non-empty status
    of saved evaluation artefacts.
    """

    results = []

    for filename in filenames:

        file_path = directory / filename

        exists = file_path.is_file()

        file_size = (
            file_path.stat().st_size
            if exists
            else 0
        )

        results.append({
            "Artefact Type": artefact_type,
            "Filename": filename,
            "Exists": exists,
            "File Size (Bytes)": file_size,
            "File Size (MB)": file_size / (1024 ** 2),
            "Status": (
                "PASS"
                if exists and file_size > 0
                else "FAIL"
            )
        })

    return pd.DataFrame(results)

def verify_saved_evaluation_tables(
    expected_tables,
    directory
):
    """
    Compare saved CSV evaluation tables against
    their corresponding in-memory DataFrames.
    """

    results = []

    for filename, expected in expected_tables.items():

        file_path = directory / filename

        saved = pd.read_csv(
            file_path,
            float_precision="round_trip"
        )

        expected = expected.reset_index(drop=True)

        shape_match = saved.shape == expected.shape

        column_match = (
            saved.columns.tolist()
            == expected.columns.tolist()
        )

        try:

            pd.testing.assert_frame_equal(
                saved,
                expected,
                check_dtype=False,
                check_exact=False,
                rtol=1e-12,
                atol=1e-12
            )

            values_match = True

        except AssertionError:

            values_match = False

        results.append({
            "Filename": filename,
            "Expected Rows": len(expected),
            "Saved Rows": len(saved),
            "Shape Match": shape_match,
            "Column Match": column_match,
            "Values Match": values_match,
            "Status": (
                "PASS"
                if shape_match
                and column_match
                and values_match
                else "FAIL"
            )
        })

    return pd.DataFrame(results)