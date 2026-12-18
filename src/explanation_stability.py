import numpy as np
import pandas as pd

from scipy.special import expit
from itertools import combinations
from scipy.stats import rankdata
from scipy.stats import spearmanr, kendalltau

def generate_tree_shap_contributions(
    booster,
    X,
    model_features,
    num_iterations=None
):
    """
    Generate native LightGBM TreeSHAP contributions
    on the raw model output scale.
    """

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    if X.columns.tolist() != list(model_features):
        raise ValueError("Modelling predictor order mismatch.")

    if booster.feature_name() != list(model_features):
        raise ValueError("Booster predictor order mismatch.")

    if len(X) == 0:
        raise ValueError("Explanation sample is empty.")

    contributions = booster.predict(
        X,
        pred_contrib=True,
        num_iteration=num_iterations,
        validate_features=True
    )

    contributions = np.asarray(
        contributions,
        dtype=np.float64
    )

    expected_shape = (
        len(X),
        len(model_features) + 1
    )

    if contributions.shape != expected_shape:
        raise ValueError(
            f"Unexpected contribution shape: "
            f"{contributions.shape}. "
            f"Expected: {expected_shape}."
        )

    if not np.isfinite(contributions).all():
        raise ValueError(
            "Non-finite TreeSHAP contributions detected."
        )

    shap_values = contributions[:, :-1]

    base_values = contributions[:, -1]

    return shap_values, base_values

def draw_explanation_sample(
    df,
    sample_size,
    rng
):
    """
    Draw a reproducible random sample without
    replacement from an evaluation population.
    """

    if sample_size <= 0:
        raise ValueError("Sample size must be positive.")

    if sample_size > len(df):
        raise ValueError(
            "Sample size exceeds population size."
        )

    sample_indices = rng.choice(
        len(df),
        size=sample_size,
        replace=False
    )

    sample = (
        df.iloc[sample_indices]
        .copy()
        .reset_index(drop=True)
    )

    return sample

def match_saved_prediction_scores(
    sample,
    saved_predictions,
    identifier,
    target,
    prediction_column
):
    """
    Match explanation observations to saved
    prediction scores using unique identifiers.
    """

    if not sample[identifier].is_unique:
        raise ValueError(
            "Duplicate identifiers in explanation sample."
        )

    if not saved_predictions[identifier].is_unique:
        raise ValueError(
            "Duplicate identifiers in saved predictions."
        )

    matched = sample[
        [identifier, target]
    ].merge(
        saved_predictions[
            [identifier, target, prediction_column]
        ],
        on=identifier,
        how="left",
        sort=False,
        validate="one_to_one",
        suffixes=("_Sample", "_Saved")
    )

    if len(matched) != len(sample):
        raise ValueError("Prediction matching failed.")

    if not matched[identifier].equals(
        sample[identifier].reset_index(drop=True)
    ):
        raise ValueError(
            "Observation ordering changed during matching."
        )

    if not matched[f"{target}_Sample"].eq(
        matched[f"{target}_Saved"]
    ).all():
        raise ValueError("Matched target values differ.")

    scores = matched[prediction_column].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(scores).all():
        raise ValueError(
            "Missing or non-finite saved prediction scores."
        )

    if not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError(
            "Saved prediction scores are outside [0, 1]."
        )

    return scores

def validate_tree_shap_contributions(
    booster,
    pipeline,
    X,
    shap_values,
    base_values,
    saved_scores,
    inactive_feature_indices,
    num_iterations,
    sigmoid_parameter=1.0,
    additivity_atol=1e-8,
    additivity_rtol=1e-8,
    prediction_atol=1e-10,
    prediction_rtol=1e-10,
    inactive_atol=1e-12,
    base_value_atol=1e-10
):
    """
    Validate native TreeSHAP contributions against
    the frozen model and saved prediction scores.
    """

    raw_scores = np.asarray(
        booster.predict(
            X,
            raw_score=True,
            num_iteration=num_iterations,
            validate_features=True
        ),
        dtype=np.float64
    )

    booster_scores = np.asarray(
        booster.predict(
            X,
            num_iteration=num_iterations,
            validate_features=True
        ),
        dtype=np.float64
    )

    pipeline_scores = pipeline.predict_proba(X)[:, 1]

    reconstructed_raw_scores = (
        shap_values.sum(axis=1)
        + base_values
    )

    reconstructed_scores = expit(
        sigmoid_parameter * reconstructed_raw_scores
    )

    inactive_contributions = shap_values[
        :, inactive_feature_indices
    ]

    max_inactive_contribution = (
        float(np.abs(inactive_contributions).max())
        if inactive_contributions.size
        else 0.0
    )

    checks = {
        "Contribution Shape": (
            shap_values.shape == X.shape
        ),

        "Base Value Shape": (
            base_values.shape == (len(X),)
        ),

        "Finite Contributions": (
            np.isfinite(shap_values).all()
        ),

        "Finite Base Values": (
            np.isfinite(base_values).all()
        ),

        "Local Additivity": np.allclose(
            reconstructed_raw_scores,
            raw_scores,
            atol=additivity_atol,
            rtol=additivity_rtol
        ),

        "Prediction Reconstruction": np.allclose(
            reconstructed_scores,
            booster_scores,
            atol=prediction_atol,
            rtol=prediction_rtol
        ),

        "Pipeline Prediction Consistency": np.allclose(
            booster_scores,
            pipeline_scores,
            atol=prediction_atol,
            rtol=prediction_rtol
        ),

        "Saved Prediction Consistency": np.allclose(
            pipeline_scores,
            saved_scores,
            atol=prediction_atol,
            rtol=prediction_rtol
        ),

        "Inactive Predictor Contributions": (
            max_inactive_contribution <= inactive_atol
        ),

        "Base Value Consistency": np.allclose(
            base_values,
            base_values[0],
            atol=base_value_atol,
            rtol=0
        )
    }

    diagnostics = {
        "Observations": len(X),

        "Predictors": X.shape[1],

        "Contribution Columns": shap_values.shape[1],

        "Inactive Predictors": len(inactive_feature_indices),

        "Maximum Additivity Error": float(
            np.abs(
                reconstructed_raw_scores - raw_scores
            ).max()
        ),

        "Mean Additivity Error": float(
            np.abs(
                reconstructed_raw_scores - raw_scores
            ).mean()
        ),

        "Maximum Prediction Reconstruction Error": float(
            np.abs(
                reconstructed_scores - booster_scores
            ).max()
        ),

        "Maximum Pipeline Prediction Error": float(
            np.abs(
                booster_scores - pipeline_scores
            ).max()
        ),

        "Maximum Saved Prediction Error": float(
            np.abs(
                pipeline_scores - saved_scores
            ).max()
        ),

        "Maximum Inactive Contribution": (
            max_inactive_contribution
        ),

        "Mean Base Value": float(
            base_values.mean()
        ),

        "Minimum Base Value": float(
            base_values.min()
        ),

        "Maximum Base Value": float(
            base_values.max()
        ),

        "Base Value Range": float(
            np.ptp(base_values)
        )
    }

    return checks, diagnostics

def generate_repeated_explanation_samples(
    df,
    population,
    repetition_seeds,
    sample_size,
    identifier,
    target
):
    """
    Generate repeated explanation sample memberships
    using independent random number streams.
    """

    if not df[identifier].is_unique:
        raise ValueError(
            "Population contains duplicate identifiers."
        )

    if df[identifier].isna().any():
        raise ValueError(
            "Population contains missing identifiers."
        )

    sample_records = []

    sample_summary_records = []

    sampling_frame = df[[identifier, target]]

    for repetition, seed in repetition_seeds.items():

        rng = np.random.default_rng(seed)

        sample = draw_explanation_sample(
            df=sampling_frame,
            sample_size=sample_size,
            rng=rng
        )

        sample["Population"] = population

        sample["Repetition"] = repetition

        sample["Sample Position"] = np.arange(
            1,
            len(sample) + 1
        )

        sample_records.append(sample)

        sample_summary_records.append({
            "Population": population,
            "Repetition": repetition,
            "Population Size": len(df),
            "Sample Size": len(sample),
            "Unique Identifiers": sample[
                identifier
            ].nunique(),
            "Defaults": int(sample[target].sum()),
            "Non-defaults": int(
                (sample[target] == 0).sum()
            ),
            "Default (%)": sample[target].mean() * 100
        })

    sample_membership = pd.concat(
        sample_records,
        ignore_index=True
    )

    sample_summary = pd.DataFrame(
        sample_summary_records
    )

    return sample_membership, sample_summary

def summarise_explanation_sampling_coverage(
    sample_membership,
    population_summary,
    identifier,
    sample_size,
    repetitions
):
    """
    Summarise observed and expected population
    coverage across repeated explanation samples.
    """

    coverage_records = []

    for population, group in sample_membership.groupby(
        "Population",
        sort=False
    ):

        population_size = int(
            population_summary.loc[
                population_summary["Dataset"] == population,
                "Observations"
            ].iloc[0]
        )

        selection_counts = group[
            identifier
        ].value_counts()

        unique_observations = len(selection_counts)

        total_observations = len(group)

        expected_unique_observations = (
            population_size
            * (
                1
                - (
                    1 - sample_size / population_size
                ) ** repetitions
            )
        )

        coverage_records.append({
            "Population": population,

            "Population Size": population_size,

            "Total Sampled Observations": (
                total_observations
            ),

            "Unique Sampled Observations": (
                unique_observations
            ),

            "Repeated Selections": (
                total_observations - unique_observations
            ),

            "Unique Population Coverage (%)": (
                unique_observations
                / population_size
                * 100
            ),

            "Expected Unique Observations": (
                expected_unique_observations
            ),

            "Expected Population Coverage (%)": (
                expected_unique_observations
                / population_size
                * 100
            ),

            "Observations Selected Multiple Times": int(
                (selection_counts > 1).sum()
            ),

            "Maximum Selection Frequency": int(
                selection_counts.max()
            )
        })

    return pd.DataFrame(coverage_records)

def calculate_explanation_sample_overlap(
    sample_membership,
    population_summary,
    identifier
):
    """
    Calculate observation overlap across unique
    pairs of sampling repetitions.
    """

    overlap_records = []

    for population, population_samples in (
        sample_membership.groupby(
            "Population",
            sort=False
        )
    ):

        population_size = int(
            population_summary.loc[
                population_summary["Dataset"] == population,
                "Observations"
            ].iloc[0]
        )

        sample_sets = {
            repetition: set(group[identifier])
            for repetition, group
            in population_samples.groupby(
                "Repetition",
                sort=True
            )
        }

        for repetition_a, repetition_b in combinations(
            sample_sets,
            2
        ):

            sample_a = sample_sets[repetition_a]

            sample_b = sample_sets[repetition_b]

            intersection_size = len(
                sample_a.intersection(sample_b)
            )

            union_size = len(
                sample_a.union(sample_b)
            )

            expected_intersection = (
                len(sample_a)
                * len(sample_b)
                / population_size
            )

            overlap_records.append({
                "Population": population,

                "Repetition A": repetition_a,

                "Repetition B": repetition_b,

                "Sample A Size": len(sample_a),

                "Sample B Size": len(sample_b),

                "Shared Observations": intersection_size,

                "Union Size": union_size,

                "Overlap Coefficient": (
                    intersection_size
                    / min(len(sample_a), len(sample_b))
                ),

                "Jaccard Similarity": (
                    intersection_size / union_size
                ),

                "Expected Shared Observations": (
                    expected_intersection
                )
            })

    return pd.DataFrame(overlap_records)

def validate_explanation_samples(
    sample_membership,
    population_df,
    population,
    repetition_seeds,
    sample_size,
    identifier,
    target
):
    """
    Validate repeated sample membership and
    reproducibility against the source population.
    """

    population_samples = sample_membership.loc[
        sample_membership["Population"] == population
    ]

    population_targets = population_df.set_index(
        identifier
    )[target]

    validation_records = []

    for repetition, seed in repetition_seeds.items():

        sample = (
            population_samples.loc[
                population_samples["Repetition"]
                == repetition
            ]
            .reset_index(drop=True)
        )

        matched_targets = sample[
            identifier
        ].map(population_targets)

        reconstructed_sample = draw_explanation_sample(
            df=population_df[[identifier, target]],
            sample_size=sample_size,
            rng=np.random.default_rng(seed)
        )

        checks = {
            "Sample Size": (
                len(sample) == sample_size
            ),

            "Unique Identifiers": (
                sample[identifier].is_unique
            ),

            "No Missing Identifiers": (
                sample[identifier].notna().all()
            ),

            "Population Membership": (
                sample[identifier]
                .isin(population_targets.index)
                .all()
            ),

            "Binary Target": (
                sample[target].isin([0, 1]).all()
            ),

            "Target Consistency": (
                matched_targets.notna().all()
                and np.array_equal(
                    matched_targets.to_numpy(),
                    sample[target].to_numpy()
                )
            ),

            "Sample Position": np.array_equal(
                sample["Sample Position"].to_numpy(),
                np.arange(1, sample_size + 1)
            ),

            "Reproducible Identifiers": np.array_equal(
                sample[identifier].to_numpy(),
                reconstructed_sample[identifier].to_numpy()
            ),

            "Reproducible Targets": np.array_equal(
                sample[target].to_numpy(),
                reconstructed_sample[target].to_numpy()
            )
        }

        for check, passed in checks.items():

            validation_records.append({
                "Population": population,
                "Repetition": repetition,
                "Validation Check": check,
                "Passed": bool(passed),
                "Status": "PASS" if passed else "FAIL"
            })

    return pd.DataFrame(validation_records)

def reconstruct_explanation_sample(
    indexed_population,
    sample_membership,
    model_features,
    identifier,
    target
):
    """
    Reconstruct an explanation sample using its
    previously saved observation identifiers.
    """

    membership = (
        sample_membership
        .sort_values("Sample Position")
        .reset_index(drop=True)
    )

    if not indexed_population.index.is_unique:
        raise ValueError(
            "Population identifiers are not unique."
        )

    if not membership[identifier].is_unique:
        raise ValueError(
            "Sample identifiers are not unique."
        )

    if not np.array_equal(
        membership["Sample Position"].to_numpy(),
        np.arange(1, len(membership) + 1)
    ):
        raise ValueError(
            "Invalid sample position ordering."
        )

    sample_identifiers = membership[
        identifier
    ].tolist()

    if not membership[identifier].isin(
        indexed_population.index
    ).all():
        raise ValueError(
            "Sample identifiers are missing from the population."
        )

    reconstructed_sample = (
        indexed_population.loc[
            sample_identifiers,
            [target] + list(model_features)
        ]
        .reset_index()
    )

    if not np.array_equal(
        reconstructed_sample[identifier].to_numpy(),
        membership[identifier].to_numpy()
    ):
        raise ValueError(
            "Reconstructed identifier ordering differs."
        )

    if not np.array_equal(
        reconstructed_sample[target].to_numpy(),
        membership[target].to_numpy()
    ):
        raise ValueError(
            "Reconstructed target values differ."
        )

    X = reconstructed_sample[model_features]

    if X.columns.tolist() != list(model_features):
        raise ValueError(
            "Reconstructed predictor ordering differs."
        )

    return reconstructed_sample

def calculate_global_shap_importance(
    shap_values,
    model_features,
    active_features,
    population,
    repetition,
    rank_tie_method="average"
):
    """
    Calculate global SHAP importance and full-space
    and active-space predictor ranks.
    """

    if shap_values.ndim != 2:
        raise ValueError(
            "SHAP values must be a two-dimensional array."
        )

    if shap_values.shape[0] == 0:
        raise ValueError(
            "SHAP contribution matrix is empty."
        )

    if shap_values.shape[1] != len(model_features):
        raise ValueError(
            "SHAP predictor count mismatch."
        )

    if not np.isfinite(shap_values).all():
        raise ValueError(
            "Non-finite SHAP contributions detected."
        )

    mean_absolute_shap = np.abs(
        shap_values
    ).mean(axis=0)

    total_importance = mean_absolute_shap.sum()

    if total_importance <= 0:
        raise ValueError(
            "Total global SHAP importance is not positive."
        )

    importance = pd.DataFrame({
        "Population": population,
        "Repetition": repetition,
        "Feature": model_features,
        "Mean Absolute SHAP": mean_absolute_shap,
        "Normalised Importance": (
            mean_absolute_shap / total_importance
        )
    })

    importance["Active"] = importance[
        "Feature"
    ].isin(active_features)

    importance["Full Rank"] = rankdata(
        -importance["Mean Absolute SHAP"].to_numpy(),
        method=rank_tie_method
    )

    importance["Active Rank"] = np.nan

    active_mask = importance["Active"]

    importance.loc[
        active_mask,
        "Active Rank"
    ] = rankdata(
        -importance.loc[
            active_mask,
            "Mean Absolute SHAP"
        ].to_numpy(),
        method=rank_tie_method
    )

    return importance

def summarise_global_shap_importance(
    importance,
    zero_atol=1e-12
):
    """
    Summarise the importance characteristics of
    a single explanation repetition.
    """

    active_importance = importance.loc[
        importance["Active"]
    ]

    inactive_importance = importance.loc[
        ~importance["Active"]
    ]

    values = importance[
        "Mean Absolute SHAP"
    ]

    active_values = active_importance[
        "Mean Absolute SHAP"
    ]

    inactive_values = inactive_importance[
        "Mean Absolute SHAP"
    ]

    return {
        "Population": importance["Population"].iloc[0],

        "Repetition": int(
            importance["Repetition"].iloc[0]
        ),

        "Full Predictors": len(importance),

        "Active Predictors": len(active_importance),

        "Inactive Predictors": len(inactive_importance),

        "Total Mean Absolute SHAP": float(
            values.sum()
        ),

        "Maximum Mean Absolute SHAP": float(
            values.max()
        ),

        "Normalised Importance Sum": float(
            importance["Normalised Importance"].sum()
        ),

        "Exact Zero Predictors": int(
            values.eq(0).sum()
        ),

        "Near-Zero Predictors": int(
            values.le(zero_atol).sum()
        ),

        "Active Exact Zero Predictors": int(
            active_values.eq(0).sum()
        ),

        "Active Near-Zero Predictors": int(
            active_values.le(zero_atol).sum()
        ),

        "Inactive Exact Zero Predictors": int(
            inactive_values.eq(0).sum()
        ),

        "Maximum Inactive Importance": float(
            inactive_values.max()
        ),

        "Active Importance Share": float(
            active_importance[
                "Normalised Importance"
            ].sum()
        )
    }

def validate_global_shap_importance(
    importance,
    model_features,
    active_features,
    inactive_features,
    normalisation_atol=1e-10,
    inactive_atol=1e-12
):
    """
    Validate the completeness and numerical integrity
    of a global SHAP importance vector.
    """

    active_importance = importance.loc[
        importance["Active"]
    ]

    inactive_importance = importance.loc[
        ~importance["Active"]
    ]

    values = importance[
        "Mean Absolute SHAP"
    ].to_numpy()

    normalised_values = importance[
        "Normalised Importance"
    ].to_numpy()

    full_ranks = importance[
        "Full Rank"
    ].to_numpy()

    active_ranks = active_importance[
        "Active Rank"
    ].to_numpy()

    expected_full_rank_sum = (
        len(model_features)
        * (len(model_features) + 1)
        / 2
    )

    expected_active_rank_sum = (
        len(active_features)
        * (len(active_features) + 1)
        / 2
    )

    checks = {
        "Full Predictor Count": (
            len(importance) == len(model_features)
        ),

        "Unique Predictors": (
            importance["Feature"].is_unique
        ),

        "Predictor Ordering": (
            importance["Feature"].tolist()
            == list(model_features)
        ),

        "Active Predictor Set": (
            set(active_importance["Feature"])
            == set(active_features)
        ),

        "Inactive Predictor Set": (
            set(inactive_importance["Feature"])
            == set(inactive_features)
        ),

        "Finite Importance": (
            np.isfinite(values).all()
        ),

        "Non-negative Importance": (
            (values >= 0).all()
        ),

        "Positive Total Importance": (
            values.sum() > 0
        ),

        "Finite Normalised Importance": (
            np.isfinite(normalised_values).all()
        ),

        "Normalised Importance Range": (
            (
                (normalised_values >= 0)
                & (normalised_values <= 1)
            ).all()
        ),

        "Normalised Importance Sum": np.isclose(
            normalised_values.sum(),
            1.0,
            atol=normalisation_atol,
            rtol=0
        ),

        "Inactive Importance": (
            inactive_importance[
                "Mean Absolute SHAP"
            ].le(inactive_atol).all()
        ),

        "Full Rank Range": (
            importance["Full Rank"]
            .between(1, len(model_features))
            .all()
        ),

        "Active Rank Range": (
            active_importance["Active Rank"]
            .between(1, len(active_features))
            .all()
        ),

        "Inactive Rank Exclusion": (
            inactive_importance["Active Rank"]
            .isna()
            .all()
        ),

        "Full Rank Sum": np.isclose(
            full_ranks.sum(),
            expected_full_rank_sum,
            atol=normalisation_atol,
            rtol=0
        ),

        "Active Rank Sum": np.isclose(
            active_ranks.sum(),
            expected_active_rank_sum,
            atol=normalisation_atol,
            rtol=0
        )
    }

    return checks

def summarise_population_shap_importance(
    global_importance,
    rank_tie_method="average"
):
    """
    Summarise repeated global SHAP importance
    estimates within each evaluation population.
    """

    summary = (
        global_importance
        .groupby(
            [
                "Population",
                "Feature",
                "Active",
                "Feature Family",
                "Predictor Type"
            ],
            sort=False
        )
        .agg(
            Repetitions=(
                "Repetition", "size"
            ),

            Mean_Importance=(
                "Mean Absolute SHAP", "mean"
            ),

            SD_Importance=(
                "Mean Absolute SHAP", "std"
            ),

            Median_Importance=(
                "Mean Absolute SHAP", "median"
            ),

            Minimum_Importance=(
                "Mean Absolute SHAP", "min"
            ),

            Maximum_Importance=(
                "Mean Absolute SHAP", "max"
            ),

            Importance_Q025=(
                "Mean Absolute SHAP",
                lambda x: x.quantile(0.025)
            ),

            Importance_Q975=(
                "Mean Absolute SHAP",
                lambda x: x.quantile(0.975)
            ),

            Mean_Normalised_Importance=(
                "Normalised Importance", "mean"
            ),

            Mean_Full_Rank=(
                "Full Rank", "mean"
            ),

            SD_Full_Rank=(
                "Full Rank", "std"
            ),

            Mean_Active_Rank=(
                "Active Rank", "mean"
            ),

            SD_Active_Rank=(
                "Active Rank", "std"
            )
        )
        .reset_index()
    )

    summary["Coefficient of Variation"] = (
        np.divide(
            summary["SD_Importance"].to_numpy(),
            summary["Mean_Importance"].to_numpy(),
            out=np.full(len(summary), np.nan),
            where=summary["Mean_Importance"].to_numpy() > 0
        )
    )

    summary["Population Full Rank"] = (
        summary
        .groupby("Population", sort=False)[
            "Mean_Importance"
        ]
        .rank(
            ascending=False,
            method=rank_tie_method
        )
    )

    summary["Population Active Rank"] = np.nan

    active_mask = summary["Active"]

    summary.loc[
        active_mask,
        "Population Active Rank"
    ] = (
        summary.loc[active_mask]
        .groupby("Population", sort=False)[
            "Mean_Importance"
        ]
        .rank(
            ascending=False,
            method=rank_tie_method
        )
    )

    return summary

def calculate_importance_tie_diagnostics(
    global_importance
):
    """
    Quantify exact importance ties within the
    full and active predictor spaces.
    """

    tie_records = []

    for (population, repetition), group in (
        global_importance.groupby(
            ["Population", "Repetition"],
            sort=False
        )
    ):

        predictor_spaces = {
            "Full": group,
            "Active": group.loc[group["Active"]]
        }

        for space, space_importance in (
            predictor_spaces.items()
        ):

            values = space_importance[
                "Mean Absolute SHAP"
            ]

            value_counts = values.value_counts()

            tied_groups = value_counts.loc[
                value_counts > 1
            ]

            tied_predictors = int(
                tied_groups.sum()
            )

            predictor_count = len(values)

            tied_pairs = int(
                (
                    tied_groups
                    * (tied_groups - 1)
                    // 2
                ).sum()
            )

            total_pairs = (
                predictor_count
                * (predictor_count - 1)
                // 2
            )

            tie_records.append({
                "Population": population,

                "Repetition": repetition,

                "Predictor Space": space,

                "Predictors": predictor_count,

                "Unique Importance Values": (
                    len(value_counts)
                ),

                "Exact Zero Predictors": int(
                    values.eq(0).sum()
                ),

                "Tie Groups": len(tied_groups),

                "Tied Predictors": tied_predictors,

                "Tied Predictors (%)": (
                    tied_predictors
                    / predictor_count
                    * 100
                ),

                "Largest Tie Group": (
                    int(tied_groups.max())
                    if not tied_groups.empty
                    else 0
                ),

                "Tied Predictor Pairs": tied_pairs,

                "Total Predictor Pairs": total_pairs,

                "Tied Predictor Pairs (%)": (
                    tied_pairs / total_pairs * 100
                    if total_pairs > 0
                    else 0.0
                )
            })

    return pd.DataFrame(tie_records)

def calculate_importance_convergence(
    global_importance,
    convergence_repetitions
):
    """
    Examine cumulative global importance convergence
    within the fixed active predictor space.
    """

    convergence_records = []

    active_importance = global_importance.loc[
        global_importance["Active"]
    ]

    for population, group in (
        active_importance.groupby(
            "Population",
            sort=False
        )
    ):

        importance_matrix = group.pivot(
            index="Repetition",
            columns="Feature",
            values="Mean Absolute SHAP"
        ).sort_index()

        if importance_matrix.isna().any().any():
            raise ValueError(
                "Incomplete importance matrix."
            )

        final_importance = (
            importance_matrix.mean(axis=0).to_numpy()
        )

        final_total = final_importance.sum()

        if final_total <= 0:
            raise ValueError(
                "Final total importance is not positive."
            )

        for repetitions in convergence_repetitions:

            cumulative_importance = (
                importance_matrix
                .iloc[:repetitions]
                .mean(axis=0)
                .to_numpy()
            )

            absolute_difference = np.abs(
                cumulative_importance
                - final_importance
            )

            correlation = spearmanr(
                cumulative_importance,
                final_importance
            ).statistic

            convergence_records.append({
                "Population": population,

                "Predictor Space": "Active",

                "Repetitions": repetitions,

                "Reference Repetitions": (
                    len(importance_matrix)
                ),

                "Spearman Correlation": float(
                    correlation
                ),

                "Mean Absolute Importance Difference": float(
                    absolute_difference.mean()
                ),

                "Maximum Absolute Importance Difference": float(
                    absolute_difference.max()
                ),

                "Relative L1 Difference": float(
                    absolute_difference.sum()
                    / final_total
                )
            })

    return pd.DataFrame(convergence_records)

def calculate_explanation_stability(
    reference_importance,
    comparison_importance,
    top_k_values=(5, 10, 20)
):
    """
    Compare two aligned global SHAP importance vectors.
    """
    if not reference_importance.index.equals(
        comparison_importance.index
    ):
        raise ValueError("Predictor indices are not aligned.")

    if not reference_importance.index.is_unique:
        raise ValueError("Duplicate predictors detected.")

    reference_values = reference_importance.to_numpy()
    comparison_values = comparison_importance.to_numpy()

    if not (
        np.isfinite(reference_values).all()
        and np.isfinite(comparison_values).all()
    ):
        raise ValueError("Non-finite importance values detected.")

    if (
        (reference_values < 0).any()
        or (comparison_values < 0).any()
    ):
        raise ValueError("Negative importance values detected.")

    results = {
        "Spearman Correlation": spearmanr(
            reference_values,
            comparison_values
        ).statistic,

        "Kendall Tau-b": kendalltau(
            reference_values,
            comparison_values,
            variant="b"
        ).statistic
    }

    # Descending importance, with alphabetical tie-breaking
    reference_order = reference_importance.sort_index().sort_values(
        ascending=False,
        kind="stable"
    )

    comparison_order = comparison_importance.sort_index().sort_values(
        ascending=False,
        kind="stable"
    )

    for k in top_k_values:
        if not 1 <= k < len(reference_importance):
            raise ValueError(f"Invalid top-k value: {k}")

        reference_top_k = set(reference_order.head(k).index)
        comparison_top_k = set(comparison_order.head(k).index)

        results[f"Top-{k} Overlap"] = (
            len(reference_top_k & comparison_top_k) / k
        )

        results[f"Top-{k} Reference Boundary Tie"] = bool(
            reference_order.iloc[k - 1] == reference_order.iloc[k]
        )

        results[f"Top-{k} Comparison Boundary Tie"] = bool(
            comparison_order.iloc[k - 1] == comparison_order.iloc[k]
        )

    return results

def summarise_explanation_stability(
    stability_results,
    group_columns,
    metric_columns
):
    """
    Summarise descriptive distributions of stability metrics.
    """
    long_results = stability_results.melt(
        id_vars=group_columns,
        value_vars=metric_columns,
        var_name="Metric",
        value_name="Stability"
    )

    summary = (
        long_results
        .groupby(group_columns + ["Metric"], sort=False)
        ["Stability"]
        .agg(
            Comparisons="count",
            Mean="mean",
            SD="std",
            Median="median",
            Minimum="min",
            Q025=lambda x: x.quantile(0.025),
            Q975=lambda x: x.quantile(0.975),
            Maximum="max"
        )
        .reset_index()
    )

    return summary