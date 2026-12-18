import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def summarise_numeric_distributions(
    df,
    population,
    numeric_features
):
    """
    Calculate descriptive statistics for numeric predictors.
    """

    results = []

    for feature in numeric_features:

        values = df[feature]
        observed = values.dropna()

        results.append({
            "Population": population,
            "Feature": feature,
            "Observations": len(values),
            "Non-missing Count": len(observed),
            "Missing Count": int(values.isna().sum()),
            "Missing (%)": values.isna().mean() * 100,
            "Mean": observed.mean(),
            "Standard Deviation": observed.std(),
            "Minimum": observed.min(),
            "5th Percentile": observed.quantile(0.05),
            "25th Percentile": observed.quantile(0.25),
            "Median": observed.median(),
            "75th Percentile": observed.quantile(0.75),
            "95th Percentile": observed.quantile(0.95),
            "Maximum": observed.max()
        })

    return pd.DataFrame(results)

def summarise_indicator_distributions(
    df,
    population,
    indicator_features
):
    """
    Calculate category proportions for binary indicators.
    """

    results = []

    for feature in indicator_features:

        values = df[feature]

        n_observations = len(values)

        zero_count = int((values == 0).sum())
        one_count = int((values == 1).sum())
        missing_count = int(values.isna().sum())

        assert (
            zero_count + one_count + missing_count
            == n_observations
        )

        results.append({
            "Population": population,
            "Feature": feature,
            "Observations": n_observations,
            "Zero Count": zero_count,
            "One Count": one_count,
            "Missing Count": missing_count,
            "Zero (%)": zero_count / n_observations * 100,
            "One (%)": one_count / n_observations * 100,
            "Missing (%)": missing_count / n_observations * 100
        })

    return pd.DataFrame(results)

def calculate_indicator_differences(
    indicator_summary,
    reference_population,
    comparison_populations
):
    """
    Calculate changes in binary indicator prevalence
    and missingness relative to the reference population.
    """

    results = []

    reference = indicator_summary.loc[
        indicator_summary["Population"] == reference_population,
        ["Feature", "One (%)", "Missing (%)"]
    ]

    for population in comparison_populations:

        comparison = indicator_summary.loc[
            indicator_summary["Population"] == population,
            ["Feature", "One (%)", "Missing (%)"]
        ]

        merged = reference.merge(
            comparison,
            on="Feature",
            suffixes=("_Reference", "_Comparison"),
            validate="one_to_one"
        )

        assert len(merged) == len(reference)
        assert len(merged) == len(comparison)

        merged["Reference Population"] = reference_population
        merged["Comparison Population"] = population

        merged["Indicator Difference (pp)"] = (
            merged["One (%)_Comparison"]
            - merged["One (%)_Reference"]
        )

        merged["Absolute Indicator Difference (pp)"] = (
            merged["Indicator Difference (pp)"].abs()
        )

        merged["Missingness Difference (pp)"] = (
            merged["Missing (%)_Comparison"]
            - merged["Missing (%)_Reference"]
        )

        results.append(merged)

    return pd.concat(results, ignore_index=True)

def define_reference_bins(
    values,
    predictor_type,
    n_bins=10
):
    """
    Define fixed predictor bins using the reference population.
    """

    if predictor_type == "Binary":

        return {
            "Type": "Binary",
            "Categories": ["0", "1", "Missing"]
        }

    observed = values.dropna().to_numpy(dtype=np.float64)

    assert len(observed) > 0
    assert np.isfinite(observed).all()

    unique_values = np.unique(observed)

    # Handle constant numeric predictors
    if len(unique_values) == 1:

        return {
            "Type": "Constant Numeric",
            "Reference Value": float(unique_values[0]),
            "Categories": [
                "Below Reference",
                "Equal to Reference",
                "Above Reference",
                "Missing"
            ]
        }

    # Preserve distinct values for low-cardinality numeric predictors
    if len(unique_values) <= n_bins:

        return {
            "Type": "Discrete Numeric",
            "Reference Values": unique_values.tolist(),
            "Categories": [
                *[str(value) for value in unique_values],
                "Other Observed Value",
                "Missing"
            ]
        }

    # Calculate internal reference quantile boundaries
    quantiles = np.linspace(0, 1, n_bins + 1)

    internal_edges = np.unique(
        np.quantile(observed, quantiles[1:-1])
    )

    edges = np.r_[
        -np.inf,
        internal_edges,
        np.inf
    ]

    return {
        "Type": "Quantile Numeric",
        "Edges": edges,
        "Categories": [
            *[
                f"Bin {index + 1}"
                for index in range(len(edges) - 1)
            ],
            "Missing"
        ]
    }

def calculate_bin_counts(values, bin_definition):
    """
    Count observations using fixed reference-derived bins.
    """

    missing_count = int(values.isna().sum())

    observed = values.dropna().to_numpy(dtype=np.float64)

    assert np.isfinite(observed).all()

    bin_type = bin_definition["Type"]

    if bin_type == "Binary":

        assert np.isin(observed, [0, 1]).all()

        counts = np.array([
            np.sum(observed == 0),
            np.sum(observed == 1),
            missing_count
        ])

    elif bin_type == "Constant Numeric":

        reference_value = bin_definition["Reference Value"]

        counts = np.array([
            np.sum(observed < reference_value),
            np.sum(observed == reference_value),
            np.sum(observed > reference_value),
            missing_count
        ])

    elif bin_type == "Discrete Numeric":

        reference_values = np.asarray(
            bin_definition["Reference Values"]
        )

        category_counts = [
            np.sum(observed == value)
            for value in reference_values
        ]

        other_count = np.sum(
            ~np.isin(observed, reference_values)
        )

        counts = np.array([
            *category_counts,
            other_count,
            missing_count
        ])

    elif bin_type == "Quantile Numeric":

        numeric_counts, _ = np.histogram(
            observed,
            bins=bin_definition["Edges"]
        )

        counts = np.r_[
            numeric_counts,
            missing_count
        ]

    else:

        raise ValueError(f"Unsupported bin type: {bin_type}")

    assert counts.sum() == len(values)

    assert len(counts) == len(
        bin_definition["Categories"]
    )

    return counts

def calculate_psi(
    reference_counts,
    comparison_counts,
    epsilon=1e-6
):
    """
    Calculate PSI using aligned category counts and
    normalised epsilon-smoothed proportions.
    """

    reference_counts = np.asarray(
        reference_counts,
        dtype=np.float64
    )

    comparison_counts = np.asarray(
        comparison_counts,
        dtype=np.float64
    )

    assert reference_counts.shape == comparison_counts.shape
    assert reference_counts.sum() > 0
    assert comparison_counts.sum() > 0
    assert (reference_counts >= 0).all()
    assert (comparison_counts >= 0).all()
    assert epsilon > 0

    reference_proportions = (
        reference_counts / reference_counts.sum()
    )

    comparison_proportions = (
        comparison_counts / comparison_counts.sum()
    )

    # Exclude categories absent from both populations
    occupied = (
        (reference_counts > 0)
        | (comparison_counts > 0)
    )

    reference_proportions = reference_proportions[occupied]
    comparison_proportions = comparison_proportions[occupied]

    # Address zero proportions
    reference_proportions = np.maximum(
        reference_proportions,
        epsilon
    )

    comparison_proportions = np.maximum(
        comparison_proportions,
        epsilon
    )

    # Restore valid probability distributions
    reference_proportions /= reference_proportions.sum()
    comparison_proportions /= comparison_proportions.sum()

    psi_components = (
        comparison_proportions - reference_proportions
    ) * np.log(
        comparison_proportions / reference_proportions
    )

    psi = float(psi_components.sum())

    return psi

def classify_psi(psi):
    """
    Classify PSI using conventional monitoring thresholds.
    """

    if psi < 0.10:
        return "Low"

    elif psi < 0.25:
        return "Moderate"

    else:
        return "High"

def prepare_reference_distributions(
    df,
    model_features,
    indicator_features,
    n_bins=10
):
    """
    Prepare fixed reference bins and reference bin counts.
    """

    reference_distributions = {}

    indicator_set = set(indicator_features)

    for feature in model_features:

        predictor_type = (
            "Binary"
            if feature in indicator_set
            else "Numeric"
        )

        bin_definition = define_reference_bins(
            df[feature],
            predictor_type,
            n_bins=n_bins
        )

        reference_counts = calculate_bin_counts(
            df[feature],
            bin_definition
        )

        reference_distributions[feature] = {
            "Predictor Type": predictor_type,
            "Bin Definition": bin_definition,
            "Reference Counts": reference_counts
        }

    return reference_distributions

def calculate_population_psi(
    df,
    population,
    reference_population,
    reference_distributions,
    epsilon=1e-6
):
    """
    Calculate feature-level PSI relative to fixed
    reference predictor distributions.
    """

    results = []
    bin_results = []

    for feature, reference in reference_distributions.items():

        bin_definition = reference["Bin Definition"]

        reference_counts = reference["Reference Counts"]

        comparison_counts = calculate_bin_counts(
            df[feature],
            bin_definition
        )

        psi = calculate_psi(
            reference_counts,
            comparison_counts,
            epsilon
        )

        results.append({
            "Feature": feature,
            "Predictor Type": reference["Predictor Type"],
            "Binning Method": bin_definition["Type"],
            "Reference Population": reference_population,
            "Comparison Population": population,
            "Number of Bins": len(reference_counts),
            "PSI": psi,
            "PSI Classification": classify_psi(psi)
        })

        # Preserve individual category counts
        for category, ref_count, comp_count in zip(
            bin_definition["Categories"],
            reference_counts,
            comparison_counts
        ):

            bin_results.append({
                "Feature": feature,
                "Reference Population": reference_population,
                "Comparison Population": population,
                "Category": category,
                "Reference Count": int(ref_count),
                "Comparison Count": int(comp_count),
                "Reference Proportion": (
                    ref_count / reference_counts.sum()
                ),
                "Comparison Proportion": (
                    comp_count / comparison_counts.sum()
                )
            })

    return (
        pd.DataFrame(results),
        pd.DataFrame(bin_results)
    )

def summarise_psi(predictor_psi, group_columns):
    """
    Calculate explicitly defined predictor-level
    PSI aggregation statistics.
    """

    summary = (
        predictor_psi
        .groupby(group_columns, sort=False)
        .agg(
            Predictor_Count=("Feature", "size"),
            Mean_PSI=("PSI", "mean"),
            Median_PSI=("PSI", "median"),
            Maximum_PSI=("PSI", "max"),
            Sum_PSI=("PSI", "sum"),
            Low_PSI_Count=(
                "PSI Classification",
                lambda values: (values == "Low").sum()
            ),
            Moderate_PSI_Count=(
                "PSI Classification",
                lambda values: (values == "Moderate").sum()
            ),
            High_PSI_Count=(
                "PSI Classification",
                lambda values: (values == "High").sum()
            )
        )
        .reset_index()
    )

    summary["Moderate_or_High_PSI_Count"] = (
        summary["Moderate_PSI_Count"]
        + summary["High_PSI_Count"]
    )

    summary["Moderate_or_High_PSI (%)"] = (
        summary["Moderate_or_High_PSI_Count"]
        / summary["Predictor_Count"]
        * 100
    )

    return summary

