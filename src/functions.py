import numpy as np
import pandas as pd


# ============================================================
# DATA AUDIT FUNCTIONS
# ============================================================

def audit_integrity(datasets: dict) -> pd.DataFrame:
    """
    Summarise dataset dimensions, target prevalence, missing
    values, duplicate observations and memory consumption.
    """

    audit_summary = []

    for name, df in datasets.items():

        # Validate target availability
        if "DFlag" not in df.columns:
            raise ValueError(f"DFlag is missing from {name}.")

        # Validate binary target values
        target = pd.to_numeric(df["DFlag"], errors="raise")

        if not target.dropna().isin([0, 1]).all():
            raise ValueError(f"Invalid target values in {name}.")

        # Dataset dimensions
        n_rows, n_cols = df.shape

        # Target distribution
        n_defaults = target.eq(1).sum()
        n_non_defaults = target.eq(0).sum()
        n_missing_targets = target.isna().sum()

        default_pct = (
            n_defaults / target.notna().sum()
        ) * 100 if target.notna().any() else np.nan

        # Recognised missing values
        missing_pct = (
            df.isna().sum().sum() / (n_rows * n_cols)
        ) * 100

        # Duplicate observations
        duplicate_rows = df.duplicated().sum()

        # Memory consumption
        memory_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)

        # Store dataset integrity metrics
        audit_summary.append({
            "Dataset": name,
            "Rows": n_rows,
            "Columns": n_cols,
            "Defaults": n_defaults,
            "Non-defaults": n_non_defaults,
            "Missing Targets": n_missing_targets,
            "Default (%)": round(default_pct, 4),
            "Missing (%)": round(missing_pct, 4),
            "Duplicate Rows": duplicate_rows,
            "Memory (MB)": round(memory_mb, 2)
        })

    return pd.DataFrame(audit_summary)

def audit_missing_values(datasets: dict) -> pd.DataFrame:
    """
    Calculate recognised missing values for each column
    across the analytical populations.
    """

    missing_summary = []

    for name, df in datasets.items():

        # Calculate missing values per column
        missing_counts = df.isna().sum()

        # Create population-level summary
        summary = pd.DataFrame({
            "Dataset": name,
            "Feature": missing_counts.index,
            "Missing Count": missing_counts.values,
            "Missing (%)": (
                missing_counts.values / len(df) * 100
            ).round(4)
        })

        missing_summary.append(summary)

    return pd.concat(missing_summary, ignore_index=True)

def audit_missing_markers(
    datasets: dict,
    markers: list
) -> pd.DataFrame:
    """
    Identify potential missing-value markers in text-based
    columns across analytical populations.
    """

    marker_summary = []

    for name, df in datasets.items():

        # Identify text-based and categorical columns
        text_columns = df.select_dtypes(
            include=["object", "string", "category"]
        ).columns

        for column in text_columns:

            # Standardise text for comparison
            values = df[column].astype("string").str.strip()

            for marker in markers:

                count = values.eq(marker).sum()

                if count > 0:
                    marker_summary.append({
                        "Dataset": name,
                        "Feature": column,
                        "Marker": repr(marker),
                        "Count": count,
                        "Percentage (%)": round(
                            count / len(df) * 100, 4
                        )
                    })

    return pd.DataFrame(
        marker_summary,
        columns=[
            "Dataset",
            "Feature",
            "Marker",
            "Count",
            "Percentage (%)"
        ]
    )

def audit_identifiers(
    datasets: dict,
    identifier: str = "Loanref"
) -> pd.DataFrame:
    """
    Assess identifier completeness and uniqueness
    within each analytical population.
    """

    identifier_summary = []

    for name, df in datasets.items():

        if identifier not in df.columns:
            raise ValueError(
                f"{identifier} is missing from {name}."
            )

        # Extract loan identifiers
        ids = df[identifier].astype("string").str.strip()

        # Identify missing and empty identifiers
        missing = ids.isna() | ids.eq("").fillna(False)

        # Retain valid identifiers
        valid_ids = ids[~missing]

        identifier_summary.append({
            "Dataset": name,
            "Rows": len(df),
            "Missing Identifiers": missing.sum(),
            "Unique Identifiers": valid_ids.nunique(),
            "Duplicate Identifiers": valid_ids.duplicated().sum(),
            "Rows with Repeated Identifiers": (
                valid_ids.duplicated(keep=False).sum()
            )
        })

    return pd.DataFrame(identifier_summary)

def audit_population_overlap(
    datasets: dict,
    identifier: str = "Loanref"
) -> pd.DataFrame:
    """
    Identify shared loan identifiers between analytical
    populations.
    """

    from itertools import combinations

    population_ids = {}
    overlap_summary = []

    # Extract unique, non-missing identifiers
    for name, df in datasets.items():

        ids = df[identifier].astype("string").str.strip()
        ids = ids.dropna()
        ids = ids[ids.ne("")]

        population_ids[name] = set(ids)

    # Compare every pair of populations
    for first, second in combinations(population_ids, 2):

        first_ids = population_ids[first]
        second_ids = population_ids[second]

        # Identify shared loan identifiers
        shared_ids = first_ids.intersection(second_ids)

        overlap_summary.append({
            "Population 1": first,
            "Population 2": second,
            "Unique IDs (Population 1)": len(first_ids),
            "Unique IDs (Population 2)": len(second_ids),
            "Shared Identifiers": len(shared_ids),
            "Overlap (%) Population 1": round(
                len(shared_ids) / len(first_ids) * 100, 4
            ),
            "Overlap (%) Population 2": round(
                len(shared_ids) / len(second_ids) * 100, 4
            )
        })

    return pd.DataFrame(overlap_summary)

def audit_feature_availability(datasets: dict) -> pd.DataFrame:
    """
    Assess column availability across analytical populations.
    """

    # Identify all unique columns across populations
    all_columns = sorted(
        set().union(*(df.columns for df in datasets.values()))
    )

    # Create feature availability table
    availability = pd.DataFrame({
        "Feature": all_columns
    })

    # Record whether each column exists in each population
    for name, df in datasets.items():
        availability[name] = availability["Feature"].isin(df.columns)

    # Count populations containing each column
    availability["Population Count"] = availability[
        list(datasets.keys())
    ].sum(axis=1)

    return availability

def audit_schema_alignment(
    datasets: dict,
    reference: str = "Train"
) -> pd.DataFrame:
    """
    Compare population schemas against a reference population.
    """

    reference_columns = set(datasets[reference].columns)
    schema_summary = []

    for name, df in datasets.items():

        population_columns = set(df.columns)

        # Identify shared, missing and additional columns
        shared = reference_columns & population_columns
        missing = reference_columns - population_columns
        additional = population_columns - reference_columns

        schema_summary.append({
            "Dataset": name,
            "Total Columns": len(population_columns),
            "Shared Columns": len(shared),
            "Missing Columns": len(missing),
            "Additional Columns": len(additional),
            "Column Order Match": (
                df.columns.tolist()
                == datasets[reference].columns.tolist()
            )
        })

    return pd.DataFrame(schema_summary)

def audit_data_types(datasets: dict) -> pd.DataFrame:
    """
    Summarise the distribution of data types across
    analytical populations.
    """

    dtype_summary = []

    for name, df in datasets.items():

        # Count columns by data type
        dtype_counts = df.dtypes.astype(str).value_counts()

        for dtype, count in dtype_counts.items():

            dtype_summary.append({
                "Dataset": name,
                "Data Type": dtype,
                "Feature Count": count,
                "Percentage (%)": round(
                    count / df.shape[1] * 100, 4
                )
            })

    return pd.DataFrame(dtype_summary)

def audit_dtype_consistency(
    datasets: dict,
    features: list
) -> pd.DataFrame:
    """
    Compare predictor data types across analytical populations.
    """

    dtype_comparison = pd.DataFrame({
        "Feature": features
    })

    # Record predictor data types for each population
    for name, df in datasets.items():

        dtype_comparison[name] = (
            dtype_comparison["Feature"]
            .map(df.dtypes.astype(str))
        )

    # Count distinct data types across populations
    dtype_comparison["Distinct Data Types"] = (
        dtype_comparison[list(datasets.keys())]
        .nunique(axis=1, dropna=False)
    )

    # Identify consistent representations
    dtype_comparison["Consistent"] = (
        dtype_comparison["Distinct Data Types"] == 1
    )

    return dtype_comparison

def audit_numeric_text(
    datasets: dict,
    features: list
) -> pd.DataFrame:
    """
    Assess whether text-based predictors contain values
    that can be interpreted numerically.
    """

    numeric_text_summary = []

    for name, df in datasets.items():

        # Identify text-based candidate predictors
        text_columns = df.select_dtypes(
            include=["object", "string", "category"]
        ).columns

        text_features = [
            feature for feature in features
            if feature in text_columns
        ]

        for feature in text_features:

            # Examine non-missing values
            values = df[feature].dropna().astype("string").str.strip()

            # Attempt numeric conversion without modifying the data
            numeric_values = pd.to_numeric(
                values,
                errors="coerce"
            )

            # Count numeric and non-numeric representations
            numeric_count = numeric_values.notna().sum()
            non_numeric_count = numeric_values.isna().sum()

            # Identify common non-numeric values
            non_numeric_examples = (
                values[numeric_values.isna()]
                .value_counts()
                .head(5)
                .index.tolist()
            )

            numeric_text_summary.append({
                "Dataset": name,
                "Feature": feature,
                "Non-missing Count": len(values),
                "Numeric Count": numeric_count,
                "Non-numeric Count": non_numeric_count,
                "Numeric (%)": round(
                    numeric_count / len(values) * 100, 4
                ) if len(values) > 0 else np.nan,
                "Non-numeric Examples": non_numeric_examples
            })

    return pd.DataFrame(
        numeric_text_summary,
        columns=[
            "Dataset",
            "Feature",
            "Non-missing Count",
            "Numeric Count",
            "Non-numeric Count",
            "Numeric (%)",
            "Non-numeric Examples"
        ]
    )

def audit_cardinality(
    datasets: dict,
    features: list
) -> pd.DataFrame:
    """
    Calculate the number of distinct non-missing values
    for each candidate predictor across populations.
    """

    cardinality_summary = pd.DataFrame({
        "Feature": features
    })

    for name, df in datasets.items():

        # Count unique values without copying the full dataset
        unique_counts = {
            feature: df[feature].nunique(dropna=True)
            for feature in features
        }

        cardinality_summary[name] = (
            cardinality_summary["Feature"].map(unique_counts)
        )

    return cardinality_summary

def audit_binary_predictors(
    datasets: dict,
    features: list
) -> pd.DataFrame:
    """
    Identify predictors encoded as binary indicators in Train
    and assess their representations across populations.
    """

    binary_features = []
    binary_summary = []

    # Identify binary indicators using Train only
    for feature in features:

        values = datasets["Train"][feature].dropna().unique()

        if len(values) == 2 and set(values).issubset({0, 1}):
            binary_features.append(feature)

    # Verify binary representations across populations
    for name, df in datasets.items():

        for feature in binary_features:

            values = df[feature].dropna().unique()

            binary_summary.append({
                "Dataset": name,
                "Feature": feature,
                "Unique Values": len(values),
                "Valid Binary Encoding": set(values).issubset({0, 1})
            })

    return pd.DataFrame(
        binary_summary,
        columns=[
            "Dataset",
            "Feature",
            "Unique Values",
            "Valid Binary Encoding"
        ]
    )

def audit_potential_leakage(
    features: list,
    keywords: list
) -> pd.DataFrame:
    """
    Identify predictor names containing keywords associated
    with potential target leakage.
    """

    leakage_summary = []

    for feature in features:

        # Identify matching keywords
        matches = [
            keyword for keyword in keywords
            if keyword.lower() in feature.lower()
        ]

        if matches:
            leakage_summary.append({
                "Feature": feature,
                "Matched Keywords": ", ".join(matches)
            })

    return pd.DataFrame(
        leakage_summary,
        columns=["Feature", "Matched Keywords"]
    )

def audit_ltv_consistency(datasets: dict) -> pd.DataFrame:
    """
    Examine the relationship between the candidate combined
    and original loan-to-value predictors.
    """

    ltv_summary = []

    for name, df in datasets.items():

        # Temporarily convert values to numeric
        cltv = pd.to_numeric(
            df["CLoan_to_value"],
            errors="coerce"
        )

        ltv = pd.to_numeric(
            df["OLoan_to_value"],
            errors="coerce"
        )

        # Identify valid comparable observations
        valid = (
            cltv.between(1, 998)
            & ltv.between(1, 998)
        ).fillna(False)

        # Compare loan-to-value representations
        difference = cltv[valid] - ltv[valid]

        comparable_count = len(difference)

        equal_count = difference.eq(0).sum()
        greater_count = difference.gt(0).sum()
        lower_count = difference.lt(0).sum()

        ltv_summary.append({
            "Dataset": name,
            "Total Rows": len(df),
            "Comparable Observations": comparable_count,
            "Excluded Observations": len(df) - comparable_count,
            "CLTV = LTV": equal_count,
            "CLTV > LTV": greater_count,
            "CLTV < LTV": lower_count,
            "CLTV >= LTV (%)": round(
                (equal_count + greater_count)
                / comparable_count * 100, 4
            ) if comparable_count > 0 else np.nan
        })

    return pd.DataFrame(ltv_summary)

def summarise_numeric_features(
    datasets: dict,
    features: list
) -> pd.DataFrame:
    """
    Calculate descriptive statistics for selected numeric
    predictors across analytical populations.
    """

    summary = []

    for name, df in datasets.items():

        for feature in features:

            values = pd.to_numeric(
                df[feature],
                errors="coerce"
            )

            summary.append({
                "Dataset": name,
                "Feature": feature,
                "Count": values.count(),
                "Missing Count": values.isna().sum(),
                "Mean": values.mean(),
                "Std": values.std(),
                "Min": values.min(),
                "Q1": values.quantile(0.25),
                "Median": values.median(),
                "Q3": values.quantile(0.75),
                "Max": values.max()
            })

    return pd.DataFrame(summary)

def audit_numeric_values(
    datasets: dict,
    features: list,
    sentinel_values: list
) -> pd.DataFrame:
    """
    Examine potentially unusual numeric representations.
    """

    summary = []

    for name, df in datasets.items():

        for feature in features:

            values = pd.to_numeric(
                df[feature],
                errors="coerce"
            )

            result = {
                "Dataset": name,
                "Feature": feature,
                "Negative Count": values.lt(0).sum(),
                "Zero Count": values.eq(0).sum(),
                "Infinite Count": np.isinf(values).sum()
            }

            for sentinel in sentinel_values:

                result[f"Value {sentinel} Count"] = (
                    values.eq(sentinel).sum()
                )

            summary.append(result)

    return pd.DataFrame(summary)

def audit_sparsity(
    datasets: dict,
    features: list
) -> pd.DataFrame:
    """
    Calculate predictor sparsity across populations.
    """

    summary = []

    for name, df in datasets.items():

        for feature in features:

            values = pd.to_numeric(
                df[feature],
                errors="coerce"
            )

            observed_count = values.count()
            zero_count = values.eq(0).sum()

            summary.append({
                "Dataset": name,
                "Feature": feature,
                "Observed Count": observed_count,
                "Zero Count": zero_count,
                "Zero (%)": (
                    zero_count / observed_count * 100
                    if observed_count > 0 else np.nan
                )
            })

    return pd.DataFrame(summary)

def audit_dominant_values(
    datasets: dict,
    features: list
) -> pd.DataFrame:
    """
    Identify dominant predictor values across populations.
    """

    summary = []

    for name, df in datasets.items():

        for feature in features:

            counts = df[feature].value_counts(dropna=True)

            if counts.empty:

                dominant_value = np.nan
                dominant_percentage = np.nan

            else:

                dominant_value = counts.index[0]

                dominant_percentage = (
                    counts.iloc[0] / counts.sum() * 100
                )

            summary.append({
                "Dataset": name,
                "Feature": feature,
                "Dominant Value": dominant_value,
                "Dominant Value (%)": dominant_percentage
            })

    return pd.DataFrame(summary)

def audit_indicator_groups(
    datasets: dict,
    indicator_groups: dict
) -> pd.DataFrame:
    """
    Examine the number of active indicators per observation
    within related predictor groups.
    """

    summary = []

    for name, df in datasets.items():

        for group, features in indicator_groups.items():

            # Initialise row-level counts
            active_counts = np.zeros(len(df), dtype=np.int32)
            invalid_rows = np.zeros(len(df), dtype=bool)
            missing_rows = np.zeros(len(df), dtype=bool)

            # Process one predictor at a time
            for feature in features:

                values = df[feature]

                active_counts += (
                    values.eq(1)
                    .fillna(False)
                    .to_numpy(dtype=np.int32)
                )

                invalid_rows |= (
                    values.notna() & ~values.isin([0, 1])
                ).to_numpy(dtype=bool)

                missing_rows |= values.isna().to_numpy(dtype=bool)

            # Identify observations with valid, complete encodings
            valid_rows = ~(invalid_rows | missing_rows)

            valid_counts = active_counts[valid_rows]

            summary.append({
                "Dataset": name,
                "Indicator Group": group,
                "Feature Count": len(features),
                "Total Rows": len(df),
                "Valid Complete Rows": valid_rows.sum(),
                "Rows with Missing Values": missing_rows.sum(),
                "Rows with Invalid Values": invalid_rows.sum(),
                "No Active Indicator": (valid_counts == 0).sum(),
                "One Active Indicator": (valid_counts == 1).sum(),
                "Multiple Active Indicators": (valid_counts > 1).sum()
            })

    return pd.DataFrame(summary)

def classify_feature_family(feature: str) -> str:
    """
    Assign a candidate predictor to a descriptive family.
    """

    # Geography
    if feature.startswith((
        "PostalCode_",
        "MSA_",
        "is_property_state_"
    )):
        return "Geography"

    # Seller
    if feature.startswith("Seller_"):
        return "Seller"

    # Origination channel
    if feature.startswith("is_Origination_channel_"):
        return "Origination Channel"

    # Borrower
    if (
        feature.startswith("is_First_time_homeowner")
        or feature in [
            "Credit_Score",
            "Debt_to_income",
            "Single_borrower"
        ]
    ):
        return "Borrower"

    # Loan
    if (
        feature.startswith("is_Loan_purpose_")
        or feature in [
            "Mortgage_Insurance",
            "CLoan_to_value",
            "OLoan_to_value",
            "Original_amount",
            "OEIR",
            "Loan_term",
            "is_Prepayment_penalty_mortgage"
        ]
    ):
        return "Loan"

    # Property
    if (
        feature.startswith((
            "is_Occupancy_status_",
            "is_Property_type_"
        ))
        or feature in [
            "Number_of_units",
            "ACE_Loans",
            "Full_Appraisal",
            "Other_Appraisal"
        ]
    ):
        return "Property"

    return "Unclassified"

def clean_numeric_text(
    series: pd.Series,
    missing_markers: list
) -> pd.Series:
    """
    Standardise known missing markers and convert
    text-encoded numeric values to numeric format.
    """

    # Standardise text representations
    values = series.astype("string").str.strip()

    # Replace known missing markers
    values = values.replace(missing_markers, pd.NA)

    # Convert to numeric
    values = pd.to_numeric(
        values,
        errors="raise"
    )

    return values

def audit_indicator_values(
    datasets: dict,
    features: list
) -> pd.DataFrame:
    """
    Verify that candidate indicators contain only
    zero, one or missing values.
    """

    summary = []

    for name, df in datasets.items():

        for feature in features:

            values = df[feature]

            invalid_count = (
                values.notna()
                & ~values.isin([0, 1])
            ).sum()

            summary.append({
                "Dataset": name,
                "Feature": feature,
                "Missing Count": values.isna().sum(),
                "Invalid Count": invalid_count
            })

    return pd.DataFrame(summary)

def clean_dataset(
    df: pd.DataFrame,
    aligned_columns: list,
    dtype_mapping: dict,
    numeric_text_features: list,
    missing_markers: list
) -> pd.DataFrame:
    """
    Clean and align an analytical population without
    modifying the original dataset.
    """

    cleaned_columns = {}

    for column in aligned_columns:

        values = df[column]

        # Standardise text-encoded numeric predictors
        if column in numeric_text_features:

            values = clean_numeric_text(
                values,
                missing_markers
            )

        # Apply the required data type
        cleaned_columns[column] = values.astype(
            dtype_mapping[column]
        )

    # Construct the cleaned dataset
    cleaned_df = pd.DataFrame(
        cleaned_columns,
        index=df.index
    )

    return cleaned_df

def summarise_cleaning(
    original_datasets: dict,
    cleaned_datasets: dict,
    target: str = "DFlag"
) -> pd.DataFrame:
    """
    Compare analytical populations before and after cleaning.
    """

    summary = []

    for name, original in original_datasets.items():

        cleaned = cleaned_datasets[name]

        original_memory = (
            original.memory_usage(deep=True).sum()
            / 1024**2
        )

        cleaned_memory = (
            cleaned.memory_usage(deep=True).sum()
            / 1024**2
        )

        # Count original missing values in retained columns
        original_missing = sum(
            original[column].isna().sum()
            for column in cleaned.columns
        )

        cleaned_missing = sum(
            cleaned[column].isna().sum()
            for column in cleaned.columns
        )

        summary.append({
            "Dataset": name,
            "Original Rows": len(original),
            "Cleaned Rows": len(cleaned),
            "Rows Removed": len(original) - len(cleaned),
            "Original Columns": original.shape[1],
            "Cleaned Columns": cleaned.shape[1],
            "Columns Removed": (
                original.shape[1] - cleaned.shape[1]
            ),
            "Original Defaults": original[target].eq(1).sum(),
            "Cleaned Defaults": cleaned[target].eq(1).sum(),
            "Original Missing Values (Retained Columns)": original_missing,
            "Cleaned Missing Values": cleaned_missing,
            "Additional Missing Values": (
                cleaned_missing - original_missing
            ),
            "Original Memory (MB)": original_memory,
            "Cleaned Memory (MB)": cleaned_memory,
            "Memory Reduction (%)": (
                (original_memory - cleaned_memory)
                / original_memory * 100
            )
        })

    return pd.DataFrame(summary)

def validate_missing_values(
    original_datasets: dict,
    cleaned_datasets: dict,
    numeric_text_features: list,
    missing_markers: list
) -> pd.DataFrame:
    """
    Verify that missing-value locations correspond
    to the intended cleaning transformations.
    """

    summary = []

    for name, original in original_datasets.items():

        cleaned = cleaned_datasets[name]

        for column in cleaned.columns:

            original_missing = original[column].isna()

            marker_mask = pd.Series(
                False,
                index=original.index
            )

            # Identify additional expected missing values
            if column in numeric_text_features:

                marker_mask = (
                    original[column]
                    .astype("string")
                    .str.strip()
                    .isin(missing_markers)
                )

            expected_missing = original_missing | marker_mask

            actual_missing = cleaned[column].isna()

            unexpected_missing = (
                actual_missing & ~expected_missing
            ).sum()

            unexpected_non_missing = (
                expected_missing & ~actual_missing
            ).sum()

            summary.append({
                "Dataset": name,
                "Feature": column,
                "Original Missing": original_missing.sum(),
                "Missing Markers": marker_mask.sum(),
                "Expected Missing": expected_missing.sum(),
                "Actual Missing": actual_missing.sum(),
                "Unexpected Missing": unexpected_missing,
                "Unexpected Non-missing": unexpected_non_missing,
                "Valid": expected_missing.equals(actual_missing)
            })

    return pd.DataFrame(summary)

def validate_predictor_values(
    original_datasets: dict,
    cleaned_datasets: dict,
    features: list,
    numeric_text_features: list,
    missing_markers: list
) -> pd.DataFrame:
    """
    Verify observation-level preservation of numeric
    predictor values after cleaning.
    """

    summary = []

    for name, original in original_datasets.items():

        cleaned = cleaned_datasets[name]

        for feature in features:

            original_values = original[feature]

            # Apply intended numeric interpretation
            if feature in numeric_text_features:

                original_values = clean_numeric_text(
                    original_values,
                    missing_markers
                )

            else:

                original_values = pd.to_numeric(
                    original_values,
                    errors="raise"
                )

            cleaned_values = cleaned[feature]

            # Use a common numeric representation
            original_array = original_values.to_numpy(
                dtype=np.float64,
                na_value=np.nan
            )

            cleaned_array = cleaned_values.to_numpy(
                dtype=np.float64,
                na_value=np.nan
            )

            # Compare values, including missing locations
            matching_values = (
                (original_array == cleaned_array)
                | (
                    np.isnan(original_array)
                    & np.isnan(cleaned_array)
                )
            )

            mismatch_count = (~matching_values).sum()

            summary.append({
                "Dataset": name,
                "Feature": feature,
                "Observations": len(original_array),
                "Matching Values": matching_values.sum(),
                "Mismatched Values": mismatch_count,
                "Valid": mismatch_count == 0
            })

    return pd.DataFrame(summary)

def validate_saved_dataset(
    original: pd.DataFrame,
    saved: pd.DataFrame,
    identifier: str = "Loanref",
    target: str = "DFlag"
) -> dict:
    """
    Verify that a saved dataset preserves its validated
    in-memory representation.
    """

    # Check dimensions and column ordering
    dimensions_match = original.shape == saved.shape

    columns_match = (
        original.columns.tolist() == saved.columns.tolist()
    )

    # Check data types
    dtypes_match = (
        original.dtypes.astype(str).tolist()
        == saved.dtypes.astype(str).tolist()
    )

    # Check identifiers and target values
    identifiers_match = (
        original[identifier].reset_index(drop=True)
        .equals(saved[identifier].reset_index(drop=True))
    )

    targets_match = (
        original[target].reset_index(drop=True)
        .equals(saved[target].reset_index(drop=True))
    )

    # Compare values one column at a time
    values_match = dimensions_match and columns_match

    if values_match:

        for column in original.columns:

            original_values = original[column].reset_index(drop=True)
            saved_values = saved[column].reset_index(drop=True)

            if not original_values.equals(saved_values):

                values_match = False
                break

    return {
        "Dimensions Match": dimensions_match,
        "Columns Match": columns_match,
        "Data Types Match": dtypes_match,
        "Identifiers Match": identifiers_match,
        "Targets Match": targets_match,
        "All Values Match": values_match
    }