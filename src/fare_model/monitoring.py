from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from sklearn.metrics import mean_absolute_error

from src.fare_model.data import (
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    clean_training_data,
    load_csv,
    load_params,
)


GROUP_COLUMN = "zone"
GROUP_VALUES = ["Station Area", "Market", "Outskirts"]


def compute_psi(expected, actual, bins=10, epsilon=1e-6):
    """Compute the population stability index for one numeric feature."""
    expected_values = pd.to_numeric(
        pd.Series(expected), errors="coerce"
    ).dropna()
    actual_values = pd.to_numeric(
        pd.Series(actual), errors="coerce"
    ).dropna()

    if expected_values.empty or actual_values.empty:
        raise ValueError("PSI requires non-empty expected and actual values")

    _, bin_edges = pd.qcut(
        expected_values,
        q=bins,
        duplicates="drop",
        retbins=True,
    )
    bin_edges = np.asarray(bin_edges, dtype=float)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    expected_pct = pd.cut(
        expected_values,
        bins=bin_edges,
        include_lowest=True,
    ).value_counts(normalize=True, sort=False)
    actual_pct = pd.cut(
        actual_values,
        bins=bin_edges,
        include_lowest=True,
    ).value_counts(normalize=True, sort=False)

    all_bins = expected_pct.index.union(actual_pct.index)
    expected_pct = expected_pct.reindex(all_bins, fill_value=0.0)
    actual_pct = actual_pct.reindex(all_bins, fill_value=0.0)

    psi = (
        (actual_pct - expected_pct)
        * np.log(
            (actual_pct + epsilon) / (expected_pct + epsilon)
        )
    ).sum()

    return float(psi)


def compute_numeric_psi(
    expected_df,
    actual_df,
    features=None,
    bins=10,
):
    """Compute PSI for each configured numeric feature."""
    if features is None:
        features = NUMERIC_FEATURES

    missing_columns = [
        feature
        for feature in features
        if feature not in expected_df.columns
        or feature not in actual_df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Required columns are missing: {missing_columns}"
        )

    return {
        feature: round(
            compute_psi(
                expected_df[feature],
                actual_df[feature],
                bins=bins,
            ),
            6,
        )
        for feature in features
    }


def update_findings(
    findings_path,
    psi_values,
    most_drifted_feature,
):
    """Write the PSI results into the findings report."""
    findings_path = Path(findings_path)

    with findings_path.open("r", encoding="utf-8") as file:
        findings = yaml.safe_load(file)

    monitoring = findings.setdefault("monitoring", {})
    monitoring["psi"] = {
        feature: float(psi_values[feature])
        for feature in NUMERIC_FEATURES
    }
    monitoring["most_drifted_feature"] = most_drifted_feature

    with findings_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(findings, file, sort_keys=False)

    return findings


def load_champion_model(model_path="models/model.joblib"):
    """Load the saved champion model used by the service."""
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    return joblib.load(model_path)


def evaluate_mae_by_group(
    model,
    data,
    group_column=GROUP_COLUMN,
    target_column=TARGET_COLUMN,
):
    """Compute model MAE separately for each pickup zone."""
    required_columns = [
        *FEATURE_COLUMNS,
        group_column,
        target_column,
    ]
    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Required columns are missing: {missing_columns}"
        )

    predictions = model.predict(data[FEATURE_COLUMNS])
    scored = data[[group_column, target_column]].copy()
    scored["prediction"] = predictions

    mae_by_group = {}
    for group in GROUP_VALUES:
        group_rows = scored[scored[group_column] == group]
        if group_rows.empty:
            raise ValueError(f"No rows found for group: {group}")

        mae_by_group[group] = round(
            mean_absolute_error(
                group_rows[target_column],
                group_rows["prediction"],
            ),
            6,
        )

    return mae_by_group


def update_group_findings(
    findings_path,
    mae_by_group,
    worst_served_group,
):
    """Write the per-group MAE results into the findings report."""
    findings_path = Path(findings_path)

    with findings_path.open("r", encoding="utf-8") as file:
        findings = yaml.safe_load(file)

    monitoring = findings.setdefault("monitoring", {})
    monitoring["mae_by_group"] = {
        group: float(mae_by_group[group])
        for group in GROUP_VALUES
    }
    monitoring["worst_served_group"] = worst_served_group

    with findings_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(findings, file, sort_keys=False)

    return findings


def main(
    config_path="params.yaml",
    findings_path="reports/findings.yaml",
    model_path="models/model.joblib",
):
    """Run Stage 4 monitoring and update the findings report."""
    config = load_params(config_path)
    train_raw = load_csv(config["data"]["train_path"])
    train_clean = clean_training_data(train_raw, config)
    later = load_csv(config["data"]["later_path"])

    bins = int(config.get("monitoring", {}).get("psi_bins", 10))
    psi_values = compute_numeric_psi(
        train_clean,
        later,
        bins=bins,
    )
    most_drifted_feature = max(psi_values, key=psi_values.get)

    update_findings(
        findings_path,
        psi_values,
        most_drifted_feature,
    )

    model = load_champion_model(model_path)
    mae_by_group = evaluate_mae_by_group(model, later)
    worst_served_group = max(mae_by_group, key=mae_by_group.get)

    update_group_findings(
        findings_path,
        mae_by_group,
        worst_served_group,
    )

    print(f"{'feature':<20}{'psi':>10}")
    for feature, value in psi_values.items():
        print(f"{feature:<20}{value:>10.6f}")

    print(f"\nMost drifted feature: {most_drifted_feature}")
    print(f"\n{'zone':<20}{'mae':>10}")
    for group, value in mae_by_group.items():
        print(f"{group:<20}{value:>10.6f}")

    print(f"\nWorst served group: {worst_served_group}")
    print(f"Updated: {findings_path}")

    return psi_values, mae_by_group


if __name__ == "__main__":
    main()
