from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.fare_model.data import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    clean_training_data,
    load_csv,
    load_params,
)
from src.fare_model.model import get_file_sha256


def load_champion_model(model_path="models/model.joblib"):
    """Load the saved champion model used by the service."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    return joblib.load(model_path)


def extract_champion_params(model):
    """Extract RandomForest hyperparameters from the champion pipeline."""
    regressor = model.named_steps["regressor"]
    return {
        "n_estimators": regressor.n_estimators,
        "max_depth": regressor.max_depth,
        "min_samples_split": regressor.min_samples_split,
        "random_state": regressor.random_state,
    }


def prepare_features_and_target(df):
    """Separate features and target from a cleaned dataframe."""
    missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing:
        raise ValueError(f"Required columns are missing: {missing}")
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def train_v2_model(X_train, y_train, model_config):
    """Train a new pipeline with the given hyperparameters."""
    from src.fare_model.data import build_preprocessor
    from sklearn.ensemble import RandomForestRegressor

    regressor = RandomForestRegressor(
        n_estimators=model_config["n_estimators"],
        max_depth=model_config["max_depth"],
        min_samples_split=model_config["min_samples_split"],
        random_state=model_config["random_state"],
        n_jobs=-1,
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", regressor),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline


def evaluate_on_check(model, X_check, y_check):
    """Compute MAE on the check set."""
    preds = model.predict(X_check)
    return mean_absolute_error(y_check, preds)


def log_and_register_v2(
    config,
    model,
    mae_check,
    data_sha256,
    training_rows,
    run_name="RandomForest_v2_retrain",
):
    """Log the v2 run to MLflow and register as version 2."""
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_registry_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(config["tracking"]["experiment_name"])

    with mlflow.start_run(run_name=run_name) as run:
        model_config = {
            "n_estimators": model.named_steps["regressor"].n_estimators,
            "max_depth": model.named_steps["regressor"].max_depth,
            "min_samples_split": model.named_steps["regressor"].min_samples_split,
            "random_state": model.named_steps["regressor"].random_state,
        }
        mlflow.log_params(model_config)
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("training_rows", training_rows)
        mlflow.log_metric("mae", mae_check)
        mlflow.log_metric("mae_check", mae_check)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            serialization_format="cloudpickle",
        )

        model_name = config["tracking"]["registered_model_name"]
        model_version = mlflow.register_model(
            model_uri=f"runs:/{run.info.run_id}/model",
            name=model_name,
        )

        client = MlflowClient(
            tracking_uri="sqlite:///mlflow.db",
            registry_uri="sqlite:///mlflow.db",
        )
        print(f"\nRegistered model version: {model_version.version}")
        print(f"Run ID: {run.info.run_id}")
        print(f"Check MAE: {mae_check:.4f}")

        return model_version.version, run.info.run_id


def update_check_findings(findings_path, mae_v1, mae_v2):
    """Write the check set MAE results into the findings report."""
    import yaml

    findings_path = Path(findings_path)
    with findings_path.open("r", encoding="utf-8") as file:
        findings = yaml.safe_load(file)

    monitoring = findings.setdefault("monitoring", {})
    monitoring["mae_v1_on_check"] = round(float(mae_v1), 6)
    monitoring["mae_v2_on_check"] = round(float(mae_v2), 6)

    with findings_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(findings, file, sort_keys=False)

    return findings


def main(
    config_path="params.yaml",
    findings_path="reports/findings.yaml",
    model_path="models/model.joblib",
):
    """Retrain v2 model and evaluate on the last 30% of later.csv."""
    config = load_params(config_path)

    # Load and clean training data
    train_raw = load_csv(config["data"]["train_path"])
    train_clean = clean_training_data(train_raw, config)

    # Load later data and sort by date
    later_raw = load_csv(config["data"]["later_path"])
    later_sorted = later_raw.sort_values("date").reset_index(drop=True)

    # Split later into first 70% and last 30%
    n_later = len(later_sorted)
    split_idx = int(n_later * config["monitoring"]["later_train_fraction"])
    later_train = later_sorted.iloc[:split_idx].copy()
    later_check = later_sorted.iloc[split_idx:].copy()

    # Combine cleaned train with first 70% of later for v2 training
    combined_train = pd.concat([train_clean, later_train], ignore_index=True)

    # Prepare features and target for combined training data
    X_combined, y_combined = prepare_features_and_target(combined_train)

    # Prepare check set
    X_check, y_check = prepare_features_and_target(later_check)

    # Load champion model (v1) and evaluate on check set
    v1_model = load_champion_model(model_path)
    mae_v1 = evaluate_on_check(v1_model, X_check, y_check)

    # Extract champion hyperparameters and train v2
    champion_params = extract_champion_params(v1_model)
    v2_model = train_v2_model(X_combined, y_combined, champion_params)
    mae_v2 = evaluate_on_check(v2_model, X_check, y_check)

    print(f"v1 MAE on check set: {mae_v1:.6f}")
    print(f"v2 MAE on check set: {mae_v2:.6f}")

    # Log v2 to MLflow and register as version 2
    data_sha256 = get_file_sha256(config["data"]["train_path"])
    log_and_register_v2(config, v2_model, mae_v2, data_sha256, len(combined_train))

    # Update findings
    update_check_findings(findings_path, mae_v1, mae_v2)

    print(f"Updated: {findings_path}")

    return mae_v1, mae_v2


if __name__ == "__main__":
    main()