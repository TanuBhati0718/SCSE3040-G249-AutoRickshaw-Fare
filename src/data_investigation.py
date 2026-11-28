from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data/raw/train.csv"
LATER_PATH = ROOT / "data/raw/later.csv"
HOLDOUT_PATH = ROOT / "data/raw/holdout_features.csv"
FINDINGS_PATH = ROOT / "reports/findings.yaml"

TARGET = "fare_rs"
SENTINELS = [-1, -999, 999, 9999]
UNIT_FACTORS = [10, 12, 60, 100, 1000]


def load_data():
    train = pd.read_csv(TRAIN_PATH)
    later = pd.read_csv(LATER_PATH)
    holdout = pd.read_csv(HOLDOUT_PATH)
    return train, later, holdout


def detect_leaking_column(train, holdout):
    candidates = [
        column
        for column in train.columns
        if column not in holdout.columns
        and column != TARGET
        and pd.api.types.is_numeric_dtype(train[column])
    ]
    best = None
    for column in candidates:
        pair = train[[column, TARGET]].dropna()
        if len(pair) < 2:
            continue
        rank_correlation = abs(pair[column].corr(pair[TARGET], method="spearman"))
        close_share = ((pair[TARGET] - pair[column]).abs() <= 10).mean()
        score = max(rank_correlation, close_share)
        if best is None or score > best[1]:
            best = (column, score, rank_correlation, close_share)

    if best is not None and best[1] >= 0.9:
        print(
            f"Leaking column: {best[0]} "
            f"(rank correlation={best[2]:.4f}, within 10 rupees={best[3]:.4f})"
        )
        return {"present": True, "column": best[0]}

    print("Leaking column: not found")
    return {"present": False, "column": None}


def detect_unit_mixup(train):
    numeric_columns = [
        column
        for column in train.select_dtypes(include="number").columns
        if column != TARGET
    ]
    group_columns = [
        column
        for column in train.select_dtypes(include="object").columns
        if column not in {"record_id", "date"} and train[column].nunique() <= 10
    ]

    for column in numeric_columns:
        frame = train[[column, *group_columns]].copy()
        if column == "distance_km":
            frame = frame[frame[column] != 9999]
        for group_column in group_columns:
            means = frame.groupby(group_column)[column].mean()
            baseline = means.median()
            if not baseline:
                continue
            for group_value, group_mean in means.items():
                ratio = group_mean / baseline
                for factor in UNIT_FACTORS:
                    near_factor = abs(ratio - factor) <= factor * 0.05
                    near_inverse = abs(ratio - 1 / factor) <= (1 / factor) * 0.05
                    if near_factor or near_inverse:
                        print(
                            f"Unit mixup: {column} for {group_column}={group_value} "
                            f"(ratio={ratio:.4f}, factor={factor})"
                        )
                        return {
                            "present": True,
                            "column": column,
                            "group_value": str(group_value),
                            "factor": factor if ratio > 1 else 1 / factor,
                        }

    print("Unit mixup: not found")
    return {
        "present": False,
        "column": None,
        "group_value": None,
        "factor": None,
    }


def detect_sentinel(train):
    hits = []
    for column in train.select_dtypes(include="number").columns:
        for value in SENTINELS:
            count = int((train[column] == value).sum())
            if count:
                hits.append((column, value, count))

    if hits:
        column, value, count = max(hits, key=lambda hit: hit[2])
        print(f"Sentinel value: {column}={value}, count={count}")
        return {"present": True, "column": column, "value": value, "count": count}

    print("Sentinel value: not found")
    return {"present": False, "column": None, "value": None, "count": None}


def detect_duplicate_rows(train):
    count = int(train.duplicated().sum())
    print(f"Duplicate rows: {count}")
    if count:
        return {"present": True, "count": count}
    return {"present": False, "count": None}


def detect_stuck_sensor(train):
    numeric_columns = [
        column
        for column in train.select_dtypes(include="number").columns
        if column != TARGET
    ]
    ordered = train.sort_values("date").reset_index(drop=True)

    for column in numeric_columns:
        values = ordered[column]
        run_ids = values.ne(values.shift()).cumsum()
        runs = ordered.groupby(run_ids).agg(
            value=(column, "first"),
            count=(column, "size"),
            start_date=("date", "first"),
            end_date=("date", "last"),
        )
        for _, run in runs.iterrows():
            start = pd.to_datetime(run["start_date"])
            end = pd.to_datetime(run["end_date"])
            if run["count"] >= 14 and (end - start).days >= 14:
                print(
                    f"Stuck sensor: {column}={run['value']} from "
                    f"{run['start_date']} to {run['end_date']}"
                )
                return {
                    "present": True,
                    "column": column,
                    "start_date": str(run["start_date"]),
                    "end_date": str(run["end_date"]),
                }

    print("Stuck sensor: not found")
    return {
        "present": False,
        "column": None,
        "start_date": None,
        "end_date": None,
    }


def detect_target_typos(train):
    values = np.sort(train[TARGET].dropna().to_numpy())
    if len(values) < 2:
        return {"present": False, "count": None}

    gaps = np.diff(values)
    gap_index = int(np.argmax(gaps))
    gap = float(gaps[gap_index])
    count = int(len(values) - gap_index - 1)
    print(
        f"Largest target gap: {gap:.2f} above {values[gap_index]:.2f}; "
        f"{count} rows above it"
    )

    if gap >= 100 and count >= 5:
        print(f"Target typos: {count} rows above the gap")
        return {"present": True, "count": count}

    print("Target typos: not found")
    return {"present": False, "count": None}


def detect_spelling_variants(train, later):
    text_columns = [
        column
        for column in train.select_dtypes(include="object").columns
        if column not in {"record_id", "date"} and train[column].nunique() <= 10
    ]

    for column in text_columns:
        if column not in later.columns:
            continue
        train_levels = set(train[column].dropna().astype(str))
        later_levels = set(later[column].dropna().astype(str))
        if train_levels != later_levels:
            print(
                f"Spelling variants: {column} "
                f"(train={sorted(train_levels)}, later={sorted(later_levels)})"
            )
            return {
                "present": True,
                "column": column,
                "true_levels": len(later_levels),
            }

    print("Spelling variants: not found")
    return {"present": False, "column": None, "true_levels": None}


def write_findings(data_issues):
    findings = yaml.safe_load(FINDINGS_PATH.read_text()) or {}
    findings["data_issues"] = data_issues
    FINDINGS_PATH.write_text(
        yaml.safe_dump(findings, sort_keys=False, allow_unicode=True)
    )
    print(f"Updated {FINDINGS_PATH}")


def main():
    train, later, holdout = load_data()
    data_issues = {
        "leaking_column": detect_leaking_column(train, holdout),
        "unit_mixup": detect_unit_mixup(train),
        "sentinel_value": detect_sentinel(train),
        "duplicate_rows": detect_duplicate_rows(train),
        "stuck_sensor": detect_stuck_sensor(train),
        "target_typos": detect_target_typos(train),
        "spelling_variants": detect_spelling_variants(train, later),
    }
    write_findings(data_issues)


if __name__ == "__main__":
    main()
