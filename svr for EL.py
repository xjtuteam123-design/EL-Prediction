"""Read the filtered Nb-alloy dataset, cross-validate, train, and predict EI."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


SEED = 20260611
DEFAULT_DATA = Path(__file__).with_name("01_EI_filtered_dataset.xlsx")
DEFAULT_MODEL = Path(__file__).with_name("svr_model.joblib")


def composition_groups(x: np.ndarray) -> np.ndarray:
    """Assign identical compositions to the same group."""
    lookup: dict[tuple[float, ...], int] = {}
    return np.array([
        lookup.setdefault(tuple(np.round(row, 8)), len(lookup)) for row in x
    ])


def make_five_folds(y: np.ndarray, groups: np.ndarray) -> list[np.ndarray]:
    """Create target-balanced folds without splitting duplicate compositions."""
    rng = np.random.default_rng(SEED)
    unique_groups = np.unique(groups)
    group_means = np.array([y[groups == group].mean() for group in unique_groups])
    order = np.argsort(group_means)
    fold_groups: list[list[int]] = [[] for _ in range(5)]
    for start in range(0, len(order), 5):
        block = order[start:start + 5].copy()
        rng.shuffle(block)
        for fold_id, position in enumerate(block):
            fold_groups[fold_id].append(int(unique_groups[position]))
    return [
        np.flatnonzero(np.isin(groups, members)) for members in fold_groups
    ]


def build_model():
    return make_pipeline(
        StandardScaler(),
        SVR(kernel="rbf", C=100.0, gamma=0.05, epsilon=0.05),
    )


def parse_composition(assignments: list[str], feature_names: list[str]) -> np.ndarray:
    values = {
        "Ta": 5.0,
        "W": 5.0,
        "Mo": 1.6,
        "Zr": 0.8,
        "Hf": 1.5,
        "Ti": 0.1,
        "C": 0.04,
        "N": 0.06,
        "Y": 0.1,
    }
    if assignments:
        values = {
            key: float(value)
            for key, value in (assignment.split("=", 1) for assignment in assignments)
        }
    if "Nb" not in values:
        values["Nb"] = 100.0 - sum(values.values())
    return np.array([[values.get(name, 0.0) for name in feature_names]], dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and validate the final SVR model, then predict elongation."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "components",
        nargs="*",
        help="Optional composition such as Ta=5 W=5 Mo=1.6; Nb is balance.",
    )
    args = parser.parse_args()

    data = pd.read_excel(args.data, sheet_name="Filtered_Data")
    feature_names = list(data.columns[:-1])
    target_name = data.columns[-1]
    data[feature_names] = data[feature_names].fillna(0.0)
    x = data[feature_names].to_numpy(dtype=float)
    y = data[target_name].to_numpy(dtype=float)

    groups = composition_groups(x)
    folds = make_five_folds(y, groups)
    model = build_model()
    oof = np.empty(len(y), dtype=float)
    fold_r2 = []
    all_indices = np.arange(len(y))

    for fold_id, validation_indices in enumerate(folds, start=1):
        training_indices = np.setdiff1d(all_indices, validation_indices)
        fitted = clone(model).fit(x[training_indices], y[training_indices])
        prediction = fitted.predict(x[validation_indices])
        oof[validation_indices] = prediction
        score = r2_score(y[validation_indices], prediction)
        fold_r2.append(score)
        print(f"Fold {fold_id} R2: {score:.4f}")

    final_model = clone(model).fit(x, y)
    composition = parse_composition(args.components, feature_names)
    predicted_ei = float(final_model.predict(composition)[0])
    joblib.dump({"model": final_model, "feature_names": feature_names}, args.model_output)

    print(f"Rows: {len(data)}")
    print(f"Mean five-fold R2: {np.mean(fold_r2):.4f}")
    print(f"Pooled OOF R2: {r2_score(y, oof):.4f}")
    print(f"Pooled OOF RMSE: {mean_squared_error(y, oof) ** 0.5:.4f}")
    print(f"Predicted elongation: {predicted_ei:.3f}%")
    print(f"Model saved to: {args.model_output}")


if __name__ == "__main__":
    main()
