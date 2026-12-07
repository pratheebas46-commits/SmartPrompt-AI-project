"""Predictive Analytics & Forecasting Engine for SmartPrompt AI (Enhancement 4).

Uses Scikit-learn for practical, safeguarded machine learning workflows:
- Automatic suitability inspection and target-variable detection
- Regression (Ridge & Random Forest comparison) with MAE, RMSE, R²
- Classification (Logistic Regression & Random Forest comparison) with
  Accuracy, Precision, Recall, F1-score, and Confusion Matrix
- Time-Series Forecasting with chronological holdout backtesting (MAE, RMSE, R²)
  and future horizon projections with 95% prediction intervals
- Refuses cleanly when the dataset is insufficient or unsuitable for ML.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modules.dataset_profiler import DatasetProfileResult, profile_dataframe


MIN_SUPERVISED_ROWS = 25
MIN_FORECAST_PERIODS = 6


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 4)
    except (TypeError, ValueError):
        return None


def _looks_like_identifier(col_name: str, series: pd.Series) -> bool:
    lower = col_name.lower()
    if lower in {"id", "uuid", "index", "row_id"} or lower.endswith("_id"):
        return True
    non_null = series.dropna()
    if len(non_null) >= 20 and non_null.nunique() / len(non_null) > 0.96 and not pd.api.types.is_numeric_dtype(series):
        return True
    return False


def inspect_predictive_suitability(
    df: pd.DataFrame,
    profile: DatasetProfileResult | None = None,
) -> dict[str, Any]:
    """Automatically identify suitable ML tasks, candidate targets, and dataset guardrails."""
    prof = profile or profile_dataframe(df, dataset_name="dataset")
    n_rows = len(df)
    warnings: list[str] = []

    regression_targets: list[str] = []
    for col in prof.numerical_columns:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if not _looks_like_identifier(col, s) and s.nunique() >= 5 and float(s.std()) > 0:
            regression_targets.append(col)

    classification_targets: list[str] = []
    for col in prof.column_names:
        if col in prof.datetime_columns:
            continue
        s = df[col].dropna()
        if _looks_like_identifier(col, s):
            continue
        vc = s.astype(str).value_counts()
        if 2 <= len(vc) <= 10 and int(vc.min()) >= 2:
            classification_targets.append(col)

    forecast_date_columns: list[str] = []
    for dt_col in prof.datetime_columns:
        parsed = pd.to_datetime(df[dt_col], errors="coerce").dropna()
        if parsed.dt.to_period("M").nunique() >= MIN_FORECAST_PERIODS:
            forecast_date_columns.append(dt_col)

    has_enough_features = len(prof.numerical_columns) + len(prof.categorical_columns) >= 2
    can_regression = n_rows >= MIN_SUPERVISED_ROWS and bool(regression_targets) and has_enough_features
    can_classification = n_rows >= MIN_SUPERVISED_ROWS and bool(classification_targets) and has_enough_features
    can_forecast = bool(forecast_date_columns) and bool(regression_targets)

    if n_rows < MIN_SUPERVISED_ROWS:
        warnings.append(
            f"Dataset has {n_rows} rows. At least {MIN_SUPERVISED_ROWS} rows are required for reliable "
            "supervised train/test evaluation."
        )
    if not has_enough_features:
        warnings.append("At least 2 usable columns (target + predictor feature) are required for ML modeling.")
    if not forecast_date_columns:
        warnings.append(
            f"Time-series forecasting requires a valid datetime column with at least {MIN_FORECAST_PERIODS} distinct periods."
        )

    recommended_task = (
        "regression"
        if can_regression
        else "classification"
        if can_classification
        else "forecasting"
        if can_forecast
        else None
    )

    return {
        "suitable_for_ml": bool(can_regression or can_classification or can_forecast),
        "row_count": int(n_rows),
        "recommended_task": recommended_task,
        "capabilities": {
            "regression": can_regression,
            "classification": can_classification,
            "forecasting": can_forecast,
        },
        "regression_targets": regression_targets,
        "classification_targets": classification_targets,
        "forecast_date_columns": forecast_date_columns,
        "warnings": warnings,
    }


def _extract_feature_importances(
    pipeline: Pipeline,
    num_features: list[str],
    cat_features: list[str],
) -> list[dict[str, Any]]:
    pre = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    names: list[str] = list(num_features)
    if cat_features:
        try:
            ohe = pre.named_transformers_["cat"].named_steps["encoder"]
            names.extend([str(n) for n in ohe.get_feature_names_out(cat_features)])
        except Exception:
            names.extend(cat_features)

    raw_weights: np.ndarray | None = None
    if hasattr(model, "feature_importances_"):
        raw_weights = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        raw_weights = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

    if raw_weights is None or len(raw_weights) == 0:
        return []

    total = float(np.sum(np.abs(raw_weights))) or 1.0
    pairs = [
        {"feature": names[i] if i < len(names) else f"feature_{i}", "importance": round(float(abs(w)) / total, 4)}
        for i, w in enumerate(raw_weights)
    ]
    pairs.sort(key=lambda x: x["importance"], reverse=True)
    return pairs[:12]


def _select_features(
    df: pd.DataFrame,
    profile: DatasetProfileResult,
    target_column: str,
    requested_features: list[str] | None,
) -> tuple[list[str], list[str]]:
    candidates = requested_features or [c for c in profile.column_names if c != target_column]
    num_feats: list[str] = []
    cat_feats: list[str] = []
    for col in candidates:
        if col == target_column or col not in df.columns or col in profile.datetime_columns:
            continue
        if _looks_like_identifier(col, df[col]):
            continue
        if col in profile.numerical_columns:
            num_feats.append(col)
        elif col in profile.categorical_columns and int(df[col].nunique(dropna=True)) <= 30:
            cat_feats.append(col)
    return num_feats, cat_feats


def _build_preprocessor(num_feats: list[str], cat_feats: list[str]) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_feats:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_feats,
            )
        )
    if cat_feats:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_feats,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def train_and_evaluate_model(
    df: pd.DataFrame,
    profile: DatasetProfileResult | None = None,
    task_type: str = "regression",
    target_column: str | None = None,
    feature_columns: list[str] | None = None,
    date_column: str | None = None,
    forecast_horizon: int = 3,
) -> dict[str, Any]:
    """Train and evaluate a safeguarded Scikit-learn ML or time-series forecasting model."""
    prof = profile or profile_dataframe(df, dataset_name="dataset")
    suitability = inspect_predictive_suitability(df, profile=prof)
    normalized_task = task_type.strip().lower()

    if normalized_task not in {"regression", "classification", "forecasting"}:
        return {
            "status": "unsuitable",
            "task_type": normalized_task,
            "reason": f"Unsupported task_type '{task_type}'. Use 'regression', 'classification', or 'forecasting'.",
            "suitability": suitability,
        }

    # --- Time-Series Forecasting ---
    if normalized_task == "forecasting":
        dt_col = date_column or (
            suitability["forecast_date_columns"][0] if suitability["forecast_date_columns"] else None
        )
        tgt_col = target_column or (
            suitability["regression_targets"][0] if suitability["regression_targets"] else None
        )
        if not dt_col or dt_col not in df.columns or not tgt_col or tgt_col not in df.columns:
            return {
                "status": "unsuitable",
                "task_type": "forecasting",
                "reason": "Dataset lacks a valid datetime column and numeric target with enough periods for forecasting.",
                "suitability": suitability,
            }

        dt_series = pd.to_datetime(df[dt_col], errors="coerce")
        val_series = pd.to_numeric(df[tgt_col], errors="coerce")
        tmp = pd.DataFrame({"dt": dt_series, "val": val_series}).dropna()
        tmp["period"] = tmp["dt"].dt.to_period("M")
        agg = tmp.groupby("period")["val"].sum().sort_index()
        if len(agg) < MIN_FORECAST_PERIODS:
            return {
                "status": "unsuitable",
                "task_type": "forecasting",
                "reason": (
                    f"Only {len(agg)} time periods available in '{dt_col}'. At least "
                    f"{MIN_FORECAST_PERIODS} periods are required for reliable holdout forecasting."
                ),
                "suitability": suitability,
            }

        y_all = agg.to_numpy(dtype=float)
        periods = [str(p) for p in agg.index]
        n = len(y_all)
        test_size = max(2, min(4, n // 4))
        train_n = n - test_size
        x_train = np.arange(train_n, dtype=float)
        y_train = y_all[:train_n]
        x_test = np.arange(train_n, n, dtype=float)
        y_test = y_all[train_n:]

        slope, intercept = np.polyfit(x_train, y_train, 1)
        y_pred_test = intercept + slope * x_test
        mae = float(mean_absolute_error(y_test, y_pred_test))
        rmse = float(math.sqrt(mean_squared_error(y_test, y_pred_test)))
        r2 = float(r2_score(y_test, y_pred_test)) if np.var(y_test) > 0 else 0.0

        # Refit on full series for forward horizon
        full_x = np.arange(n, dtype=float)
        full_slope, full_intercept = np.polyfit(full_x, y_all, 1)
        residuals = y_all - (full_intercept + full_slope * full_x)
        resid_std = float(np.std(residuals, ddof=1)) if n > 2 else 0.0

        horizon = max(1, min(12, int(forecast_horizon)))
        last_period = agg.index[-1]
        future_points: list[dict[str, Any]] = []
        for step in range(1, horizon + 1):
            idx = n - 1 + step
            pred_v = float(full_intercept + full_slope * idx)
            ci = 1.96 * resid_std * math.sqrt(1.0 + 1.0 / n + ((idx - full_x.mean()) ** 2) / max(1e-9, float(np.sum((full_x - full_x.mean()) ** 2))))
            future_points.append(
                {
                    "period": str(last_period + step),
                    "predicted": round(pred_v, 2),
                    "lower_95": round(pred_v - ci, 2),
                    "upper_95": round(pred_v + ci, 2),
                }
            )

        actual_vs_predicted = [
            {
                "period": periods[i],
                "actual": round(float(y_all[i]), 2),
                "predicted": round(float(full_intercept + full_slope * i), 2),
                "split": "holdout" if i >= train_n else "train",
            }
            for i in range(n)
        ]

        return {
            "status": "completed",
            "task_type": "forecasting",
            "model_name": "Linear Trend Time-Series Forecaster (Chronological Holdout)",
            "target_column": tgt_col,
            "date_column": dt_col,
            "feature_columns": [dt_col],
            "train_size": int(train_n),
            "test_size": int(test_size),
            "metrics": {
                "mae": _safe_float(mae),
                "rmse": _safe_float(rmse),
                "r2": _safe_float(r2),
                "slope_per_period": _safe_float(full_slope),
            },
            "actual_vs_predicted": actual_vs_predicted,
            "forecast": future_points,
            "feature_importance": [],
            "explanation": (
                f"Trained on {train_n} monthly periods and backtested on the final {test_size} periods "
                f"(Holdout MAE = {mae:,.2f}, RMSE = {rmse:,.2f}, R² = {r2:.3f}). "
                f"Projected next {horizon} period(s) with 95% confidence intervals."
            ),
            "suitability": suitability,
        }

    # --- Supervised Regression / Classification ---
    if len(df) < MIN_SUPERVISED_ROWS:
        return {
            "status": "unsuitable",
            "task_type": normalized_task,
            "reason": f"Dataset has only {len(df)} rows. At least {MIN_SUPERVISED_ROWS} rows are needed.",
            "suitability": suitability,
        }

    if normalized_task == "regression":
        tgt = target_column or (
            suitability["regression_targets"][0] if suitability["regression_targets"] else None
        )
        if not tgt or tgt not in df.columns:
            return {
                "status": "unsuitable",
                "task_type": "regression",
                "reason": "No suitable continuous numeric target column available for regression.",
                "suitability": suitability,
            }
        num_feats, cat_feats = _select_features(df, prof, tgt, feature_columns)
        if not num_feats and not cat_feats:
            return {
                "status": "unsuitable",
                "task_type": "regression",
                "reason": "No usable predictor features remaining after excluding the target and ID columns.",
                "suitability": suitability,
            }

        work = df[num_feats + cat_feats + [tgt]].copy()
        work[tgt] = pd.to_numeric(work[tgt], errors="coerce")
        work = work.dropna(subset=[tgt])
        if len(work) < MIN_SUPERVISED_ROWS or float(work[tgt].std()) == 0:
            return {
                "status": "unsuitable",
                "task_type": "regression",
                "reason": f"Target column '{tgt}' has insufficient valid rows or zero variance.",
                "suitability": suitability,
            }

        X = work[num_feats + cat_feats]
        y = work[tgt].to_numpy(dtype=float)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        ridge_pipe = Pipeline([("preprocessor", _build_preprocessor(num_feats, cat_feats)), ("model", Ridge(alpha=1.0))])
        rf_pipe = Pipeline(
            [
                ("preprocessor", _build_preprocessor(num_feats, cat_feats)),
                ("model", RandomForestRegressor(n_estimators=80, max_depth=8, random_state=42)),
            ]
        )
        ridge_pipe.fit(X_train, y_train)
        rf_pipe.fit(X_train, y_train)

        ridge_pred = ridge_pipe.predict(X_test)
        rf_pred = rf_pipe.predict(X_test)
        ridge_r2 = float(r2_score(y_test, ridge_pred))
        rf_r2 = float(r2_score(y_test, rf_pred))

        if rf_r2 >= ridge_r2:
            best_pipe, best_pred, best_name = rf_pipe, rf_pred, "Random Forest Regressor (Scikit-learn)"
        else:
            best_pipe, best_pred, best_name = ridge_pipe, ridge_pred, "Ridge Regression (Scikit-learn)"

        mae = float(mean_absolute_error(y_test, best_pred))
        rmse = float(math.sqrt(mean_squared_error(y_test, best_pred)))
        r2 = float(r2_score(y_test, best_pred))

        avp = [
            {
                "index": int(i + 1),
                "actual": round(float(y_test[i]), 3),
                "predicted": round(float(best_pred[i]), 3),
                "residual": round(float(y_test[i] - best_pred[i]), 3),
            }
            for i in range(min(len(y_test), 100))
        ]

        return {
            "status": "completed",
            "task_type": "regression",
            "model_name": best_name,
            "target_column": tgt,
            "feature_columns": num_feats + cat_feats,
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "metrics": {
                "mae": _safe_float(mae),
                "rmse": _safe_float(rmse),
                "r2": _safe_float(r2),
            },
            "model_comparison": [
                {"model": "Ridge Regression", "r2": _safe_float(ridge_r2), "rmse": _safe_float(math.sqrt(mean_squared_error(y_test, ridge_pred)))},
                {"model": "Random Forest Regressor", "r2": _safe_float(rf_r2), "rmse": _safe_float(math.sqrt(mean_squared_error(y_test, rf_pred)))},
            ],
            "feature_importance": _extract_feature_importances(best_pipe, num_feats, cat_feats),
            "actual_vs_predicted": avp,
            "explanation": (
                f"Evaluated Ridge and Random Forest regressors on an 80/20 split ({len(X_train)} train / {len(X_test)} test). "
                f"Selected {best_name} achieving R² = {r2:.3f}, RMSE = {rmse:,.2f}, and MAE = {mae:,.2f}."
            ),
            "suitability": suitability,
        }

    # --- Classification ---
    tgt = target_column or (
        suitability["classification_targets"][0] if suitability["classification_targets"] else None
    )
    if not tgt or tgt not in df.columns:
        return {
            "status": "unsuitable",
            "task_type": "classification",
            "reason": "No suitable categorical target column (2–10 balanced classes) found for classification.",
            "suitability": suitability,
        }

    num_feats, cat_feats = _select_features(df, prof, tgt, feature_columns)
    if not num_feats and not cat_feats:
        return {
            "status": "unsuitable",
            "task_type": "classification",
            "reason": "No usable predictor features remaining after excluding the target and ID columns.",
            "suitability": suitability,
        }

    work = df[num_feats + cat_feats + [tgt]].dropna(subset=[tgt]).copy()
    work[tgt] = work[tgt].astype(str)
    vc = work[tgt].value_counts()
    valid_classes = vc[vc >= 2].index.tolist()
    work = work[work[tgt].isin(valid_classes)]
    if len(valid_classes) < 2 or len(work) < MIN_SUPERVISED_ROWS:
        return {
            "status": "unsuitable",
            "task_type": "classification",
            "reason": f"Target '{tgt}' requires at least 2 classes with >=2 samples each and >={MIN_SUPERVISED_ROWS} rows.",
            "suitability": suitability,
        }

    X = work[num_feats + cat_feats]
    y = work[tgt].to_numpy()
    stratify_y = y if int(work[tgt].value_counts().min()) >= 3 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_y
    )

    log_pipe = Pipeline(
        [
            ("preprocessor", _build_preprocessor(num_feats, cat_feats)),
            ("model", LogisticRegression(max_iter=500)),
        ]
    )
    rf_pipe = Pipeline(
        [
            ("preprocessor", _build_preprocessor(num_feats, cat_feats)),
            ("model", RandomForestClassifier(n_estimators=80, max_depth=8, random_state=42)),
        ]
    )
    log_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)

    log_pred = log_pipe.predict(X_test)
    rf_pred = rf_pipe.predict(X_test)
    log_f1 = float(f1_score(y_test, log_pred, average="weighted", zero_division=0))
    rf_f1 = float(f1_score(y_test, rf_pred, average="weighted", zero_division=0))

    if rf_f1 >= log_f1:
        best_pipe, best_pred, best_name = rf_pipe, rf_pred, "Random Forest Classifier (Scikit-learn)"
    else:
        best_pipe, best_pred, best_name = log_pipe, log_pred, "Logistic Regression (Scikit-learn)"

    acc = float(accuracy_score(y_test, best_pred))
    prec = float(precision_score(y_test, best_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_test, best_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_test, best_pred, average="weighted", zero_division=0))
    labels = sorted(list(set(y_test.tolist()) | set(best_pred.tolist())))
    cm = confusion_matrix(y_test, best_pred, labels=labels).tolist()

    avp = [
        {
            "index": int(i + 1),
            "actual": str(y_test[i]),
            "predicted": str(best_pred[i]),
            "correct": bool(y_test[i] == best_pred[i]),
        }
        for i in range(min(len(y_test), 100))
    ]

    return {
        "status": "completed",
        "task_type": "classification",
        "model_name": best_name,
        "target_column": tgt,
        "feature_columns": num_feats + cat_feats,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "metrics": {
            "accuracy": _safe_float(acc),
            "precision": _safe_float(prec),
            "recall": _safe_float(rec),
            "f1_score": _safe_float(f1),
        },
        "model_comparison": [
            {"model": "Logistic Regression", "f1_score": _safe_float(log_f1), "accuracy": _safe_float(accuracy_score(y_test, log_pred))},
            {"model": "Random Forest Classifier", "f1_score": _safe_float(rf_f1), "accuracy": _safe_float(accuracy_score(y_test, rf_pred))},
        ],
        "classes": labels,
        "confusion_matrix": cm,
        "feature_importance": _extract_feature_importances(best_pipe, num_feats, cat_feats),
        "actual_vs_predicted": avp,
        "explanation": (
            f"Evaluated Logistic Regression and Random Forest on an 80/20 split ({len(X_train)} train / {len(X_test)} test). "
            f"Selected {best_name} with Accuracy = {acc * 100:.1f}%, Precision = {prec * 100:.1f}%, "
            f"Recall = {rec * 100:.1f}%, and weighted F1 = {f1 * 100:.1f}%."
        ),
        "suitability": suitability,
    }
