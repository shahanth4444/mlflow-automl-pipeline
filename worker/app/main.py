import logging
import os
import pickle
import warnings
from base64 import b64encode
from html import escape
from pathlib import Path
from typing import Any, Dict, List
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from celery import Celery
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    VotingClassifier,
    VotingRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from shared.job_store import JobStore

ROOT_DIR = Path(__file__).resolve().parents[2]
BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://redis:6379/0")
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
OUTPUT_ROOT = Path(os.getenv("OUTPUT_ROOT", str(ROOT_DIR / "output")))
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

app = Celery("automl", broker=BROKER_URL, backend=BROKER_URL)
app.conf.task_serializer = "json"
app.conf.result_serializer = "json"
app.conf.accept_content = ["json"]
app.conf.task_track_started = True

job_store = JobStore()


def _prepare_dataset(dataset_path: str, target_column: str) -> tuple:
    df = pd.read_csv(dataset_path)
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found in dataset. Available columns: {list(df.columns)}"
        )
    X = df.drop(columns=[target_column])
    y = df[target_column]
    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()
    numerical_features = X.select_dtypes(
        exclude=["object", "category"]
    ).columns.tolist()
    return df, X, y, categorical_features, numerical_features


def _build_data_profile_html(df: pd.DataFrame, output_path: Path) -> None:
    stats_rows = []
    for column in df.columns:
        series = df[column]
        dtype_str = str(series.dtype)
        missing = int(series.isna().sum())
        unique = int(series.nunique(dropna=True))
        if pd.api.types.is_numeric_dtype(series):
            mean_val = f"{series.mean():.4f}" if not series.isna().all() else "N/A"
            std_val = f"{series.std():.4f}" if not series.isna().all() else "N/A"
            min_val = f"{series.min()}" if not series.isna().all() else "N/A"
            max_val = f"{series.max()}" if not series.isna().all() else "N/A"
        else:
            mean_val = "N/A"
            std_val = "N/A"
            min_val = "N/A"
            max_val = "N/A"
        stats_rows.append(
            f"<tr><td>{escape(str(column))}</td><td>{escape(dtype_str)}</td>"
            f"<td>{missing}</td><td>{unique}</td>"
            f"<td>{escape(mean_val)}</td><td>{escape(std_val)}</td>"
            f"<td>{escape(str(min_val))}</td><td>{escape(str(max_val))}</td></tr>"
        )

    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] >= 2:
        corr_html = numeric_df.corr().to_html(classes="corr-table", float_format="%.3f")
    else:
        corr_html = "<p>Not enough numeric columns for correlation analysis.</p>"

    dist_images = []
    for col in numeric_df.columns[:20]:
        fig, ax = plt.subplots(figsize=(4, 3))
        numeric_df[col].dropna().hist(
            bins=20, ax=ax, color="#4a90d9", edgecolor="white"
        )
        ax.set_title(col, fontsize=10)
        ax.tick_params(labelsize=8)
        fig.tight_layout()
        img_path = output_path.parent / f"_dist_{col}.png"
        fig.savefig(img_path, dpi=80)
        plt.close(fig)
        with open(img_path, "rb") as fh:
            encoded = b64encode(fh.read()).decode()
        dist_images.append(
            f'<div style="display:inline-block;margin:5px"><img src="data:image/png;base64,{encoded}" /></div>'
        )
        img_path.unlink(missing_ok=True)

    html = f"""<!DOCTYPE html>
<html>
<head><title>Data Profile</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 20px; }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
th {{ background-color: #4a90d9; color: white; }}
tr:nth-child(even) {{ background-color: #f9f9f9; }}
h1, h2 {{ color: #333; }}
.corr-table {{ max-width: 800px; }}
</style>
</head>
<body>
<h1>Data Profile</h1>
<p>Shape: {df.shape[0]} rows x {df.shape[1]} columns</p>
<h2>Variables</h2>
<table>
<tr><th>Column</th><th>dtype</th><th>Missing</th><th>Unique</th><th>Mean</th><th>Std</th><th>Min</th><th>Max</th></tr>
{''.join(stats_rows)}
</table>
<h2>Distributions</h2>
{''.join(dist_images) if dist_images else '<p>No numeric columns to plot.</p>'}
<h2>Correlations</h2>
{corr_html}
</body>
</html>"""
    output_path.write_text(html, encoding="utf-8")


def _create_preprocessor(
    numeric_features: List[str], categorical_features: List[str]
) -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transformers = []
    if numeric_features:
        transformers.append(("num", numeric_transformer, numeric_features))
    if categorical_features:
        transformers.append(("cat", categorical_transformer, categorical_features))
    return ColumnTransformer(transformers, remainder="drop")


def _get_feature_names_from_pipeline(
    pipeline: Pipeline, numeric_features: List[str], categorical_features: List[str]
) -> List[str]:
    preprocessor = pipeline.named_steps.get("preprocessor")
    if preprocessor is None:
        return numeric_features + categorical_features
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        pass
    names = list(numeric_features)
    for name, transformer, cols in preprocessor.transformers_:
        if name == "cat":
            try:
                encoder = transformer.named_steps["encoder"]
                cat_names = list(encoder.get_feature_names_out(cols))
                names.extend(cat_names)
            except Exception:
                names.extend(cols)
    return names


def _build_models(task_type: str) -> List[Dict[str, Any]]:
    if task_type == "classification":
        return [
            {
                "name": "LogisticRegression",
                "model": LogisticRegression(max_iter=500, random_state=42),
            },
            {
                "name": "RandomForestClassifier",
                "model": RandomForestClassifier(n_estimators=100, random_state=42),
            },
            {
                "name": "DecisionTreeClassifier",
                "model": DecisionTreeClassifier(random_state=42),
            },
            {"name": "SVC", "model": SVC(probability=True, random_state=42)},
            {
                "name": "GradientBoostingClassifier",
                "model": GradientBoostingClassifier(n_estimators=100, random_state=42),
            },
            {
                "name": "VotingEnsemble",
                "model": VotingClassifier(
                    estimators=[
                        ("lr", LogisticRegression(max_iter=500, random_state=42)),
                        (
                            "rf",
                            RandomForestClassifier(n_estimators=100, random_state=42),
                        ),
                        (
                            "gb",
                            GradientBoostingClassifier(
                                n_estimators=100, random_state=42
                            ),
                        ),
                    ],
                    voting="soft",
                ),
            },
        ]
    return [
        {"name": "LinearRegression", "model": LinearRegression()},
        {"name": "Ridge", "model": Ridge(random_state=42)},
        {
            "name": "RandomForestRegressor",
            "model": RandomForestRegressor(n_estimators=100, random_state=42),
        },
        {
            "name": "DecisionTreeRegressor",
            "model": DecisionTreeRegressor(random_state=42),
        },
        {"name": "SVR", "model": SVR()},
        {
            "name": "GradientBoostingRegressor",
            "model": GradientBoostingRegressor(n_estimators=100, random_state=42),
        },
        {
            "name": "VotingEnsemble",
            "model": VotingRegressor(
                estimators=[
                    ("lr", Ridge(random_state=42)),
                    ("rf", RandomForestRegressor(n_estimators=100, random_state=42)),
                    (
                        "gb",
                        GradientBoostingRegressor(n_estimators=100, random_state=42),
                    ),
                ],
            ),
        },
    ]


def _get_model_params(model) -> Dict[str, str]:
    params = {}
    try:
        raw_params = model.get_params(deep=False)
        for k, v in raw_params.items():
            params[str(k)] = str(v)
    except Exception:
        pass
    return params


def _evaluate_model(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, task_type: str
) -> float:
    scoring = "f1_macro" if task_type == "classification" else "r2"
    try:
        cv_folds = min(5, max(2, len(y)))
        scores = cross_val_score(
            pipeline, X, y, cv=cv_folds, scoring=scoring, error_score="raise"
        )
        return float(np.mean(scores))
    except Exception:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        if task_type == "classification":
            return float(f1_score(y_test, preds, average="macro"))
        return float(r2_score(y_test, preds))


def _save_feature_importance(
    pipeline: Pipeline,
    numeric_features: List[str],
    categorical_features: List[str],
    output_dir: Path,
) -> None:
    feature_names = _get_feature_names_from_pipeline(
        pipeline, numeric_features, categorical_features
    )

    estimator = None
    for step_name in ("classifier", "regressor"):
        if step_name in pipeline.named_steps:
            estimator = pipeline.named_steps[step_name]
            break

    if estimator is not None and hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_
    elif estimator is not None and hasattr(estimator, "coef_"):
        coef = estimator.coef_
        if coef.ndim > 1:
            importance = np.mean(np.abs(coef), axis=0)
        else:
            importance = np.abs(coef)
    else:
        importance = np.ones(len(feature_names)) / max(1, len(feature_names))

    if len(feature_names) != len(importance):
        min_len = min(len(feature_names), len(importance))
        feature_names = feature_names[:min_len]
        importance = importance[:min_len]

    if len(feature_names) == 0:
        feature_names = ["feature"]
        importance = np.array([1.0])

    order = np.argsort(importance)[::-1][:15]
    plt.figure(figsize=(10, 6))
    plt.barh(
        [feature_names[i] for i in reversed(order)],
        importance[list(reversed(order))],
        color="#4a90d9",
        edgecolor="white",
    )
    plt.xlabel("Importance")
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close()


def _save_shap_plot(
    pipeline: Pipeline, X_sample: pd.DataFrame, output_dir: Path
) -> None:
    try:
        import shap

        preprocessor = pipeline.named_steps.get("preprocessor")
        estimator = None
        for step_name in ("classifier", "regressor"):
            if step_name in pipeline.named_steps:
                estimator = pipeline.named_steps[step_name]
                break

        if preprocessor is None or estimator is None:
            raise ValueError("Pipeline structure not recognized")

        X_transformed = preprocessor.transform(X_sample)
        try:
            feature_names = list(preprocessor.get_feature_names_out())
        except Exception:
            feature_names = [f"feature_{i}" for i in range(X_transformed.shape[1])]

        if hasattr(X_transformed, "toarray"):
            X_transformed = X_transformed.toarray()

        X_df = pd.DataFrame(
            X_transformed, columns=feature_names[: X_transformed.shape[1]]
        )

        sample_size = min(50, len(X_df))
        X_bg = X_df.iloc[:sample_size]

        try:
            explainer = shap.TreeExplainer(
                estimator, feature_perturbation="interventional", data=X_bg
            )
            shap_values = explainer.shap_values(X_bg)
        except Exception:
            try:
                explainer = shap.TreeExplainer(estimator)
                shap_values = explainer.shap_values(X_bg)
            except Exception:
                explainer = shap.KernelExplainer(estimator.predict, X_bg)
                shap_values = explainer.shap_values(X_bg)

        if isinstance(shap_values, list):
            shap_values = shap_values[0] if len(shap_values) > 0 else shap_values

        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_bg, show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(output_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close("all")
    except Exception as exc:
        logger.warning("SHAP plot generation failed: %s. Creating fallback.", exc)
        plt.figure(figsize=(10, 6))
        plt.text(
            0.5,
            0.5,
            f"SHAP analysis could not be generated\n({type(exc).__name__})",
            ha="center",
            va="center",
            fontsize=12,
            color="#666",
        )
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(output_dir / "shap_summary.png", dpi=150)
        plt.close()


def _write_leaderboard(rows: List[Dict[str, Any]], output_dir: Path) -> None:
    leaderboard = pd.DataFrame(rows)
    leaderboard = leaderboard.sort_values("mean_cv_score", ascending=False).reset_index(
        drop=True
    )
    leaderboard.to_csv(output_dir / "leaderboard.csv", index=False)


def _write_summary_report(
    output_dir: Path,
    best_model_name: str,
    best_score: float,
    metric_name: str,
    leaderboard_rows: List[Dict[str, Any]],
) -> None:
    leaderboard_df = pd.DataFrame(leaderboard_rows).sort_values(
        "mean_cv_score", ascending=False
    )
    leaderboard_html = leaderboard_df.to_html(
        index=False, classes="leaderboard", float_format="%.4f"
    )

    fi_path = output_dir / "feature_importance.png"
    fi_img = ""
    if fi_path.exists():
        with open(fi_path, "rb") as fh:
            fi_img = f'<img src="data:image/png;base64,{b64encode(fh.read()).decode()}" style="max-width:100%" />'

    shap_path = output_dir / "shap_summary.png"
    shap_img = ""
    if shap_path.exists():
        with open(shap_path, "rb") as fh:
            shap_img = f'<img src="data:image/png;base64,{b64encode(fh.read()).decode()}" style="max-width:100%" />'

    report = f"""<!DOCTYPE html>
<html>
<head><title>AutoML Summary Report</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 30px; color: #333; }}
h1 {{ color: #2c3e50; border-bottom: 2px solid #4a90d9; padding-bottom: 10px; }}
h2 {{ color: #4a90d9; margin-top: 30px; }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
th {{ background-color: #4a90d9; color: white; }}
tr:nth-child(even) {{ background-color: #f9f9f9; }}
.highlight {{ background-color: #e8f4fd; padding: 15px; border-radius: 5px; margin: 10px 0; }}
</style>
</head>
<body>
<h1>AutoML Summary Report</h1>

<h2>Data Summary</h2>
<p>Data profile report available at <a href="data_profile.html">data_profile.html</a>.</p>

<h2>Best Model</h2>
<div class="highlight">
<p><strong>Algorithm:</strong> {escape(best_model_name)}</p>
<p><strong>{escape(metric_name)}:</strong> {best_score:.4f}</p>
</div>

<h2>Leaderboard</h2>
{leaderboard_html}

<h2>Feature Importance</h2>
{fi_img if fi_img else '<p>Feature importance plot not available.</p>'}

<h2>Explainability</h2>
{shap_img if shap_img else '<p>SHAP summary plot not available.</p>'}
</body>
</html>"""
    (output_dir / "summary_report.html").write_text(report, encoding="utf-8")


def _create_deployment_package(output_dir: Path, model_path: Path) -> None:
    deployment_dir = output_dir / "deployment"
    deployment_dir.mkdir(parents=True, exist_ok=True)
    (deployment_dir / "model.pkl").write_bytes(model_path.read_bytes())

    (deployment_dir / "requirements.txt").write_text(
        "fastapi==0.115.0\nuvicorn[standard]==0.30.6\nscikit-learn==1.4.0\npandas==2.2.3\nnumpy==1.26.4\n",
        encoding="utf-8",
    )

    main_py = """import pickle
from typing import Any, Dict, List, Union

import pandas as pd
from fastapi import FastAPI

app = FastAPI(title="Model Prediction Service")

with open("model.pkl", "rb") as f:
    model = pickle.load(f)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: Union[Dict[str, Any], List[Dict[str, Any]]]):
    if isinstance(payload, dict):
        df = pd.DataFrame([payload])
    else:
        df = pd.DataFrame(payload)
    predictions = model.predict(df)
    result = []
    for p in predictions:
        result.append(p.item() if hasattr(p, "item") else p)
    return {"predictions": result}
"""
    (deployment_dir / "main.py").write_text(main_py, encoding="utf-8")

    dockerfile = """FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY . /app
EXPOSE 8001
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]
"""
    (deployment_dir / "Dockerfile").write_text(dockerfile, encoding="utf-8")


@app.task(name="run_automl_task")
def run_automl_task(
    job_id: str,
    dataset_path: str,
    target_column: str,
    task_type: str,
    time_budget_seconds: int,
) -> Dict[str, Any]:
    warnings.filterwarnings("ignore")
    logger.info("Starting AutoML task for %s", job_id)
    job_store.mark_running(job_id)
    output_dir = OUTPUT_ROOT / job_id
    output_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    experiment_name = f"automl-job-{job_id}"
    mlflow.set_experiment(experiment_name)

    try:
        df, X, y, categorical_features, numerical_features = _prepare_dataset(
            dataset_path, target_column
        )

        if y.isna().any():
            valid_idx = ~y.isna()
            X = X[valid_idx]
            y = y[valid_idx]
            df = df[valid_idx]
            if len(y) < 2:
                raise ValueError(
                    "Dataset has too few rows after dropping missing targets."
                )

        if task_type == "classification":
            if len(y.unique()) < 2:
                raise ValueError(
                    "Classification target must have at least 2 unique classes."
                )

        _build_data_profile_html(df, output_dir / "data_profile.html")

        preprocessor = _create_preprocessor(numerical_features, categorical_features)

        models = _build_models(task_type)
        rows: List[Dict[str, Any]] = []
        best_score = -float("inf")
        best_pipeline = None
        best_model_name = ""
        best_run_id = ""
        metric_name = "f1_macro" if task_type == "classification" else "r2"

        step_label = "classifier" if task_type == "classification" else "regressor"

        start_time = time.time()
        for idx, model_info in enumerate(models):
            if time.time() - start_time >= time_budget_seconds:
                logger.warning(
                    "Time budget of %ds exceeded. Stopping early.", time_budget_seconds
                )
                break

            model_name = model_info["name"]
            estimator = model_info["model"]
            pipeline = Pipeline(
                steps=[("preprocessor", preprocessor), (step_label, estimator)]
            )

            try:
                score = _evaluate_model(pipeline, X, y, task_type)
            except Exception as eval_exc:
                logger.warning("Model %s failed evaluation: %s", model_name, eval_exc)
                continue

            model_params = _get_model_params(estimator)

            with mlflow.start_run(run_name=model_name) as run:
                mlflow.log_param("model_type", model_name)
                mlflow.log_param(
                    "feature_engineering_steps", "imputer,scaler,one_hot_encoding"
                )
                for pk, pv in list(model_params.items())[:20]:
                    mlflow.log_param(f"hp_{pk}", pv)
                mlflow.log_metric("cv_score", score)
                mlflow.set_tag("job_id", job_id)

                rows.append(
                    {
                        "model_id": f"{model_name}-{idx + 1}",
                        "model_type": model_name,
                        "mean_cv_score": score,
                        "metric": metric_name,
                    }
                )

                if score > best_score:
                    best_score = score
                    best_model_name = model_name
                    best_run_id = run.info.run_id

                    best_pipeline = Pipeline(
                        steps=[("preprocessor", preprocessor), (step_label, estimator)]
                    )
                    best_pipeline.fit(X, y)
                    mlflow.sklearn.log_model(best_pipeline, artifact_path="best_model")

        if best_pipeline is None:
            raise RuntimeError("No valid pipeline was trained")

        model_path = output_dir / "best_model.pkl"
        with open(model_path, "wb") as handle:
            pickle.dump(best_pipeline, handle)

        _write_leaderboard(rows, output_dir)
        _save_feature_importance(
            best_pipeline, numerical_features, categorical_features, output_dir
        )

        shap_sample = X.head(min(100, len(X)))
        _save_shap_plot(best_pipeline, shap_sample, output_dir)

        _write_summary_report(
            output_dir, best_model_name, best_score, metric_name, rows
        )
        _create_deployment_package(output_dir, model_path)

        result = {
            "job_id": job_id,
            "best_model_name": best_model_name,
            "best_model_score": float(best_score),
            "evaluation_metric": metric_name,
            "mlflow_run_id": best_run_id,
        }
        job_store.mark_success(job_id, result)
        return result
    except Exception as exc:
        logger.exception("AutoML task failed for %s", job_id)
        job_store.mark_failed(job_id, str(exc))
        raise


if __name__ == "__main__":
    app.worker_main()
