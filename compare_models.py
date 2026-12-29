"""Compare three classifiers on the split used in GenDollar.ipynb.

Usage:
    python compare_models.py                    # download the data from UCI
    python compare_models.py --csv data.csv     # use a local copy

Writes results/model_comparison.json and results/model_comparison.md.
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from torch_mlp import TorchMLPClassifier

UCI_CSV = "https://archive.ics.uci.edu/static/public/2/data.csv"
RESULTS_DIR = Path(__file__).parent / "results"

LOW, HIGH = "<=50K", ">50K"
UNUSED_COLUMNS = ["fnlwgt", "capital-gain", "capital-loss"]
SPLIT_SEED = 29
MODEL_SEEDS = range(5)
BOOTSTRAP_SAMPLES = 1000
SUBSAMPLES = 10
SUBSAMPLE_FRACTION = 0.8
METRICS = ("accuracy", "precision", "recall", "roc_auc")

# Logistic regression results in README.md. Matching them shows that this
# script uses the notebook's rows, features and split.
PUBLISHED_LOGREG = {
    "All": {"test_rows": 9045, "accuracy": 0.827, "recall": 0.558, "roc_auc": 0.882},
    "Women": {"test_rows": 2939, "accuracy": 0.914, "recall": 0.404, "roc_auc": 0.911},
    "Men": {"test_rows": 6106, "accuracy": 0.789, "recall": 0.589, "roc_auc": 0.854},
}

# Every model gets five candidates and the same 5-fold search.
CANDIDATES = {
    "Logistic regression": (
        LogisticRegression(max_iter=1000),
        {"model__C": [0.01, 0.1, 1, 10, 100]},
    ),
    "Gradient boosting": (
        HistGradientBoostingClassifier(early_stopping=False, random_state=0),
        [
            {"model__learning_rate": [0.05], "model__max_iter": [100, 200, 400]},
            {"model__learning_rate": [0.1], "model__max_iter": [100, 200]},
        ],
    ),
    "PyTorch MLP": (
        TorchMLPClassifier(),
        [
            {"model__hidden_sizes": [(32,), (64, 32), (128, 64)]},
            {"model__hidden_sizes": [(64, 32)], "model__dropout": [0.0, 0.4]},
        ],
    ),
}


def load_adult(source=UCI_CSV):
    raw = pd.read_csv(source, na_values="?", skipinitialspace=True)
    data = raw.dropna().drop(columns=UNUSED_COLUMNS)
    # The UCI test partition writes each label with a trailing period.
    data["income"] = data["income"].str.rstrip(".")
    labels = set(data["income"])
    if labels != {LOW, HIGH}:
        raise ValueError(f"expected labels {LOW} and {HIGH}, got {sorted(labels)}")
    return data


def split_groups(data):
    return {
        "All": data,
        "Women": data[data["sex"] == "Female"],
        "Men": data[data["sex"] == "Male"],
    }


def split(data):
    X = data.drop(columns=["income", "sex"])
    y = data["income"]
    return train_test_split(X, y, test_size=0.20, random_state=SPLIT_SEED, stratify=y)


def make_pipeline(X, model):
    numeric = X.select_dtypes(include="number").columns
    categorical = X.columns.difference(numeric)
    # HistGradientBoostingClassifier and PyTorch both need dense input.
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ]
    )
    return Pipeline([("prep", preprocess), ("model", model)])


def fit_and_score(pipeline, params, X_train, y_train, X_test):
    # Workers already use one core each. Letting PyTorch add threads slows it down.
    torch.set_num_threads(1)
    fitted = clone(pipeline).set_params(**params).fit(X_train, y_train)
    return fitted.predict_proba(X_test)[:, 1]


def tune_and_predict(name, X_train, y_train, X_test, jobs):
    """Return the chosen settings, then test probabilities per seed and subsample."""
    model, grid = CANDIDATES[name]
    search = GridSearchCV(
        make_pipeline(X_train, model), grid, cv=5, n_jobs=jobs, refit=False
    )
    search.fit(X_train, y_train)
    best = search.best_params_

    # The lbfgs solver uses no random numbers, so one fit is enough for it.
    seeds = [None] if isinstance(model, LogisticRegression) else MODEL_SEEDS
    runs = [best if s is None else {**best, "model__random_state": s} for s in seeds]
    probabilities = Parallel(n_jobs=jobs)(
        delayed(fit_and_score)(search.estimator, run, X_train, y_train, X_test)
        for run in runs
    )

    # Seeds only show how much a model depends on its own randomness. Changing
    # the training rows shows how much it depends on the data it was given.
    subsampled = Parallel(n_jobs=jobs)(
        delayed(fit_and_score)(
            search.estimator, best, *draw_subsample(X_train, y_train, s), X_test
        )
        for s in range(SUBSAMPLES)
    )
    return best, probabilities, subsampled


def draw_subsample(X_train, y_train, seed):
    X, _, y, _ = train_test_split(
        X_train,
        y_train,
        train_size=SUBSAMPLE_FRACTION,
        random_state=seed,
        stratify=y_train,
    )
    return X, y


def score(is_high, probabilities):
    """Score each fit. Threshold metrics use the default 0.5 cutoff."""
    per_seed = [
        {
            "accuracy": accuracy_score(is_high, p > 0.5),
            "precision": precision_score(is_high, p > 0.5, zero_division=0),
            "recall": recall_score(is_high, p > 0.5),
            "roc_auc": roc_auc_score(is_high, p),
        }
        for p in probabilities
    ]
    return pd.DataFrame(per_seed)


def spread(scores):
    return {m: round(float(scores[m].std()), 4) for m in METRICS}


def bootstrap_differences(is_high, predictions, jobs):
    """95% intervals for the metric differences between pairs of models.

    Each resample scores every model on the same rows. That cancels the noise
    the models share, so the interval describes the difference itself.
    """
    rng = np.random.default_rng(0)
    rows = [rng.integers(0, len(is_high), len(is_high)) for _ in range(BOOTSTRAP_SAMPLES)]

    def resample(index):
        return {
            name: score(is_high[index], [p[index] for p in probabilities]).mean()
            for name, probabilities in predictions.items()
        }

    samples = Parallel(n_jobs=jobs)(delayed(resample)(index) for index in rows)
    logreg, boosting, mlp = CANDIDATES
    intervals = []
    for left, right in [(boosting, logreg), (mlp, logreg), (mlp, boosting)]:
        for metric in METRICS:
            diffs = [sample[left][metric] - sample[right][metric] for sample in samples]
            low, high = np.percentile(diffs, [2.5, 97.5])
            intervals.append(
                {
                    "comparison": f"{left} minus {right}",
                    "metric": metric,
                    "low": round(float(low), 4),
                    "high": round(float(high), 4),
                }
            )
    return intervals


def flag_top(scores, count):
    flagged = np.zeros(len(scores), dtype=bool)
    flagged[np.argsort(-scores, kind="stable")[:count]] = True
    return flagged


def compare_at_equal_count(is_high, logreg, boosting):
    """Compare recall when both models flag the same number of people.

    A model can raise its recall just by predicting >50K more often. Lowering
    the logistic regression cutoff until the counts match removes that effect.
    The match uses predictions only, never the test labels.
    """

    def recalls(index):
        flagged = boosting[index] > 0.5
        matched = flag_top(logreg[index], flagged.sum())
        truth = is_high[index]
        return recall_score(truth, matched), recall_score(truth, flagged)

    rng = np.random.default_rng(0)
    gains = []
    for _ in range(BOOTSTRAP_SAMPLES):
        matched, boosted = recalls(rng.integers(0, len(is_high), len(is_high)))
        gains.append(boosted - matched)
    low, high = np.percentile(gains, [2.5, 97.5])

    matched, boosted = recalls(np.arange(len(is_high)))
    at_half = logreg > 0.5
    return {
        "logreg_flagged": int(at_half.sum()),
        "logreg_found": int((at_half & is_high).sum()),
        "boosting_flagged": int((boosting > 0.5).sum()),
        "boosting_found": int(((boosting > 0.5) & is_high).sum()),
        "logreg_recall_at_boosting_count": round(float(matched), 4),
        "boosting_recall": round(float(boosted), 4),
        "gain_low": round(float(low), 4),
        "gain_high": round(float(high), 4),
    }


def check_reproduces_notebook(group, test_rows, scores):
    expected = PUBLISHED_LOGREG[group]
    actual = {
        m: test_rows if m == "test_rows" else round(float(scores[m]), 3) for m in expected
    }
    if actual != expected:
        raise RuntimeError(
            f"{group}: logistic regression no longer matches README.md. "
            f"Expected {expected}, got {actual}."
        )


def compare(data, jobs=-1):
    results = []
    for group, subset in split_groups(data).items():
        X_train, X_test, y_train, y_test = split(subset)
        is_high = (y_test == HIGH).to_numpy()
        predictions, models = {}, {}
        for name in CANDIDATES:
            best, predictions[name], subsampled = tune_and_predict(
                name, X_train, y_train, X_test, jobs
            )
            scores = score(is_high, predictions[name])
            models[name] = {
                "best_params": {k.removeprefix("model__"): v for k, v in best.items()},
                "fits": len(scores),
                **{m: round(float(scores[m].mean()), 4) for m in METRICS},
                "seed_std": spread(scores) if len(scores) > 1 else None,
                "subsample_std": spread(score(is_high, subsampled)),
            }
            if name == "Logistic regression":
                check_reproduces_notebook(group, len(y_test), scores.mean())
            print(f"{group:<6} {name:<20} {models[name]}", flush=True)
        results.append(
            {
                "group": group,
                "test_rows": len(y_test),
                "test_high_earners": int(is_high.sum()),
                "baseline_accuracy": round(float((~is_high).mean()), 4),
                "models": models,
                "differences": bootstrap_differences(is_high, predictions, jobs),
                "equal_count": compare_at_equal_count(
                    is_high,
                    predictions["Logistic regression"][0],
                    predictions["Gradient boosting"][0],
                ),
            }
        )
    return results


def to_markdown(results):
    lines = [
        "# Model comparison",
        "",
        "Generated by `compare_models.py`. Do not edit by hand.",
        "",
        "Accuracy, precision and recall use the default 0.5 cutoff. "
        f"Boosting and PyTorch scores are the mean of {len(MODEL_SEEDS)} seeds.",
        "",
        "| Group | Test rows | Model | Accuracy | Always guess <=50K "
        "| Precision | Recall for >50K | ROC AUC |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        for name, m in r["models"].items():
            lines.append(
                f"| {r['group']} | {r['test_rows']:,} | {name} | {m['accuracy']:.3f} "
                f"| {r['baseline_accuracy']:.3f} | {m['precision']:.3f} "
                f"| {m['recall']:.3f} | {m['roc_auc']:.3f} |"
            )
    lines += [
        "",
        "## Differences between models",
        "",
        f"95% intervals from {BOOTSTRAP_SAMPLES:,} paired bootstrap resamples of the "
        "test rows. An interval that contains 0 means this test set cannot separate "
        "the two models. PyTorch metrics are averaged over seeds first, so the "
        "intervals do not include seed variation.",
        "",
        "| Group | Comparison | Accuracy | Precision | Recall for >50K | ROC AUC |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in results:
        table = pd.DataFrame(r["differences"])
        for comparison, rows in table.groupby("comparison", sort=False):
            cells = [f"{d.low:+.3f} to {d.high:+.3f}" for d in rows.itertuples()]
            lines.append(f"| {r['group']} | {comparison} | {' | '.join(cells)} |")
    lines += [
        "",
        "## Recall when both models flag the same number of people",
        "",
        "Boosting predicts >50K more often than logistic regression at 0.5. Here the "
        "logistic regression cutoff is lowered until both flag the same number of "
        "test rows. The interval is for the recall gain that is left.",
        "",
        "| Group | Logistic flagged (correct) | Boosting flagged (correct) "
        "| Logistic recall at 0.5 | Logistic recall, equal count | Boosting recall "
        "| 95% interval of gain |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        e = r["equal_count"]
        at_half = r["models"]["Logistic regression"]["recall"]
        lines.append(
            f"| {r['group']} | {e['logreg_flagged']:,} ({e['logreg_found']:,}) "
            f"| {e['boosting_flagged']:,} ({e['boosting_found']:,}) | {at_half:.3f} "
            f"| {e['logreg_recall_at_boosting_count']:.3f} | {e['boosting_recall']:.3f} "
            f"| {e['gain_low']:+.3f} to {e['gain_high']:+.3f} |"
        )
    lines += [
        "",
        "## Stability",
        "",
        f"Standard deviation of each test score. `Seed` refits on the same rows with "
        f"{len(MODEL_SEEDS)} seeds. `Data` refits with one seed on {SUBSAMPLES} random "
        f"{SUBSAMPLE_FRACTION:.0%} subsamples of the training rows. The subsamples "
        "overlap, so compare models with each other rather than reading these as errors. "
        "Boosting uses no randomness with these settings, so its seed rows are 0.",
        "",
        "| Group | Model | Source | Accuracy | Precision | Recall for >50K | ROC AUC |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in results:
        for name, m in r["models"].items():
            for source, stds in [("Seed", m["seed_std"]), ("Data", m["subsample_std"])]:
                if stds is not None:
                    cells = " | ".join(f"{stds[metric]:.4f}" for metric in METRICS)
                    lines.append(f"| {r['group']} | {name} | {source} | {cells} |")
    lines += [
        "",
        "## Chosen settings",
        "",
        "| Group | Model | Settings |",
        "|---|---|---|",
    ]
    for r in results:
        for name, m in r["models"].items():
            settings = ", ".join(f"{k}={v}" for k, v in m["best_params"].items())
            lines.append(f"| {r['group']} | {name} | `{settings}` |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", default=UCI_CSV, help="path or URL of the UCI CSV")
    parser.add_argument("--jobs", type=int, default=-1, help="parallel workers")
    args = parser.parse_args()

    results = compare(load_adult(args.csv), args.jobs)
    report = {
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "results": results,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "model_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    (RESULTS_DIR / "model_comparison.md").write_text(to_markdown(results))


if __name__ == "__main__":
    main()
