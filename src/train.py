"""Train, compare and save both models. Run from the project root: python -m src.train"""
import json

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from src import config
from src.evaluation import best_threshold, evaluate
from src.preprocessing import build_preprocessor, load_data, split_xy


def make_models() -> dict:
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=config.RANDOM_STATE),
    }
    return {name: Pipeline([("prep", build_preprocessor()), ("model", est)])
            for name, est in estimators.items()}


def main():
    df = load_data()
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    config.MODEL_DIR.mkdir(exist_ok=True)

    results, fitted = {}, {}
    for name, pipe in make_models().items():
        # Threshold and model choice use training data only.
        oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        threshold = best_threshold(y_train, oof)
        cv_scores = evaluate(y_train, oof, threshold)

        pipe.fit(X_train, y_train)
        test = evaluate(y_test, pipe.predict_proba(X_test)[:, 1], threshold)
        importance = permutation_importance(
            pipe, X_test, y_test, scoring="roc_auc", n_repeats=10,
            random_state=config.RANDOM_STATE)

        results[name] = {
            "threshold": threshold,
            "cv": {k: cv_scores[k] for k in
                   ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]},
            "test": test,
            "importance": dict(zip(X.columns, importance.importances_mean.tolist())),
        }
        fitted[name] = pipe
        joblib.dump(pipe, config.MODEL_FILES[name])

    selected = max(results, key=lambda n: results[n]["cv"]["roc_auc"])

    # Score every existing customer with a model that did not train on that customer.
    scores = cross_val_predict(make_models()[selected], X, y, cv=cv,
                               method="predict_proba")[:, 1]
    pd.DataFrame({config.ID_COL: df[config.ID_COL], "probability": scores}).to_csv(
        config.SCORES_PATH, index=False)

    # "Typical customer" values, used to explain individual predictions.
    baseline = {c: float(X_train[c].median()) for c in config.NUMERIC}
    baseline.update({c: X_train[c].mode()[0] for c in config.CATEGORICAL})

    meta = {"selected_model": selected, "sklearn_version": sklearn.__version__,
            "train_rows": len(X_train), "test_rows": len(X_test),
            "baseline": baseline, "models": results}
    config.METRICS_PATH.write_text(json.dumps(meta))

    for name, r in results.items():
        print(f"\n{name} (threshold {r['threshold']})")
        for split in ["cv", "test"]:
            print(f"  {split:4s}", {k: round(v, 3) for k, v in r[split].items()
                                  if isinstance(v, float)})
        print("  confusion:", r["test"]["confusion_matrix"])
    print("\nSelected model:", selected)


if __name__ == "__main__":
    main()
