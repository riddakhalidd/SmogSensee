"""Tune and compare models that predict TOMORROW's PM2.5 in Lahore.
Reads : data/model_table.csv   (features, target and the train/val/test label from prepare.py)
Writes: outputs/results_table.csv, outputs/best_params.json
        outputs/models/*.joblib  (not uploaded to GitHub)
        outputs/6_error_train_val_test.png, 7_test_predictions.png, 8_overfitting_check.png,
        outputs/9_accuracy_vs_complexity.png, 10_feature_importance.png
"""
import json
import os
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from prepare import aqi_category, pm25_to_aqi

warnings.filterwarnings("ignore")
SEED = 42
OUT, MODELS = Path("outputs"), Path("outputs/models")
TARGET = "target_pm25_tomorrow"
BASE = "Baseline (tomorrow = today)"
BLUE, ORANGE, RED, GREY = "#257de0", "#f47230", "#d03b3b", "#888888"
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25,
                    "axes.spines.top": False, "axes.spines.right": False})


def metrics(y_true, y_pred):
    cat_true = pd.Series(y_true).apply(lambda v: aqi_category(pm25_to_aqi(v))).values
    cat_pred = pd.Series(y_pred).apply(lambda v: aqi_category(pm25_to_aqi(max(v, 0)))).values
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
            "category_acc": float(np.mean(cat_true == cat_pred))}


def candidates():
    svr = TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), SVR(kernel="rbf")),
                                     transformer=StandardScaler())
    rf = RandomForestRegressor(random_state=SEED, n_jobs=-1)
    xgb = XGBRegressor(random_state=SEED, n_jobs=-1, tree_method="hist", subsample=0.8, colsample_bytree=0.8)
    return {
        "RandomForest": (rf, {"n_estimators": [200], "max_depth": [5, 10, None],
                              "min_samples_leaf": [1, 3, 5], "max_features": [0.5, 1.0]}),
        "XGBoost": (xgb, {"n_estimators": [200, 400], "max_depth": [3, 5], "learning_rate": [0.03, 0.1]}),
        "SVR": (svr, {"regressor__svr__C": [1, 10, 100], "regressor__svr__gamma": ["scale", 0.01, 0.05],
                       "regressor__svr__epsilon": [0.05, 0.2]}),
    }


def inference_us_per_row(model, X, repeats=20):
    model.predict(X)  # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        model.predict(X)
    return 1e6 * (time.perf_counter() - t0) / repeats / len(X)


def main():
    t = pd.read_csv("data/model_table.csv", parse_dates=["date"])
    feats = [c for c in t.columns if c not in ("date", TARGET, "split")]
    tr, va, te = (t["split"] == s for s in ("train", "val", "test"))
    trva = tr | va
    Xtr, ytr, Xva, yva, Xte, yte = t[tr][feats], t[tr][TARGET], t[va][feats], t[va][TARGET], t[te][feats], t[te][TARGET]
    dates_te = t[te]["date"]
    winter_te = dates_te.dt.month.isin([10, 11, 12, 1, 2]).values
    print(f"Rows: train {tr.sum()}, validation {va.sum()}, test {te.sum()}  |  {len(feats)} features")

    rows, test_pred = [], {"Tomorrow = today": Xte["pm25_today"].values}
    row = {"model": BASE}
    for part, Xp, yp in [("train", Xtr, ytr), ("val", Xva, yva), ("test", Xte, yte)]:
        row.update({f"{k}_{part}": v for k, v in metrics(yp.values, Xp["pm25_today"].values).items()})
    row["rmse_test_winter"] = metrics(yte.values[winter_te], Xte["pm25_today"].values[winter_te])["rmse"]
    row.update({"train_time_s": 0.0, "infer_us_per_row": 0.0, "size_kb": 0.0})
    rows.append(row)

    best_params, fitted_train, fitted_final = {}, {}, {}
    MODELS.mkdir(parents=True, exist_ok=True)
    cv = TimeSeriesSplit(n_splits=4)
    for name, (est, grid) in candidates().items():
        print(f"\nTuning {name} ...")
        gs = GridSearchCV(est, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
        gs.fit(Xtr, ytr)
        best_params[name] = gs.best_params_
        print(f"  best settings: {gs.best_params_}  (cross-validation RMSE {-gs.best_score_:.1f})")
        fitted_train[name] = gs.best_estimator_  # fitted on train only

        row = {"model": name}
        for part, Xp, yp in [("train", Xtr, ytr), ("val", Xva, yva)]:
            part_pred = np.maximum(gs.best_estimator_.predict(Xp), 0)
            row.update({f"{k}_{part}": v for k, v in metrics(yp.values, part_pred).items()})

        final = clone(est).set_params(**gs.best_params_)
        t0 = time.perf_counter()
        final.fit(t[trva][feats], t[trva][TARGET])  # refit on train + validation
        train_time = time.perf_counter() - t0
        pred = np.maximum(final.predict(Xte), 0)
        row.update({f"{k}_test": v for k, v in metrics(yte.values, pred).items()})
        row["rmse_test_winter"] = metrics(yte.values[winter_te], pred[winter_te])["rmse"]
        path = MODELS / f"{name}.joblib"
        joblib.dump(final, path)
        row.update({"train_time_s": train_time, "infer_us_per_row": inference_us_per_row(final, Xte),
                    "size_kb": os.path.getsize(path) / 1024})
        rows.append(row)
        test_pred[name] = pred
        fitted_final[name] = final
        print(f"  validation RMSE {row['rmse_val']:.1f}  |  test RMSE {row['rmse_test']:.1f}")

    res = pd.DataFrame(rows).set_index("model")
    OUT.mkdir(exist_ok=True)
    res.round(4).to_csv(OUT / "results_table.csv")
    (OUT / "best_params.json").write_text(json.dumps(best_params, indent=2, default=str))
    ml = res.drop(index=BASE)
    best = ml["rmse_val"].idxmin()  # chosen on validation, not on test
    joblib.dump(fitted_final[best], MODELS / "best_model.joblib")
    pd.set_option("display.width", 220)
    print(f"\nBest model by validation error: {best}\n")
    print(res[["rmse_train", "rmse_val", "rmse_test", "rmse_test_winter", "mae_test", "r2_test",
               "category_acc_test", "train_time_s", "infer_us_per_row", "size_kb"]].round(2).to_string())

    names = list(res.index)
    labels = ["Baseline"] + names[1:]

    # 6. Train vs validation vs test error
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(names))
    ax.bar(x - 0.27, res["rmse_train"], 0.27, color=GREY, label="Train")
    ax.bar(x, res["rmse_val"], 0.27, color=BLUE, label="Validation")
    ax.bar(x + 0.27, res["rmse_test"], 0.27, color=ORANGE, label="Test")
    ax.set_xticks(x, labels)
    ax.set_ylabel("RMSE (µg/m³)")
    ax.set_title("Train vs validation vs test error")
    ax.legend()
    plt.tight_layout(); plt.savefig(OUT / "6_error_train_val_test.png"); plt.close()

    # 7. Test period: actual vs predicted
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(dates_te, yte.values, color="black", lw=1.2, label="Actual")
    ax.plot(dates_te, test_pred["Tomorrow = today"], color=GREY, lw=0.9, ls=":", label="Tomorrow = today")
    ax.plot(dates_te, test_pred[best], color=ORANGE, lw=1.2, label=best)
    ax.set_ylabel("Next-day PM2.5 (µg/m³)")
    ax.set_title("Test period (2024-25): actual vs predicted")
    ax.legend()
    plt.tight_layout(); plt.savefig(OUT / "7_test_predictions.png"); plt.close()

    # 8. Overfitting check (fixed representative settings to illustrate bias-variance trend)
    depths = list(range(1, 21))
    tr_e, va_e = [], []
    for d in depths:
        m = RandomForestRegressor(n_estimators=100, max_depth=d, min_samples_leaf=3, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
        tr_e.append(np.sqrt(mean_squared_error(ytr, np.maximum(m.predict(Xtr), 0))))
        va_e.append(np.sqrt(mean_squared_error(yva, np.maximum(m.predict(Xva), 0))))
    xg = XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                      random_state=SEED, n_jobs=-1, tree_method="hist", eval_metric="rmse")
    xg.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xva, yva)], verbose=False)
    ev = xg.evals_result()
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.7))
    axs[0].plot(depths, tr_e, color=GREY, label="Train")
    axs[0].plot(depths, va_e, color=BLUE, label="Validation")
    axs[0].set_xlabel("Random Forest: tree depth")
    axs[0].set_ylabel("RMSE (µg/m³)")
    axs[0].set_title("Deeper trees: train error falls, validation error stops")
    axs[0].legend()
    axs[1].plot(ev["validation_0"]["rmse"], color=GREY, label="Train")
    axs[1].plot(ev["validation_1"]["rmse"], color=BLUE, label="Validation")
    axs[1].set_xlabel("XGBoost: boosting rounds")
    axs[1].set_ylabel("RMSE (µg/m³)")
    axs[1].set_title("XGBoost training curve")
    axs[1].legend()
    plt.tight_layout(); plt.savefig(OUT / "8_overfitting_check.png"); plt.close()

    # 9. Accuracy vs complexity
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    base_rmse = res.loc[BASE, "rmse_test"]
    for ax, col, label in [(axs[0], "infer_us_per_row", "Inference time (µs per row)"),
                           (axs[1], "size_kb", "Model size (KB)")]:
        ax.scatter(ml[col], ml["rmse_test"], s=70, color=BLUE)
        for n_, r_ in ml.iterrows():
            ax.annotate(n_, (r_[col], r_["rmse_test"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax.axhline(base_rmse, color=GREY, ls=":", label="Baseline")
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(label)
        ax.set_ylabel("Test RMSE (µg/m³)")
        ax.legend()
    fig.suptitle("Accuracy vs complexity")
    plt.tight_layout(); plt.savefig(OUT / "9_accuracy_vs_complexity.png"); plt.close()

    # 10. Feature importance (best model, validation set, model fitted on train only)
    pi = permutation_importance(fitted_train[best], Xva, yva, n_repeats=10, random_state=SEED,
                                scoring="neg_root_mean_squared_error", n_jobs=1)
    imp = pd.Series(pi.importances_mean, index=feats).sort_values(ascending=False).head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.index, imp.values, color=BLUE)
    ax.set_xlabel("Increase in RMSE when the feature is shuffled")
    ax.set_title(f"Most important features ({best})")
    plt.tight_layout(); plt.savefig(OUT / "10_feature_importance.png"); plt.close()
    print("\nMost important features:")
    print(imp[::-1].round(2).head(8).to_string())
    print("\nDone. Graphs 6 to 10 and results_table.csv are in outputs/, models in outputs/models/.")


if __name__ == "__main__":
    main()