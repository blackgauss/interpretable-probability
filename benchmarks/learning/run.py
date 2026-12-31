"""Apply a fixed training configuration to each shared split."""

import json
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn import metrics as M

from datasets import cache, large, small


def baselines(reg, seed, n):
    import catboost as cat
    import xgboost as xgb
    from sklearn import dummy, ensemble, linear_model, tree
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def model(package, stem):
        return getattr(package, stem + ("Regressor" if reg else "Classifier"))

    return {
        "Constant": model(dummy, "Dummy")(),
        "Linear": make_pipeline(
            StandardScaler(),
            linear_model.Ridge()
            if reg
            else linear_model.LogisticRegression(max_iter=1000),
        ),
        "CART": model(tree, "DecisionTree")(
            max_depth=5, min_samples_leaf=12, random_state=seed
        ),
        "Forest": model(ensemble, "RandomForest")(
            n_estimators=n, n_jobs=1, random_state=seed
        ),
        "XGBoost": model(xgb, "XGB")(n_estimators=n, n_jobs=1, random_state=seed),
        "CatBoost": model(cat, "CatBoost")(
            iterations=n,
            thread_count=1,
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
        ),
    }


def fit_native(path, reg, seed, trees):
    cli = "../../target/release/iprob-tabular"
    model = path / f"model{trees}.json"
    model.unlink(missing_ok=True)

    def run(*args):
        def cpu():
            usage = resource.getrusage(resource.RUSAGE_CHILDREN)
            return usage.ru_utime + usage.ru_stime

        start = time.monotonic()
        before = cpu()
        result = subprocess.run(
            ["/usr/bin/time", "-o", path / "rss.txt", "-f", "%M", cli, *args],
            check=True,
            capture_output=True,
            text=True,
        )
        return (
            result.stdout,
            time.monotonic() - start,
            cpu() - before,
            int((path / "rss.txt").read_text()),
        )

    try:
        _, fit, cpu, rss = run(
            "fit",
            path / "train.csv",
            "target",
            model,
            "--trees",
            str(trees),
            "--depth",
            "5",
            "--min-leaf",
            "12",
            "--seed",
            str(seed),
            *(["--regression"] if reg else []),
        )
        data, predict, _, _ = run("predict", model, path / "test.csv")
    except subprocess.CalledProcessError as e:
        print(e.stderr)
        raise
    obj = json.loads(data)
    if not reg:
        assert list(map(int, obj["classes"])) == list(range(len(obj["classes"])))
    return (
        np.array(obj["predictions"], float),
        fit,
        predict,
        {"cpu_s": cpu, "fit_kib": rss, "model_bytes": model.stat().st_size},
    )


def score(t, p, reg):
    p = np.asarray(p, dtype=np.float64)
    if reg:
        return {
            "rmse": M.root_mean_squared_error(t, p.ravel()),
            "mae": M.mean_absolute_error(t, p.ravel()),
        }
    assert np.allclose(p.sum(1), 1)
    y = np.eye(p.shape[1])[t]
    auc = (
        M.roc_auc_score(t, p[:, 1])
        if p.shape[1] == 2
        else M.roc_auc_score(t, p, multi_class="ovr")
    )
    confidence = p.max(1)
    hit = p.argmax(1) == t
    bins = np.minimum(9, (10 * confidence).astype(int))
    ece = np.abs(np.bincount(bins, weights=confidence - hit)).sum() / len(t)
    return {
        "accuracy": hit.mean(),
        "auc": auc,
        "brier": ((p - y) ** 2).sum(1).mean() / 2,
        "logloss": M.log_loss(t, p / p.sum(axis=1, keepdims=True)),
        "ece": ece,
    }


def benchmark(native, subset):
    results = []
    for k in subset:
        reg = k == "Housing"
        for f in range(5 if k in small else 2):
            seed = 71 + f
            path = cache / f"{k}{f}"
            n = 300 if k in small else 40
            t = np.loadtxt(path / "truth.txt", dtype=float if reg else int)
            if not native:
                train = pd.read_csv(path / "train.csv")
                y = train.pop("target").to_numpy()
                x = train.to_numpy(float)
                u = pd.read_csv(path / "test.csv").to_numpy(float)
            models = {f"Native{native}": native} if native else baselines(reg, seed, n)
            for name, model in models.items():
                extra = {}
                if native:
                    p, fit, predict, extra = fit_native(path, reg, seed, native)
                else:
                    start = time.monotonic()
                    model.fit(x, y)
                    fit = time.monotonic() - start
                    start = time.monotonic()
                    p = model.predict(u) if reg else model.predict_proba(u)
                    predict = time.monotonic() - start
                results.append(
                    dict(
                        task=k,
                        fold=f,
                        model=name,
                        fit_s=fit,
                        predict_s=predict,
                        **extra,
                        **score(t, p, reg),
                    )
                )
                print(k, f, name, round(fit, 2), flush=True)
                pd.DataFrame(results).to_csv(
                    cache / f"run{native}.csv", index=False, float_format="%.8g"
                )


if __name__ == "__main__":
    benchmark(int(sys.argv[1]), sys.argv[2:] or small + large)
