import mlflow
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .config import project_path


def compare_trackers(cfg):
    df = pd.read_csv(project_path(cfg, cfg["paths"]["runs"], "metrics", "mot_per_sequence.csv"))
    rng = np.random.default_rng(cfg["seed"])
    n_boot = cfg["stats"]["bootstrap_samples"]
    alpha = cfg["stats"]["alpha"]
    trackers = sorted(df["tracker"].unique())
    rows = []
    for metric in cfg["evaluation"]["metrics"]:
        pivot = df.pivot_table(index="sequence", columns="tracker", values=metric)
        for i, first in enumerate(trackers):
            for second in trackers[i + 1:]:
                pair = pivot[[first, second]].dropna()
                diff = (pair[first] - pair[second]).to_numpy()
                if len(diff) < 2 or not np.any(diff != 0):
                    continue
                boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
                lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
                rows.append({
                    "metric": metric,
                    "tracker_a": first,
                    "tracker_b": second,
                    "mean_diff": float(diff.mean()),
                    "ci_lo": float(lo),
                    "ci_hi": float(hi),
                    "p_wilcoxon": float(wilcoxon(diff).pvalue),
                    "n_sequences": int(len(diff)),
                })
    result = pd.DataFrame(rows, columns=["metric", "tracker_a", "tracker_b", "mean_diff", "ci_lo", "ci_hi", "p_wilcoxon", "n_sequences"])
    out_dir = project_path(cfg, cfg["paths"]["runs"], "metrics")
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "stats.csv", index=False)
    mlflow.set_tracking_uri(str(project_path(cfg, cfg["mlflow"]["tracking_uri"])))
    mlflow.set_experiment("evaluation")
    with mlflow.start_run(run_name="stats"):
        mlflow.log_artifact(str(out_dir / "stats.csv"))
    return {"pairs": len(result)}