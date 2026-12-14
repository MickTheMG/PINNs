import mlflow
import numpy as np
import pandas as pd
import yaml
from scipy.stats import wasserstein_distance

from .config import project_path, frame_limit
from .pipeline import limit_sequences


def analyze_kinematics(cfg):
    split = yaml.safe_load(project_path(cfg, cfg["paths"]["manifest_split"]).read_text(encoding="utf-8"))
    info = yaml.safe_load(project_path(cfg, cfg["paths"]["dataset_info"]).read_text(encoding="utf-8"))
    seq_ids = limit_sequences(cfg, split[cfg["evaluation"]["split"]])
    gt_root = project_path(cfg, cfg["paths"]["gt_mot"])
    tracks_root = project_path(cfg, cfg["paths"]["runs"], "tracks")
    rows = []

    limit = frame_limit(cfg)
    for sid in seq_ids:
        fps = info[sid]["fps"] or 50
        
        gt_table = _metric_table(_load_tracks(gt_root / f"{sid}.txt", limit), fps)

        for tracker_cfg in cfg["trackers"]:
            track_file = tracks_root / tracker_cfg["name"] / f"{sid}.txt"
            if not track_file.exists():
                continue

            pred_table = _metric_table(_load_tracks(track_file, limit), fps)   

            for metric in cfg["kinematics"]["metrics"]:
                if len(gt_table[metric]) and len(pred_table[metric]):
                    rows.append({
                        "tracker": tracker_cfg["name"],
                        "sequence": sid,
                        "metric": metric,
                        "wasserstein": float(wasserstein_distance(gt_table[metric], pred_table[metric])),
                    })
    df = pd.DataFrame(rows, columns=["tracker", "sequence", "metric", "wasserstein"])
    out_dir = project_path(cfg, cfg["paths"]["runs"], "metrics")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "kinematics.csv", index=False)
    mlflow.set_tracking_uri(str(project_path(cfg, cfg["mlflow"]["tracking_uri"])))
    for tracker, group in df.groupby("tracker"):
        mlflow.set_experiment(f"{cfg['mlflow']['tracker_experiment_prefix']}_{tracker}")
        with mlflow.start_run(run_name="kinematics"):
            means = group.groupby("metric")["wasserstein"].mean()
            mlflow.log_metrics({f"wasserstein_{name}": float(value) for name, value in means.items()})
    return {"rows": len(df)}


def _load_tracks(path, limit):
    tracks = {}
    for line in open(path, encoding="utf-8"):
        parts = line.strip().split(",")
        frame = int(parts[0])
        if limit is not None and frame > limit:
            continue
        left, top, width, height = (float(v) for v in parts[2:6])
        tracks.setdefault(int(parts[1]), []).append((frame, left + width / 2, top + height / 2))
    for points in tracks.values():
        points.sort()
    return tracks


def _metric_table(tracks, fps):
    table = {metric: [] for metric in ("VCL", "VSL", "VAP", "LIN", "ALH", "BCF")}
    for points in tracks.values():
        values = casa_metrics(points, fps)
        if values:
            for metric, value in values.items():
                table[metric].append(value)
    return {metric: np.array(values) for metric, values in table.items()}


def casa_metrics(points, fps):
    pts = np.array([[x, y] for _, x, y in points], dtype=float)
    if len(pts) < 5:
        return None
    duration = (points[-1][0] - points[0][0]) / fps
    if duration <= 0:
        return None
    vcl = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() / duration
    vsl = np.linalg.norm(pts[-1] - pts[0]) / duration
    smooth = _moving_average(pts, 5)
    vap = np.linalg.norm(np.diff(smooth, axis=0), axis=1).sum() / duration
    tangent = np.gradient(smooth, axis=0)
    tangent /= np.where(np.linalg.norm(tangent, axis=1, keepdims=True) == 0, 1, np.linalg.norm(tangent, axis=1, keepdims=True))
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    lateral = ((pts - smooth) * normal).sum(axis=1)
    return {
        "VCL": float(vcl),
        "VSL": float(vsl),
        "VAP": float(vap),
        "LIN": float(vsl / vcl) if vcl > 0 else 0.0,
        "ALH": float(np.abs(lateral).mean()),
        "BCF": float(np.sum(lateral[1:] * lateral[:-1] < 0) / duration),
    }


def _moving_average(pts, window):
    kernel = np.ones(window) / window
    return np.stack([np.convolve(pts[:, axis], kernel, mode="same") for axis in range(2)], axis=1)