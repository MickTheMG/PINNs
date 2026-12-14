import logging

import mlflow
import yaml

from ..config import project_path, resolve_device
from ..pipeline import limit_sequences


def run_trackers(cfg):
    from .external_runner import run_external
    from .ultralytics_runner import run_ultralytics

    runners = {"ultralytics": run_ultralytics, "external": run_external}
    detector = yaml.safe_load(project_path(cfg, cfg["detector"]["manifest"]).read_text(encoding="utf-8"))
    split = yaml.safe_load(project_path(cfg, cfg["paths"]["manifest_split"]).read_text(encoding="utf-8"))
    pairs = yaml.safe_load(project_path(cfg, cfg["paths"]["manifest_pairs"]).read_text(encoding="utf-8"))
    seq_ids = limit_sequences(cfg, split[cfg["evaluation"]["split"]])
    device = resolve_device(cfg.get("device", "auto"))
    summary = {}
    for tracker_cfg in cfg["trackers"]:
        name = tracker_cfg["name"]
        out_dir = project_path(cfg, cfg["paths"]["runs"], "tracks", name)
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            result = runners[tracker_cfg["kind"]](cfg, tracker_cfg, seq_ids, pairs, detector["weights"], device, out_dir)
        except NotImplementedError as exc:
            logging.warning("Трекер '%s' пропущен: %s", name, exc)
            summary[name] = {"status": "skipped", "reason": str(exc)}
            continue
        _log_tracker_run(cfg, tracker_cfg, out_dir, result, detector)
        summary[name] = {"status": "done", "sequences": result}
    return summary


def write_mot(path, rows):
    rows.sort(key=lambda row: (row[0], row[1]))
    with open(path, "w", encoding="utf-8") as fh:
        for frame, track_id, left, top, width, height, conf in rows:
            fh.write(f"{frame},{track_id},{left:.2f},{top:.2f},{width:.2f},{height:.2f},{conf:.4f},-1,-1\n")


def _log_tracker_run(cfg, tracker_cfg, out_dir, result, detector):
    mlflow.set_tracking_uri(str(project_path(cfg, cfg["mlflow"]["tracking_uri"])))
    mlflow.set_experiment(f"{cfg['mlflow']['tracker_experiment_prefix']}_{tracker_cfg['name']}")
    with mlflow.start_run(run_name=cfg["evaluation"]["split"]):
        mlflow.log_params({
            "tracker": tracker_cfg["name"],
            "kind": tracker_cfg["kind"],
            "weights": detector["weights"],
            "split": cfg["evaluation"]["split"],
        })
        mlflow.log_metrics({
            "n_sequences": len(result),
            "n_tracks": sum(seq["n_tracks"] for seq in result.values()),
            "n_detections": sum(seq["n_detections"] for seq in result.values()),
            "elapsed_sec": round(sum(seq["elapsed_sec"] for seq in result.values()), 3),
        })
        for path in sorted(out_dir.glob("*.txt")):
            mlflow.log_artifact(str(path))