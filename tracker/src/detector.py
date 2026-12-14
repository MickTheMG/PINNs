from datetime import datetime, timezone

import mlflow
import yaml
from ultralytics import YOLO

from .config import is_smoke, project_path, resolve_device


def train_detector(cfg):
    device = resolve_device(cfg.get("device", "auto"))
    epochs = cfg["smoke"]["detector_epochs"] if is_smoke(cfg) else cfg["detector"]["epochs"]
    data_yaml = project_path(cfg, cfg["paths"]["yolo_dataset"], "data.yaml")
    model = YOLO(cfg["detector"]["model"])
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=cfg["detector"]["imgsz"],
        batch=cfg["detector"]["batch"],
        seed=cfg["seed"],
        device=device,
        project=str(project_path(cfg, cfg["paths"]["runs"], "detect")),
        name="train",
        **cfg["detector"].get("hyp", {}),
    )
    metrics = {_metric_name(k): float(v) for k, v in model.trainer.validator.metrics.results_dict.items()}
    weights = str(model.trainer.best)
    manifest = {
        "model": cfg["detector"]["model"],
        "epochs": epochs,
        "imgsz": cfg["detector"]["imgsz"],
        "batch": cfg["detector"]["batch"],
        "hyp": cfg["detector"].get("hyp", {}),
        "device": device,
        "seed": cfg["seed"],
        "smoke": is_smoke(cfg),
        "weights": weights,
        "metrics": metrics,
        "trained_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = project_path(cfg, cfg["detector"]["manifest"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(manifest, fh, allow_unicode=True, sort_keys=False)
    mlflow.set_tracking_uri(str(project_path(cfg, cfg["mlflow"]["tracking_uri"])))
    mlflow.set_experiment(cfg["mlflow"]["detector_experiment"])
    with mlflow.start_run(run_name=cfg["detector"]["model"].replace(".pt", "")):
        mlflow.log_params({
            "model": cfg["detector"]["model"],
            "epochs": epochs,
            "imgsz": cfg["detector"]["imgsz"],
            "batch": cfg["detector"]["batch"],
            "device": device,
            "seed": cfg["seed"],
            **cfg["detector"].get("hyp", {}),
        })
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(manifest_path))
        mlflow.log_artifact(cfg["_config_path"])
    return {"weights": weights, "metrics": metrics}


def _metric_name(key):
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in key)