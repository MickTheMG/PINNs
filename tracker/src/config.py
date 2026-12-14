from pathlib import Path

import yaml


class ConfigError(Exception):
    pass


def load_config(path):
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Конфиг не найден: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ConfigError(f"Конфиг пуст или не является словарём: {path}")
    _validate(cfg, path)
    cfg["_config_path"] = str(path.resolve())
    cfg["_project_root"] = str(path.resolve().parent.parent)
    return cfg


def _validate(cfg, path):
    required = ["seed", "paths", "dataset", "detector", "trackers", "evaluation", "mlflow"]
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ConfigError(f"В {path} отсутствуют секции: {', '.join(missing)}")
    if not cfg["trackers"]:
        raise ConfigError("Список trackers пуст")
    for tracker in cfg["trackers"]:
        for key in ("name", "kind"):
            if key not in tracker:
                raise ConfigError(f"У трекера без поля '{key}': {tracker}")
        if tracker["kind"] not in ("ultralytics", "external"):
            raise ConfigError(f"Неизвестный kind трекера '{tracker['name']}': {tracker['kind']}")


def project_path(cfg, *parts):
    return Path(cfg["_project_root"], *parts)


def resolve_device(requested):
    if requested != "auto":
        return requested
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def is_smoke(cfg):
    return bool(cfg.get("smoke", {}).get("enabled", False))

def frame_limit(cfg):
    if not is_smoke(cfg):
        return None
    return int(cfg["smoke"]["max_frames"])