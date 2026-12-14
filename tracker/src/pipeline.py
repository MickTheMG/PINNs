import json
import logging
import time
from datetime import datetime, timezone

from .config import is_smoke, project_path


def setup_logging(cfg):
    log_dir = project_path(cfg, cfg["paths"]["runs"], "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def run_stage(name, cfg, func, force=False):
    marker = project_path(cfg, cfg["paths"]["runs"], "stages", f"{name}.json")
    if marker.exists() and not force:
        logging.info("Стадия '%s' уже выполнена, пропуск (force=False)", name)
        return json.loads(marker.read_text(encoding="utf-8"))
    logging.info("Стадия '%s': запуск", name)
    started = time.time()
    result = func(cfg) or {}
    elapsed = time.time() - started
    payload = {
        "stage": name,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(elapsed, 3),
        "smoke": is_smoke(cfg),
        "result": result,
    }
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("Стадия '%s': готово за %.1f с", name, elapsed)
    return payload


def limit_sequences(cfg, seq_ids):
    if is_smoke(cfg):
        return seq_ids[: cfg["smoke"]["max_sequences"]]
    return seq_ids