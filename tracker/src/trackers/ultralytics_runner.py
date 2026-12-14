import time
from pathlib import Path

import yaml
from ultralytics import YOLO
from ultralytics.utils import ROOT

from ..config import is_smoke, project_path
from .base import write_mot


def run_ultralytics(cfg, tracker_cfg, seq_ids, pairs, weights, device, out_dir):
    tracker_yaml = _prepare_tracker_yaml(cfg, tracker_cfg)
    model = YOLO(weights)
    max_frames = cfg["smoke"]["max_frames"] if is_smoke(cfg) else None
    result = {}
    for sid in seq_ids:
        source = _sorted_images(pairs[sid]["images"])
        if max_frames:
            source = source[:max_frames]      

        rows, id_map = [], {}
        started = time.time()
        stream = model.track(
            source=source,
            tracker=str(tracker_yaml),
            persist=True,
            stream=True,
            imgsz=cfg["detector"]["imgsz"],
            device=device,
            verbose=False,
        )
        for frame, res in enumerate(stream, start=1):
            if max_frames and frame > max_frames:
                break

            if frame % 50 == 0:
                print(f"{sid} | {tracker_cfg['name']} | кадр {frame}/{len(source)} | {frame / (time.time() - started):.1f} fps")
                
            if res.boxes is None or res.boxes.id is None:
                continue
            ids = res.boxes.id.int().tolist()
            boxes = res.boxes.xyxy.tolist()
            confs = res.boxes.conf.tolist()
            for raw_id, box, conf in zip(ids, boxes, confs):
                if raw_id not in id_map:
                    id_map[raw_id] = len(id_map) + 1
                x1, y1, x2, y2 = box
                rows.append((frame, id_map[raw_id], x1, y1, x2 - x1, y2 - y1, conf))
        write_mot(out_dir / f"{sid}.txt", rows)
        result[sid] = {
            "n_tracks": len(id_map),
            "n_detections": len(rows),
            "elapsed_sec": round(time.time() - started, 3),
        }
    return result


def _prepare_tracker_yaml(cfg, tracker_cfg):
    params = dict(tracker_cfg.get("params", {}))
    builtin = Path(ROOT) / "cfg" / "trackers" / params.pop("tracker")
    conf = yaml.safe_load(builtin.read_text(encoding="utf-8"))
    conf.update(params)
    out = project_path(cfg, cfg["paths"]["runs"], "trackers", f"{tracker_cfg['name']}.yaml")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(conf, sort_keys=False), encoding="utf-8")
    return out


def _sorted_images(images_dir):
    files = Path(images_dir).glob("*.jpg")
    return [str(p) for p in sorted(files, key=lambda p: int(p.stem.rsplit("_frame_", 1)[1]))]