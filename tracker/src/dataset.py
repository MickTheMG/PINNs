from pathlib import Path
import random

import cv2
import yaml

import logging

from .config import ConfigError, project_path
from .pipeline import limit_sequences


def list_sequences(cfg, apply_smoke=True):
    raw = project_path(cfg, cfg["dataset"]["raw_dir"])
    seqs = sorted(
        p.name for p in raw.iterdir()
        if p.is_dir() and (p / "images").is_dir() and (p / "labels_ftid").is_dir()
    )
    if not seqs:
        raise ConfigError(f"В {raw} не найдено последовательностей с images/ и labels_ftid/")
    return limit_sequences(cfg, seqs) if apply_smoke else seqs


def prepare_dataset(cfg):
    gt_stats = reconstruct_gt(cfg)
    pairs, info = build_manifests(cfg, gt_stats)
    split = make_split(cfg)
    data_yaml = build_yolo_dataset(cfg, pairs, split)
    return {
        "sequences": list(pairs),
        "split": {part: len(ids) for part, ids in split.items()},
        "data_yaml": str(data_yaml),
    }


def reconstruct_gt(cfg):
    raw = project_path(cfg, cfg["dataset"]["raw_dir"])
    out_dir = project_path(cfg, cfg["paths"]["gt_mot"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for sid in list_sequences(cfg, apply_smoke=False):
        images = sorted((raw / sid / "images").glob("*.jpg"))
        height, width = cv2.imread(str(images[0])).shape[:2]
        rows, track_ids, id_map = [], set(), {}
        for label_file in sorted((raw / sid / "labels_ftid").glob("*.txt")):
            frame = int(label_file.stem.rsplit("_frame_", 1)[1].split("_")[0]) + 1
            for line in label_file.read_text().splitlines():
                parts = line.split()
                key = parts[0]
                if key not in id_map:
                    id_map[key] = len(id_map) + 1
                track_id = id_map[key]
                xc, yc, bw, bh = (float(v) for v in parts[2:6])
                track_ids.add(track_id)
                left = (xc - bw / 2) * width
                top = (yc - bh / 2) * height
                rows.append((frame, track_id, left, top, bw * width, bh * height))
        rows.sort()
        with (out_dir / f"{sid}.txt").open("w", encoding="utf-8") as fh:
            for frame, track_id, left, top, bb_w, bb_h in rows:
                fh.write(f"{frame},{track_id},{left:.2f},{top:.2f},{bb_w:.2f},{bb_h:.2f},1,1,1\n")
        stats[sid] = {
            "n_frames": len(images),
            "width": width,
            "height": height,
            "n_tracks": len(track_ids),
            "n_detections": len(rows),
        }
    return stats


def build_manifests(cfg, gt_stats):
    raw = project_path(cfg, cfg["dataset"]["raw_dir"])
    video_dir = project_path(cfg, cfg["dataset"]["video_dir"])
    pairs, info = {}, {}
    for sid in list_sequences(cfg, apply_smoke=False):
        video = _find_video(video_dir, sid)
        fps, video_fps = None, None
        if video is not None:
            cap = cv2.VideoCapture(str(video))
            video_fps = cap.get(cv2.CAP_PROP_FPS) or None
            video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if video_fps and video_frames:
                fps = video_fps * gt_stats[sid]["n_frames"] / video_frames
        pairs[sid] = {
            "images": str(raw / sid / "images"),
            "labels": str(raw / sid / "labels"),
            "labels_ftid": str(raw / sid / "labels_ftid"),
            "gt": str(project_path(cfg, cfg["paths"]["gt_mot"], f"{sid}.txt")),
            "video": str(video) if video else None,
        }
        info[sid] = dict(gt_stats[sid])
        info[sid]["fps"] = cfg["dataset"]["acquisition"]["fps"] or fps
        info[sid]["video_fps"] = video_fps
    _dump(project_path(cfg, cfg["paths"]["manifest_pairs"]), pairs)
    _dump(project_path(cfg, cfg["paths"]["dataset_info"]), info)
    return pairs, info


def make_split(cfg):
    seqs = list_sequences(cfg, apply_smoke=False)
    rng = random.Random(cfg["seed"])
    rng.shuffle(seqs)
    n_train = round(len(seqs) * 0.6)
    n_val = round(len(seqs) * 0.2)
    split = {
        "train": sorted(seqs[:n_train]),
        "val": sorted(seqs[n_train:n_train + n_val]),
        "test": sorted(seqs[n_train + n_val:]),
    }
    _dump(project_path(cfg, cfg["paths"]["manifest_split"]), split)
    return split


def build_yolo_dataset(cfg, pairs, split):
    root = project_path(cfg, cfg["paths"]["yolo_dataset"])
    for part in ("train", "val"):
        for kind in ("images", "labels"):
            target_dir = root / kind / part
            target_dir.mkdir(parents=True, exist_ok=True)
            for sid in split[part]:
                pattern = "*.jpg" if kind == "images" else "*.txt"
                for src in sorted(Path(pairs[sid][kind]).glob(pattern)):
                    name = src.name if src.name.startswith(f"{sid}_") else f"{sid}_{src.name}"
                    dst = target_dir / name
                    if not dst.exists():
                        dst.symlink_to(src.resolve())
    data_yaml = root / "data.yaml"
    _dump(data_yaml, {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "sperm", 1: "cluster", 2: "small_or_pinhead"},
    })
    return data_yaml

def _find_video(video_dir, sid):
    candidate = video_dir / f"{sid}_30_60.mp4"
    return candidate if candidate.exists() else None


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False)