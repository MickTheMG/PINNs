import configparser

import mlflow
import pandas as pd
import yaml

import numpy as np

from .config import project_path, frame_limit
from .pipeline import limit_sequences


def evaluate_tracks(cfg):
    split = yaml.safe_load(project_path(cfg, cfg["paths"]["manifest_split"]).read_text(encoding="utf-8"))
    info = yaml.safe_load(project_path(cfg, cfg["paths"]["dataset_info"]).read_text(encoding="utf-8"))
    seq_ids = limit_sequences(cfg, split[cfg["evaluation"]["split"]])
    trackers = _available_trackers(cfg, seq_ids)
    root = project_path(cfg, cfg["paths"]["runs"], "trackeval")
    _prepare_tree(cfg, root, seq_ids, trackers, info)

    for name, alias in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, name):
            setattr(np, name, alias)
    import trackeval

    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config["DISPLAY_LESS_PROGRESS"] = True
    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update({
        "GT_FOLDER": str(root / "gt"),
        "TRACKERS_FOLDER": str(root / "trackers"),
        "TRACKERS_TO_EVAL": trackers,
        "CLASSES_TO_EVAL": ["pedestrian"],
        "BENCHMARK": "visem",
        "SPLIT_TO_EVAL": cfg["evaluation"]["split"],
        "PRINT_CONFIG": False,
    })
    evaluator = trackeval.Evaluator(eval_config)
    dataset = [trackeval.datasets.MotChallenge2DBox(dataset_config)]
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    output, _ = evaluator.evaluate(dataset, metrics)

    rows = []
    for tracker, seq_res in output["MotChallenge2DBox"].items():
        for seq_name, cls_res in seq_res.items():
            res = cls_res["pedestrian"] if "pedestrian" in cls_res else cls_res
            rows.append({
                "tracker": tracker,
                "sequence": seq_name,
                "HOTA": float(np.mean(res["HOTA"]["HOTA"])),
                "DetA": float(np.mean(res["HOTA"]["DetA"])),
                "AssA": float(np.mean(res["HOTA"]["AssA"])),
                "IDF1": float(res["Identity"]["IDF1"]),
                "MOTA": float(res["CLEAR"]["MOTA"]),
                "IDSW": float(res["CLEAR"]["IDSW"]),
            })
    df = pd.DataFrame(rows)
    out_dir = project_path(cfg, cfg["paths"]["runs"], "metrics")
    out_dir.mkdir(parents=True, exist_ok=True)
    df[df["sequence"] != "COMBINED_SEQ"].to_csv(out_dir / "mot_per_sequence.csv", index=False)
    combined = df[df["sequence"] == "COMBINED_SEQ"].drop(columns="sequence")
    combined.to_csv(out_dir / "mot_combined.csv", index=False)
    _log_metrics(cfg, combined)
    return {"trackers": trackers, "combined": combined.to_dict("records")}


def _available_trackers(cfg, seq_ids):
    tracks_dir = project_path(cfg, cfg["paths"]["runs"], "tracks")
    ready = []
    for tracker_cfg in cfg["trackers"]:
        name = tracker_cfg["name"]
        if all((tracks_dir / name / f"{sid}.txt").exists() for sid in seq_ids):
            ready.append(name)
    return ready


def _prepare_tree(cfg, root, seq_ids, trackers, info):
    bench = f"visem-{cfg['evaluation']['split']}"
    gt_root = project_path(cfg, cfg["paths"]["gt_mot"])
    tracks_root = project_path(cfg, cfg["paths"]["runs"], "tracks")

    limit = frame_limit(cfg)

    for sid in seq_ids:
        seq_dir = root / "gt" / bench / sid
        (seq_dir / "gt").mkdir(parents=True, exist_ok=True)
        _place_gt(gt_root / f"{sid}.txt", seq_dir / "gt" / "gt.txt", limit)
        seq_len = info[sid]["n_frames"] if limit is None else min(info[sid]["n_frames"], limit)
        parser = configparser.ConfigParser()
        parser["Sequence"] = {
            "name": sid,
            "imDir": "img1",
            "frameRate": str(info[sid]["fps"] or 50),
            "seqLength": str(seq_len),
            "imWidth": str(info[sid]["width"]),
            "imHeight": str(info[sid]["height"]),
            "imExt": ".jpg",
        }
        with open(seq_dir / "seqinfo.ini", "w", encoding="utf-8") as fh:
            parser.write(fh)

    seqmaps_dir = root / "gt" / "seqmaps"
    seqmaps_dir.mkdir(parents=True, exist_ok=True)
    with open(seqmaps_dir / f"{bench}.txt", "w", encoding="utf-8") as fh:
        fh.write("name\n")
        for sid in seq_ids:
            fh.write(f"{sid}\n")

    for tracker in trackers:
        tracker_dir = root / "trackers" / bench / tracker / "data"
        tracker_dir.mkdir(parents=True, exist_ok=True)
        for sid in seq_ids:
            _link(tracks_root / tracker / f"{sid}.txt", tracker_dir / f"{sid}.txt")


def _link(src, dst):
    if not dst.exists():
        dst.symlink_to(src.resolve())


def _log_metrics(cfg, combined):
    mlflow.set_tracking_uri(str(project_path(cfg, cfg["mlflow"]["tracking_uri"])))
    for _, row in combined.iterrows():
        mlflow.set_experiment(f"{cfg['mlflow']['tracker_experiment_prefix']}_{row['tracker']}")
        with mlflow.start_run(run_name="trackeval"):
            mlflow.log_metrics({m: float(row[m]) for m in cfg["evaluation"]["metrics"]})


def _place_gt(src, dst, limit):
    if dst.is_symlink() or dst.exists():
        dst.unlink()

    if limit is None:
        dst.symlink_to(src.resolve())
        return

    kept = [line for line in src.read_text(encoding="utf-8").splitlines()
            if int(line.split(",", 1)[0]) <= limit
    ]

    dst.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
