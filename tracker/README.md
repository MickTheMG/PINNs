# VISEM MOT Benchmark

A reproducible multiple-object tracking benchmark for spermatozoa on the [VISEM-Tracking](https://doi.org/10.1038/s41597-023-02173-4) dataset. The pipeline trains a YOLO detector, runs ByteTrack and BoT-SORT on the same frames and the same weights, then writes tracking metrics, kinematic distances, and a paired statistical comparison. Each launch is one named experiment with its own artifacts and an MLflow record.

The dataset defines three object classes. The detector is trained on all three, and the tracking ground truth contains the same boxes.

| Class | Name | What the box encloses |
|---|---|---|
| 0 | sperm | One spermatozoon with a normal head. Most of the boxes. |
| 1 | cluster | Several spermatozoa stuck together and annotated as a single box. |
| 2 | small_or_pinhead | A spermatozoon with an abnormally small dark head. |

Speeds and amplitudes are in pixels. `dataset.acquisition.um_per_px` is left unset, so the pipeline never converts to micrometres.

## What a run measures

TrackEval reports HOTA, DetA, AssA, IDF1, MOTA, and IDSW.

Kinematics follow the CASA definitions: VCL, VSL, VAP, LIN, ALH, and BCF. Each predicted distribution is compared with ground truth by the 1-D Wasserstein distance. VCL, VSL, and VAP are pixels per second, ALH is pixels, BCF is crossings per second, and LIN is dimensionless.

Differences between trackers are tested per metric with a video-level bootstrap of 10 000 resamples and a paired Wilcoxon test.

## Layout

```
tracker/
├── main.ipynb                 # entry point: build the config and run the stages
├── configs/
│   └── experiment.yaml        # rewritten by the notebook on every launch
├── src/
│   ├── config.py              # load, validate, device, smoke frame limit
│   ├── pipeline.py            # stage runner and resume markers
│   ├── dataset.py             # MOT ground truth, split, YOLO dataset
│   ├── detector.py            # YOLO training and the weight manifest
│   ├── trackers/
│   │   ├── base.py
│   │   ├── ultralytics_runner.py   # ByteTrack and BoT-SORT
│   │   └── external_runner.py      # unused stub for trackers outside Ultralytics
│   ├── evaluation.py          # TrackEval
│   ├── kinematics.py          # CASA and Wasserstein distance
│   └── stats.py               # bootstrap and Wilcoxon
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
└── README.md
```

`data/`, `models/`, `visem_yolo/`, `runs/`, and `mlruns/` are created locally and are listed in `.gitignore`. `configs/experiment.yaml` is generated. The copy stored in git is only the last local snapshot. The notebook overwrites it at the start of a launch, so edit the notebook config, not that file.

## Data

Download VISEM-Tracking from Zenodo: [https://zenodo.org/records/7293726](https://zenodo.org/records/7293726). The dataset license is CC BY 4.0. Unpack the archive so `data/VISEM-Tracking/` keeps the original layout. The pipeline reads two trees. The clinical CSV files next to them, including `semen_analysis_data_Train.csv`, are not used.

1. Frames and labels live in `data/VISEM-Tracking/VISEM_Tracking_Train_v4/Train/<seq_id>/`. The 20 sequence ids are 11, 12, 13, 14, 15, 19, 21, 22, 23, 24, 29, 30, 35, 36, 38, 47, 52, 54, 60, and 82. Each sequence has `images/` (`<seq>_frame_<N>.jpg`), `labels/` (YOLO boxes), and `labels_ftid/` (the same boxes plus a track id). Ground truth is rebuilt from `labels_ftid/`.
2. Video lives in `data/VISEM-Tracking/visem-extracted-30s-selected-20-videos-excluding-first-30s/visem-extracted-30s-selected-20-videos-excluding-first-30s/`. The extra nested folder is part of the archive. The annotated window of each sequence is `<seq_id>_30_60.mp4`, the segment from 30 to 60 seconds. When `dataset.acquisition.fps` is null, the frame rate for the kinematic metrics is taken from this file.

A detection label line is `class_id x_center y_center width height`, with normalized coordinates. A `labels_ftid` line is `track_id class_id x_center y_center width height`.

## Requirements

The GPU machine needs Docker 24+ and the NVIDIA Container Toolkit. The image is `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`, so the host driver must support CUDA 12.4. A checkout without Docker needs Python 3.10+ and `requirements.txt`. TrackEval is installed from GitHub, which is why the image installs `git`.

```bash
docker compose build
```

The notebook sets `MLFLOW_ALLOW_FILE_STORE=true` before the stages. MLflow needs that variable to use the directory `mlruns/`.

## Run

`main.ipynb` is the only entry point. Locally, open it in Jupyter and run every cell. In Docker, `nbconvert` executes the same notebook and writes the executed copy to `runs/main_executed.ipynb`. The cell outputs of a Docker launch are in that copy. They are not written back into `main.ipynb`.

The config cells read the environment, print `SMOKE`, `SPLIT`, `FORCE`, and `EXP_NAME`, and write `configs/experiment.yaml`.

| Variable | Default | Effect |
|---|---|---|
| `SMOKE` | `1` | `1` trains for 2 epochs and scores 2 sequences, 200 frames each. `0` trains for 100 epochs and scores every sequence of the chosen split at full length. |
| `SPLIT` | `val` | `val` while tuning. `test` once, for the final numbers. |
| `FORCE` | `0` | `1` ignores stage markers and recomputes the experiment. |
| `EXP_NAME` | a new name | Set this only to resume a folder that already exists under `runs/`. |

Smoke mode still builds ground truth and the YOLO dataset for all 20 sequences, and the 2-epoch fit uses the full train split. The 200-frame window applies to tracking, to the TrackEval copy of the ground truth, and to the kinematic comparison. Files in `gt_mot/` stay complete.

Smoke test:

```bash
docker compose run --rm benchmark
```

Full run:

```bash
docker compose run --rm -e SMOKE=0 -e SPLIT=test benchmark
```

Recompute every stage of an existing experiment:

```bash
docker compose run --rm -e EXP_NAME=2026-12-14-yolov8n-detector-01 -e FORCE=1 -e SMOKE=0 -e SPLIT=test benchmark
```

On the GPU machine, run the smoke test first. The training log must show `device=cuda`. This configuration used about 4.3 GB of GPU memory at batch 16, image size 640, and `yolov8n`. An 8 GB GPU has margin. If the smoke test runs out of memory, set `batch` to 8 in the notebook. Ultralytics scales the learning rate from its nominal batch size of 64. The training log of this setup has `cache=False`, so frames are read from disk in batches.

`nvidia-smi` inside the container must list the GPU. If the smoke log says `device=cpu`, the Compose GPU reservation did not reach `docker compose run`. Add `gpus: all` to the `benchmark` service.

## Experiment names

A launch without `EXP_NAME` creates `runs/<YYYY-MM-DD>-<model>-detector-<NN>/`. `NN` is the next free index for that day and model, for example `runs/2026-12-18-yolov8n-detector-01/`. The folder holds the resolved config, the artifacts, and the stage markers.

The MLflow experiment for the detector uses this folder name. Each tracker experiment is `<folder-name>_<tracker>`.

A later launch of the same `EXP_NAME` skips any stage that already has `stages/<stage>.json` and continues after the last finished stage. Leave `EXP_NAME` unset for a new full run. Reusing the smoke folder skips the 2-epoch detector stage and never starts the 100-epoch fit.

## Pipeline

Sequences are split 60/20/20 with seed 42, which is 12/4/4 sequences. The split lists are stored sorted. In smoke mode the metrics use the first two ids of the selected split.

| Stage | Reads | Writes |
|---|---|---|
| dataset | raw frames and labels | full MOT ground truth, manifests, the split, `visem_yolo/` |
| detector | `visem_yolo/data.yaml` | weights, `detector.yaml`, an MLflow run |
| trackers | `detector.yaml` and the split | MOT tracks, the resolved tracker config, an MLflow run |
| evaluation | ground truth and tracks | `mot_per_sequence.csv`, `mot_combined.csv` |
| kinematics | tracks, ground truth, and fps | `kinematics.csv` |
| stats | `mot_per_sequence.csv` | `stats.csv` |

The detector is `yolov8n.pt`, image size 640, batch 16, 100 epochs on a full run and 2 epochs on a smoke run. Both trackers use those weights. BoT-SORT runs with ReID disabled.

## Artifacts

Paths are inside `runs/<experiment>/` unless noted.

| Path | Contents | Stage |
|---|---|---|
| `gt_mot/<seq>.txt` | Full ground truth in MOT order: `frame, id, x, y, w, h, 1, 1, 1` | dataset |
| `manifest_pairs.yaml` | Sequence id to its files | dataset |
| `manifest_split.yaml` | Train, val, and test ids | dataset |
| `dataset_info.yaml` | Frame count, image size, fps, track count | dataset |
| `visem_yolo/` at the tracker root | Symlinks and `data.yaml` for YOLO. Class names are `sperm`, `cluster`, and `small_or_pinhead` | dataset |
| `detect/train/` | Ultralytics checkpoints and logs | detector |
| `detector.yaml` | Weights, hyperparameters, detection metrics | detector |
| `trackers/<tracker>.yaml` | Tracker config after the Ultralytics defaults are applied | trackers |
| `tracks/<tracker>/<seq>.txt` | Predicted tracks in MOT order | trackers |
| `trackeval/` | Ground truth and tracks laid out for TrackEval. In smoke mode the ground-truth copy is the first 200 frames | evaluation |
| `metrics/mot_per_sequence.csv` | HOTA, DetA, AssA, IDF1, MOTA, IDSW per video | evaluation |
| `metrics/mot_combined.csv` | The same metrics, combined | evaluation |
| `metrics/kinematics.csv` | Wasserstein distance of each CASA metric against ground truth | kinematics |
| `metrics/stats.csv` | Bootstrap interval and Wilcoxon p for each tracker pair | stats |
| `stages/<stage>.json` | Resume marker | pipeline |
| `logs/pipeline.log` | Stage log | pipeline |
| `mlruns/` at the tracker root | MLflow store | stages that log |

The notebook cells print the dictionary returned by each stage. The combined tracking metrics are in that dictionary. `kinematics` and `stats` print only a row count. The tables themselves are the CSV files above.

## Reading the results

Open `runs/<experiment>/metrics/`, or the executed notebook `runs/main_executed.ipynb`. The MLflow UI replaces the notebook command, so the file-store variable has to be passed again:

```bash
docker compose run --rm -e MLFLOW_ALLOW_FILE_STORE=true -p 5000:5000 benchmark mlflow ui --backend-store-uri /app/mlruns --host 0.0.0.0
```

Then open [http://localhost:5000](http://localhost:5000).