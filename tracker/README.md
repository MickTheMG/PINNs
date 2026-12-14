# VISEM MOT Benchmark

Воспроизводимый бенчмарк множественного трекинга сперматозоидов на датасете VISEM-Tracking. Конвейер обучает детектор (YOLO), прогоняет трекеры (ByteTrack, BoT-SORT) в идентичных условиях, оценивает качество трекинга метриками TrackEval (HOTA, DetA, AssA, IDF1, MOTA, IDSW), сравнивает кинематику треков с разметкой по CASA-параметрам (VCL, VSL, VAP, LIN, ALH, BCF) через одномерное расстояние Вассерштейна и строит статистическое сравнение трекеров (бутстрэп по видео, парный критерий Уилкоксона). Каждый запуск оформляется как именованный эксперимент со своими артефактами и записью в MLflow.

## Данные: откуда и куда

Источник — датасет VISEM-Tracking 

Архив распаковывается в `data/VISEM-Tracking/` без изменения структуры. Конвейеру нужны две части:

1. **Разметка и кадры**: `data/VISEM-Tracking/VISEM_Tracking_Train_v4/Train/<seq_id>/`, где `<seq_id>` — одна из 20 последовательностей (11, 12, 13, 14, 15, 19, 21, 22, 23, 24, 29, 30, 35, 36, 38, 47, 52, 54, 60, 82). Внутри: `images/` (кадры `<seq>_frame_<N>.jpg`), `labels/` (YOLO-рамки), `labels_ftid/` (рамки с идентификаторами треков, из них восстанавливается ground truth).
2. **Видео**: `data/VISEM-Tracking/visem-extracted-30s-selected-20-videos-excluding-first-30s/visem-extracted-30s-selected-20-videos-excluding-first-30s/` (папка вложена сама в себя — так устроен архив). Размеченное окно каждой последовательности — сегмент `<seq_id>_30_60.mp4` (30–60 секунды). 

Клинические CSV рядом (`semen_analysis_data_Train.csv` и др.) бенчмарком не используются. Данные, веса и результаты в git не коммитятся (см. `.gitignore`).

## Дерево проекта

```
tracker/
├── main.ipynb                  единая точка входа: сборка конфига и запуск стадий
├── configs/
│   └── experiment.yaml         генерируется первой ячейкой ноутбука
├── src/
│   ├── config.py               загрузка и валидация конфига, автоопределение устройства
│   ├── pipeline.py             run_stage: идемпотентность, журналирование
│   ├── dataset.py              GT в MOT-формате, манифесты, сплит, YOLO-датасет
│   ├── detector.py             обучение детектора, манифест весов, MLflow
│   ├── trackers/
│   │   ├── base.py             диспетчер стадии, контракт треков, MLflow
│   │   ├── ultralytics_runner.py   ByteTrack и BoT-SORT через model.track
│   │   └── external_runner.py      заглушка для внешних трекеров (OC-SORT)
│   ├── evaluation.py           метрики TrackEval
│   ├── kinematics.py           CASA-параметры и расстояние Вассерштейна
│   └── stats.py                бутстрэп по видео и парный Уилкоксон
├── data/                       архив (не будет включен в репозиторий)
├── models/                     веса моделей
├── visem_yolo/                 YOLO-датасет из симлинков (генерируется)
├── runs/                       результаты: по одной папке на эксперимент
├── mlruns/                     хранилище MLflow
├── Dockerfile                  образ на pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
├── docker-compose.yml          
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

## Какие файлы где лежат

Генерируемые артефакты (всё внутри `runs/<эксперимент>/`, если не указано иное):

| Путь | Что это | Кто создаёт |
|---|---|---|
| `gt_mot/<seq>.txt` | ground truth в MOT-формате (frame, id, x, y, w, h, 1, 1, 1) | стадия dataset |
| `manifest_pairs.yaml` | пары последовательность ↔ файлы | dataset |
| `manifest_split.yaml` | сплит 12/4/4 (seed 42) | dataset |
| `dataset_info.yaml` | кадры, размеры, fps, число треков | dataset |
| `visem_yolo/` (в корне) | симлинки + `data.yaml` для обучения | dataset |
| `detect/train/` | чекпоинты и логи Ultralytics | стадия detector |
| `detector.yaml` | манифест: веса, гиперпараметры, метрики | detector |
| `trackers/<трекер>.yaml` | эффективный конфиг трекера | стадия trackers |
| `tracks/<трекер>/<seq>.txt` | треки в MOT-формате | trackers |
| `trackeval/` | дерево GT/треков для TrackEval | стадия evaluation |
| `metrics/mot_per_sequence.csv` | HOTA, DetA, AssA, IDF1, MOTA, IDSW по видео | evaluation |
| `metrics/mot_combined.csv` | те же метрики суммарно | evaluation |
| `metrics/kinematics.csv` | Вассерштейн CASA-параметров к GT | стадия kinematics |
| `metrics/stats.csv` | бутстрэп-интервалы, p Уилкоксона | стадия stats |
| `stages/<стадия>.json` | маркеры идемпотентности | pipeline |
| `logs/pipeline.log` | журнал прогона | pipeline |
| `mlruns/` (в корне) | эксперименты MLflow | все стадии |

## Именование экспериментов

Каждый запуск создаёт папку `runs/<YYYY-MM-DD>-<модель>-detector-NN/`, где NN — порядковый номер за день (например, `2026-12-12-yolo26x-detector-01`). Внутри — копия конфига, все артефакты и маркеры стадий, поэтому любой результат однозначно сопоставлен своим настройкам. В MLflow эксперимент детектора носит имя прогона, трекеров — `имя_прогона_трекер`. Чтобы продолжить оборванный эксперимент, закрепите его имя в ячейке конфигурации явно.

## Установка

Требования: Docker 24+ с NVIDIA Container Toolkit (GPU-машина) либо Python 3.10+ с пакетами из `requirements.txt` (локальная отладка). Сборка образа:

```bash
docker compose build
```

## Запуск

Единая точка входа — `main.ipynb`. Локально ноутбук открывается в Jupyter и исполняется по ячейкам: ячейка конфигурации собирает `configs/experiment.yaml`, далее ячейки запускают стадии. В контейнере тот же ноутбук исполняется пакетно через nbconvert, исполненная копия сохраняется в `runs/main_executed.ipynb`.

Режимы задаются переменными окружения (ноутбук читает их в конфигурационной ячейке): `SMOKE` (1 — одна последовательность, 200 кадров, 2 эпохи), `SPLIT` (`val` для настройки, `test` — один раз в финале), `FORCE` (1 — игнорировать маркеры и пересчитать).

Дымовой тест (обязателен перед полным прогоном):

```bash
docker compose run --rm benchmark
```

Полный прогон:

```bash
docker compose run --rm -e SMOKE=0 -e SPLIT=test benchmark
```

Принудительный перезапуск стадий: добавить `-e FORCE=1`. Стадии идемпотентны: повторный запуск в том же эксперименте продолжает с места остановки.

## Стадии конвейера

| Стадия | Читает | Пишет | 
|---|---|---|
| dataset | сырые данные | GT, манифесты, сплит, visem_yolo | 
| detector | visem_yolo/data.yaml | веса, detector.yaml, MLflow | 
| trackers | detector.yaml, сплит | треки, конфиги трекеров, MLflow | 
| evaluation | GT, треки | mot_per_sequence.csv, mot_combined.csv | 
| kinematics | треки, GT, fps | kinematics.csv | 
| stats | mot_per_sequence.csv | stats.csv | 

## Результаты и их просмотр

Сводные таблицы — в `runs/<эксперимент>/metrics/`. Интерфейс MLflow:

```bash
docker compose run --rm -p 5000:5000 benchmark mlflow ui --backend-store-uri /app/mlruns --host 0.0.0.0
```

затем открыть http://localhost:5000.
