def run_external(cfg, tracker_cfg, seq_ids, pairs, weights, device, out_dir):
    raise NotImplementedError(
        f"внешние трекеры подключаются отдельным адаптером: "
        f"клонируй репозиторий в external/{tracker_cfg['name']} и реализуй runner. "
        f"Пока убери '{tracker_cfg['name']}' из списка trackers в configs/experiment.yaml."
    )