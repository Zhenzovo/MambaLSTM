import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


def is_holiday(date):
    holidays = [
        (1, 1),
        (1, 18),
        (2, 15),
        (5, 31),
    ]
    return 1 if (date.month, date.day) in holidays else 0


def _metadata_start_date(all_data_path):
    meta_path = Path(all_data_path).resolve().parent / "metadata_usa.json"
    if not meta_path.exists():
        return datetime(2013, 1, 1)
    with meta_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    value = metadata.get("time_start")
    if not value:
        return datetime(2013, 1, 1)
    return datetime.fromisoformat(value)


def _latest_window(all_data, max_steps):
    if max_steps is None or max_steps >= all_data.shape[0]:
        return all_data, 0
    start = all_data.shape[0] - max_steps
    return all_data[start:, :, :, :], start


def _year_window(all_data_path, all_data, year=2022):
    data_start = _metadata_start_date(all_data_path)
    window_start = datetime(year, 1, 1)
    window_end = datetime(year + 1, 1, 1)
    start = int((window_start - data_start).total_seconds() // 3600)
    end = int((window_end - data_start).total_seconds() // 3600)

    if start < 0 or end > all_data.shape[0]:
        raise ValueError(
            f"USA data does not fully cover calendar year {year}: "
            f"need [{window_start}, {window_end}), data starts at {data_start}"
        )
    return all_data[start:end, :, :, :], start


def dataset_generate(all_data_path, grid_node_map, recent_prior=6, week_prior=6,
                     one_day_period=24, days_of_week=7, pre_len=1, max_steps=None):
    all_data = np.load(all_data_path, mmap_mode="r")
    if max_steps is None:
        all_data, window_start = _year_window(all_data_path, all_data, year=2022)
    else:
        all_data, window_start = _latest_window(all_data, max_steps)

    D = all_data.shape[1]
    min_val = all_data.min(axis=(0, 2, 3), keepdims=True)
    max_val = all_data.max(axis=(0, 2, 3), keepdims=True)
    normalized_data = (all_data - min_val) / (max_val - min_val + 1e-8)

    time_steps, _, h, w = normalized_data.shape
    period = days_of_week * one_day_period
    num_samples = time_steps - recent_prior - week_prior * period - pre_len + 1
    if num_samples <= 0:
        raise ValueError(
            f"Not enough USA time steps ({time_steps}) for recent_prior={recent_prior}, "
            f"week_prior={week_prior}, pre_len={pre_len}"
        )

    X, y, node_X, time_features = [], [], [], []
    start_date = _metadata_start_date(all_data_path) + timedelta(hours=window_start)

    for i in range(num_samples):
        target_index = i + recent_prior + week_prior * period

        current_period_offset = target_index % period
        week_indices = [
            target_index - j * period + current_period_offset
            for j in range(1, week_prior + 1)
        ]
        recent_indices = list(range(target_index - recent_prior, target_index))
        x_time_indices = week_indices + recent_indices

        x_time_feature = []
        for idx in x_time_indices:
            if idx < 0:
                idx = idx % period
            current_date = start_date + timedelta(hours=idx)
            feature = np.zeros(32)
            feature[current_date.hour] = 1.0
            feature[24 + current_date.weekday()] = 1.0
            feature[31] = float(is_holiday(current_date))
            x_time_feature.append(feature)

        target_date = start_date + timedelta(hours=target_index)
        target_feature = np.zeros(32)
        target_feature[target_date.hour] = 1.0
        target_feature[24 + target_date.weekday()] = 1.0
        target_feature[31] = float(is_holiday(target_date))
        x_time_feature.append(target_feature)
        x_time_feature = np.stack(x_time_feature, axis=0)

        week_data = [normalized_data[idx] for idx in week_indices]
        week_data = np.stack(week_data, axis=0)
        recent_data = normalized_data[recent_indices]
        X_sample = np.concatenate([week_data, recent_data], axis=0)
        assert X_sample.shape == (week_prior + recent_prior, D, h, w)

        X_sample_2d = X_sample.reshape(-1, h * w)
        node_X_sample = (X_sample_2d @ grid_node_map).reshape(X_sample.shape[0], D, -1)
        node_X_sample = node_X_sample[:, 0, :]
        node_X_sample = np.expand_dims(node_X_sample, axis=1)

        y_sample = normalized_data[target_index: target_index + pre_len, 0, :, :]

        X.append(X_sample)
        y.append(y_sample)
        node_X.append(node_X_sample)
        time_features.append(x_time_feature)

    return (
        np.stack(X),
        np.stack(y),
        np.stack(node_X),
        np.stack(time_features),
    )
