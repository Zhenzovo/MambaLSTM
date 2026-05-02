import argparse
import datetime
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset, random_split


PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.append(str(PACKAGE_ROOT))

from ML.ML_MambaLSTM import ML_MambaLSTM


DATASET_CONFIG = {
    "CHI": {"data_dir": "data_CHI", "alpha": 1.5, "loader": "standard"},
    "NYC": {"data_dir": "data_NYC", "alpha": 1.25, "loader": "standard"},
    "USA": {"data_dir": "data_USA", "alpha": 1.25, "loader": "usa"},
}


class TimeSeriesDataset(Dataset):
    def __init__(self, grid_x_c, grid_y_c, target_time_feature):
        self.x_c = torch.tensor(grid_x_c, dtype=torch.float32)
        self.y_c = torch.tensor(grid_y_c, dtype=torch.float32)
        self.target_time_feature = torch.tensor(target_time_feature, dtype=torch.float32)

    def __len__(self):
        return len(self.x_c)

    def __getitem__(self, idx):
        return self.x_c[idx], self.y_c[idx], self.target_time_feature[idx]


def parse_args():
    parser = argparse.ArgumentParser(description="Train ML MambaLSTM for traffic risk prediction.")
    parser.add_argument("--dataset", choices=sorted(DATASET_CONFIG), default="CHI")
    parser.add_argument("--rush", action="store_true", help="Use the original rush-hour test weighting behavior.")
    parser.add_argument("--data-root", type=Path, default=PACKAGE_ROOT / "datause")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--save-root", type=Path, default=None)
    return parser.parse_args()


def setup_logging(log_dir):
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger()
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(levelname)s - %(message)s")

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    file_handler = logging.FileHandler(log_dir / f"training_{timestamp}.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return timestamp


def resolve_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_dataset(dataset_name, data_root, seed):
    config = DATASET_CONFIG[dataset_name]
    data_path = data_root / config["data_dir"] / "npy_new_nodiff"
    grid_node_map_c = np.load(data_path / "new_grid_node_map_c.npy")

    if config["loader"] == "usa":
        from data_process import dataloader_usa as dataloader
    else:
        from data_process import dataloader

    x_c, y_c, _node_x_c, target_time_features = dataloader.dataset_generate(
        str(data_path / "new_grid_data_c_4d.npy"),
        grid_node_map_c,
    )
    dataset = TimeSeriesDataset(x_c, y_c, target_time_features)

    train_size = int(0.6 * len(dataset))
    val_size = int(0.2 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(seed),
    )
    return dataset, train_dataset, val_dataset, test_dataset, grid_node_map_c


def calculate_metrics(pred, true):
    pred_np = pred.detach().cpu().numpy().flatten()
    true_np = true.detach().cpu().numpy().flatten()
    metrics = {}
    try:
        metrics["AUC-ROC"] = roc_auc_score(true_np, pred_np)
    except ValueError:
        metrics["AUC-ROC"] = float("nan")
    metrics["AUC-PR"] = average_precision_score(true_np, pred_np)
    pred_binary = (pred_np >= 0.5).astype(np.int32)
    metrics["Accuracy"] = accuracy_score(true_np, pred_binary)
    metrics["Precision"] = precision_score(true_np, pred_binary, zero_division=0)
    metrics["Recall"] = recall_score(true_np, pred_binary, zero_division=0)
    metrics["F1 Score"] = f1_score(true_np, pred_binary, zero_division=0)
    return metrics


def calculate_rmse(pred, true):
    pred_np = pred.detach().cpu().numpy()
    true_np = true.detach().cpu().numpy()
    return np.sqrt(np.mean((pred_np - true_np) ** 2))


def calculate_acc_at_dynamic_l(pred, true):
    pred_np = pred.detach().cpu().numpy()
    true_np = true.detach().cpu().numpy()
    acc_list = []
    for pred_row, true_row in zip(pred_np, true_np):
        l_value = int(np.sum(true_row))
        if l_value == 0:
            acc_list.append(0.0)
            continue
        pred_top = np.argsort(-pred_row)[:l_value]
        true_top = np.where(true_row == 1)[0]
        acc_list.append(len(np.intersect1d(pred_top, true_top)) / l_value)
    return np.mean(acc_list) if acc_list else 0.0


def calculate_dynamic_map(pred, true):
    pred_np = pred.detach().cpu().numpy()
    true_np = true.detach().cpu().numpy()
    map_list = []
    for pred_row, true_row in zip(pred_np, true_np):
        l_value = int(np.sum(true_row))
        if l_value == 0:
            continue
        pred_top = np.argsort(-pred_row)[:l_value]
        true_set = set(np.where(true_row == 1)[0])
        cumulative_correct = 0
        precision_sum = 0.0
        for rank, node in enumerate(pred_top, 1):
            hit = 1 if node in true_set else 0
            cumulative_correct += hit
            precision_sum += (cumulative_correct / rank) * hit
        map_list.append(precision_sum / l_value)
    if not map_list:
        logging.warning("All samples have zero true accidents")
        return 0.0
    return np.mean(map_list)


def weighted_mse_loss(pred, target, alpha):
    squared_error = (pred - target) ** 2
    weights = torch.where(target == 1, alpha, 1.0)
    return (squared_error * weights).mean()


def map_grid_to_nodes(grid_tensor, grid_node_map):
    return torch.matmul(grid_tensor.view(grid_tensor.shape[0], grid_tensor.shape[1], -1), grid_node_map)


def collect_predictions(model, loader, grid_node_map, device, rush):
    all_preds = []
    all_labels = []
    model.eval()
    with torch.no_grad():
        for x_c, y_c, target_time_feature in loader:
            x_c = x_c.to(device)
            y_c = y_c.to(device)
            target_time_feature = target_time_feature.to(device)

            pred = model(x_c, target_time_feature)
            batch_size, seq_len = pred.shape[0], pred.shape[1]
            pred_mapped = torch.matmul(pred.view(batch_size * seq_len, -1), grid_node_map)
            true_mapped = torch.matmul(y_c.view(batch_size * seq_len, -1), grid_node_map)

            if rush:
                selected_time_feature = target_time_feature[:, -1, :]
                hours = torch.argmax(selected_time_feature[:, :24], dim=1)
                time_mask = ((hours >= 7) & (hours <= 9)) | ((hours >= 17) & (hours <= 20))
                filtered_pred = pred_mapped[time_mask]
                filtered_true = true_mapped[time_mask]
                if filtered_pred.shape[0] > 0:
                    all_preds.append(filtered_pred)
                    all_labels.append(filtered_true)

            all_preds.append(pred_mapped)
            all_labels.append(true_mapped)

    return torch.cat(all_preds, dim=0), torch.cat(all_labels, dim=0)


def log_metrics(preds, labels):
    rmse = calculate_rmse(preds, labels)
    map_score = calculate_dynamic_map(preds, labels)
    acc_l = calculate_acc_at_dynamic_l(preds, labels)
    metrics = calculate_metrics(preds, labels)

    logging.info(f"RMSE(C): {rmse:.4f}")
    logging.info(f"MAP(C): {map_score:.4f} ")
    logging.info(f"ACC(CL): {acc_l:.4f}")
    logging.info(f"F1 Score(C): {metrics['F1 Score']:.4f}")
    logging.info(f"Accuracy(C): {metrics['Accuracy']:.4f}")
    logging.info(f"Recall(C): {metrics['Recall']:.4f}")
    logging.info(f"Precision(C): {metrics['Precision']:.4f}")
    logging.info(f"AUC-PR(C): {metrics['AUC-PR']:.4f}")
    logging.info(f"AUC-ROC(C): {metrics['AUC-ROC']:.4f}")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.autograd.set_detect_anomaly(True)

    dataset_name = args.dataset.upper()
    config = DATASET_CONFIG[dataset_name]
    mode_name = "rush" if args.rush else "full"
    hidden_size = args.hidden_size if args.hidden_size is not None else (64 if args.rush else 128)
    log_dir = args.log_dir or (PACKAGE_ROOT / "log_ML" / dataset_name.lower() / mode_name)
    save_root = args.save_root or (PACKAGE_ROOT / "saved_models_ML" / dataset_name.lower() / mode_name)
    timestamp = setup_logging(log_dir)

    logging.info(f"Dataset: {dataset_name}")
    logging.info(f"Mode: {mode_name}")
    logging.info(f"Hidden size: {hidden_size}")
    logging.info(f"Loss alpha: {config['alpha']}")

    base_dataset, train_dataset, val_dataset, test_dataset, grid_node_map_c = load_dataset(
        dataset_name,
        args.data_root,
        args.seed,
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = resolve_device(args.device)
    grid_node_map_c = torch.from_numpy(grid_node_map_c).to(device, dtype=torch.float32)
    _, _, input_dim, c_h, c_w = base_dataset.x_c.shape
    valid_mask_c = torch.sum(grid_node_map_c, dim=1).view(c_h, c_w).to(device, dtype=torch.float32)

    model = ML_MambaLSTM(
        c_h=c_h,
        c_w=c_w,
        c_static_feat=None,
        c_semantic_mats=None,
        c_grid_node_map=grid_node_map_c,
        c_valid_mask=valid_mask_c,
        input_dim=input_dim,
        lstm_hidden=hidden_size,
        pre_len=1,
    ).to(device)
    model_name = model.__class__.__name__
    logging.info(f"Model Name: {model_name}\n")

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.c_parameters(), lr=args.learning_rate)
    scheduler = StepLR(optimizer, step_size=1, gamma=0.95)
    run_save_dir = save_root / timestamp
    run_save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        last_train_loss = None
        for x_c, y_c, target_time_feature in train_loader:
            x_c = x_c.to(device)
            y_c = y_c.to(device)
            target_time_feature = target_time_feature.to(device)

            pred = model(x_c, target_time_feature)
            pred_mapped = map_grid_to_nodes(pred, grid_node_map_c)
            true_mapped = map_grid_to_nodes(y_c, grid_node_map_c)
            loss = weighted_mse_loss(pred_mapped, true_mapped, alpha=config["alpha"])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            last_train_loss = loss

        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            for x_c, y_c, target_time_feature in val_loader:
                x_c = x_c.to(device)
                y_c = y_c.to(device)
                target_time_feature = target_time_feature.to(device)
                pred = model(x_c, target_time_feature)
                pred_mapped = map_grid_to_nodes(pred, grid_node_map_c)
                true_mapped = map_grid_to_nodes(y_c, grid_node_map_c)
                val_loss += criterion(pred_mapped, true_mapped).item()
            val_loss /= len(val_loader)

        train_loss_value = last_train_loss.item() if last_train_loss is not None else float("nan")
        logging.info(f"Epoch [{epoch + 1}/{args.epochs}]")
        logging.info(f"learning rate_c: {optimizer.param_groups[0]['lr']:.6f}")
        logging.info(f"Train Loss: {train_loss_value:.4f}, Val Loss: {val_loss:.4f}")
        logging.info(f"Loss_c: {val_loss:.4f}")

        preds, labels = collect_predictions(model, test_loader, grid_node_map_c, device, args.rush)
        log_metrics(preds, labels)
        logging.info("")

        checkpoint_path = run_save_dir / f"{model_name}_epoch_{epoch + 1}.pth"
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_c_state_dict": optimizer.state_dict(),
                "scheduler_c_state_dict": scheduler.state_dict(),
                "loss": train_loss_value,
                "dataset": dataset_name,
                "rush": args.rush,
            },
            checkpoint_path,
        )
        print(f"Saved epoch {epoch + 1}")


if __name__ == "__main__":
    main()
