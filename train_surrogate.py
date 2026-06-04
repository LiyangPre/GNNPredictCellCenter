#!/usr/bin/env python3
"""
Train Graph Neural Network surrogates for cell centroid displacement prediction.

Supports:
    - CellGAT (Graph Attention Network)
    - CellGCN (Graph Convolutional Network baseline)
    - Proper physics baselines (zero, force-proportional on unnormalized data)
    - Reproducible train/val splits
    - Metrics logging to JSON

Usage:
    python train_surrogate.py --dataset dataset.pt --model GAT --epochs 500 --lr 1e-3
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CellGAT(nn.Module):
    """Graph Attention Network for cell displacement prediction."""
    def __init__(self, in_channels, hidden_channels, out_channels, heads=4, dropout=0.2):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, concat=False, dropout=dropout)
        self.conv2 = GATConv(hidden_channels, hidden_channels, heads=heads, concat=False, dropout=dropout)
        self.predictor = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels)
        )

    def forward(self, x, edge_index, batch=None):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.predictor(x)


class CellGCN(nn.Module):
    """Graph Convolutional Network baseline for comparison."""
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.2):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.predictor = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels)
        )

    def forward(self, x, edge_index, batch=None):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.predictor(x)


def compute_baselines(data_list, force_scale=0.01):
    """
    Compute physics-inspired baselines on UNNORMALIZED data.
    Returns dict of baseline predictions per graph.
    """
    baselines = {'zero': [], 'force': []}
    for data in data_list:
        n = data.num_nodes
        baselines['zero'].append(np.zeros((n, 3), dtype=np.float32))
        # Force features are columns 11,12,13 in original feature order:
        # volume(0), pressure(1), shape_index(2), center_x(3), center_y(4), center_z(5),
        # surface_area(6), n_neighbors(7), n_boundary_faces(8), n_links(9),
        # total_link_force_x(10), total_link_force_y(11), total_link_force_z(12),
        # mean_tension(13), mean_empty_tension(14), shear_step(15)
        force = data.x[:, 10:13].cpu().numpy()
        baselines['force'].append(force * force_scale)
    return baselines


def evaluate_model(model, data_list, device, baselines):
    """Evaluate model and baselines. Returns metrics dict."""
    model.eval()
    all_pred = []
    all_true = []

    with torch.no_grad():
        for data in data_list:
            data = data.to(device)
            pred = model(data.x, data.edge_index)
            all_pred.append(pred.cpu().numpy())
            all_true.append(data.y.cpu().numpy())

    pred = np.vstack(all_pred)
    true = np.vstack(all_true)

    metrics = {}
    metrics['mse_gnn'] = float(np.mean((pred - true) ** 2))
    metrics['r2_gnn'] = float(r2_score(true, pred, multioutput='uniform_average'))
    metrics['r2_gnn_per_component'] = [
        float(r2_score(true[:, i], pred[:, i])) for i in range(3)
    ]

    for bl_name, bl_vals in baselines.items():
        bl = np.vstack(bl_vals)
        metrics[f'mse_{bl_name}'] = float(np.mean((bl - true) ** 2))
        metrics[f'r2_{bl_name}'] = float(r2_score(true, bl, multioutput='uniform_average'))

    metrics['pred'] = pred
    metrics['true'] = true
    return metrics


def train(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    if not os.path.exists(args.dataset):
        raise FileNotFoundError(f"Dataset not found: {args.dataset}")

    data_list = torch.load(args.dataset, weights_only=False)
    print(f"Loaded dataset with {len(data_list)} graphs")

    # Compute baselines on RAW (unnormalized) data before any normalization
    baselines_raw = compute_baselines(data_list, force_scale=args.force_scale)

    # Normalize features and targets
    all_x = torch.cat([d.x for d in data_list], dim=0)
    x_mean = all_x.mean(dim=0)
    x_std = all_x.std(dim=0).clamp_min(1e-6)

    all_y = torch.cat([d.y for d in data_list], dim=0)
    y_mean = all_y.mean(dim=0)
    y_std = all_y.std(dim=0).clamp_min(1e-6)

    print(f"Feature means: {y_mean.numpy()} | Feature stds: {y_std.numpy()}")

    for d in data_list:
        d.x = (d.x - x_mean) / x_std
        d.y = (d.y - y_mean) / y_std

    # Reproducible train/val split
    n = len(data_list)
    indices = np.arange(n)
    np.random.shuffle(indices)
    n_train = int(0.8 * n)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:]

    train_data = [data_list[i] for i in train_idx]
    val_data = [data_list[i] for i in val_idx]
    print(f"Train graphs: {len(train_data)} | Val graphs: {len(val_data)}")

    in_ch = train_data[0].x.shape[1]
    out_ch = train_data[0].y.shape[1]

    # Model selection
    if args.model == 'GAT':
        model = CellGAT(in_ch, args.hidden, out_ch, heads=args.heads, dropout=args.dropout).to(device)
    elif args.model == 'GCN':
        model = CellGCN(in_ch, args.hidden, out_ch, dropout=args.dropout).to(device)
    else:
        raise ValueError(f"Unknown model: {args.model}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=50)

    os.makedirs(args.out_dir, exist_ok=True)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)

    best_val_mse = float('inf')
    history = {'train_loss': [], 'val_mse': [], 'val_r2': []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        for data in train_loader:
            data = data.to(device)
            optimizer.zero_grad()
            pred = model(data.x, data.edge_index, data.batch)
            loss = F.mse_loss(pred, data.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * data.num_graphs

        avg_train_loss = total_loss / len(train_data)

        # Evaluate on normalized validation set
        val_metrics = evaluate_model(model, val_data, device, compute_baselines(val_data))
        val_mse = val_metrics['mse_gnn']
        val_r2 = val_metrics['r2_gnn']
        scheduler.step(val_mse)

        history['train_loss'].append(avg_train_loss)
        history['val_mse'].append(val_mse)
        history['val_r2'].append(val_r2)

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_mse': val_mse,
                'val_r2': val_r2,
                'args': vars(args),
            }
            torch.save(checkpoint, os.path.join(args.out_dir, 'best_model.pt'))
            torch.save({'x_mean': x_mean, 'x_std': x_std, 'y_mean': y_mean, 'y_std': y_std},
                       os.path.join(args.out_dir, 'norm_stats.pt'))

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} | Train MSE: {avg_train_loss:.6f} | Val MSE: {val_mse:.6f} "
                  f"| Val R2: {val_r2:.4f} | Zero: {val_metrics['mse_zero']:.6f} | Force: {val_metrics['mse_force']:.6f}")

    # Final evaluation on full dataset (unnormalized)
    model.load_state_dict(torch.load(os.path.join(args.out_dir, 'best_model.pt'))['model_state_dict'])
    final_metrics = evaluate_model(model, data_list, device, baselines_raw)

    # Denormalize for interpretable metrics
    pred_unnorm = final_metrics['pred'] * y_std.cpu().numpy() + y_mean.cpu().numpy()
    true_unnorm = final_metrics['true'] * y_std.cpu().numpy() + y_mean.cpu().numpy()
    zero_unnorm = np.zeros_like(true_unnorm)
    force_unnorm = np.vstack(baselines_raw['force'])

    mse_gnn_un = float(np.mean((pred_unnorm - true_unnorm) ** 2))
    mse_zero_un = float(np.mean((zero_unnorm - true_unnorm) ** 2))
    mse_force_un = float(np.mean((force_unnorm - true_unnorm) ** 2))

    r2_gnn_un = float(r2_score(true_unnorm, pred_unnorm, multioutput='uniform_average'))
    r2_zero_un = float(r2_score(true_unnorm, zero_unnorm, multioutput='uniform_average'))
    r2_force_un = float(r2_score(true_unnorm, force_unnorm, multioutput='uniform_average'))

    r2_per_comp = [float(r2_score(true_unnorm[:, i], pred_unnorm[:, i])) for i in range(3)]

    print("\n===== Final Evaluation (unnormalized) =====")
    print(f"GNN    MSE: {mse_gnn_un:.6e} | R2: {r2_gnn_un:.4f} | per-comp: {r2_per_comp}")
    print(f"Zero   MSE: {mse_zero_un:.6e} | R2: {r2_zero_un:.4f}")
    print(f"Force  MSE: {mse_force_un:.6e} | R2: {r2_force_un:.4f}")

    # Save metrics
    results = {
        'model': args.model,
        'best_val_mse': float(best_val_mse),
        'final_mse_gnn': mse_gnn_un,
        'final_r2_gnn': r2_gnn_un,
        'final_r2_per_component': r2_per_comp,
        'final_mse_zero': mse_zero_un,
        'final_r2_zero': r2_zero_un,
        'final_mse_force': mse_force_un,
        'final_r2_force': r2_force_un,
        'history': history,
    }
    with open(os.path.join(args.out_dir, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved metrics to {args.out_dir}/metrics.json")

    # Plot training curve
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    ax.semilogy(history['train_loss'], label='Train Loss')
    ax.semilogy(history['val_mse'], label='Val MSE')
    ax.axhline(mse_zero_un, color='gray', linestyle='--', label='Zero Baseline')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE')
    ax.legend()
    fig.savefig(os.path.join(args.out_dir, 'training_curve.png'), dpi=150)
    plt.close(fig)
    print(f"Saved training curve to {args.out_dir}/training_curve.png")

    # Plot predicted vs true displacement
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    comps = ['dx', 'dy', 'dz']
    for i, ax in enumerate(axes):
        ax.scatter(true_unnorm[:, i], pred_unnorm[:, i], s=8, alpha=0.4, edgecolors='none')
        lim = [true_unnorm[:, i].min(), true_unnorm[:, i].max()]
        ax.plot(lim, lim, 'r--', lw=1.5)
        ax.set_xlabel(f'True {comps[i]}')
        ax.set_ylabel(f'Predicted {comps[i]}')
        r2_i = r2_score(true_unnorm[:, i], pred_unnorm[:, i])
        ax.set_title(f'{comps[i]}: $R^2$ = {r2_i:.3f}')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'pred_vs_true.png'), dpi=150)
    plt.close(fig)
    print(f"Saved prediction scatter to {args.out_dir}/pred_vs_true.png")

    # Save baselines comparison bar chart
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    models = ['Zero', 'Force', args.model]
    r2s = [r2_zero_un, r2_force_un, r2_gnn_un]
    colors = ['#999999', '#66c2a5', '#fc8d62']
    bars = ax.bar(models, r2s, color=colors, edgecolor='black')
    ax.set_ylabel('R^2 (average)')
    ax.set_ylim(min(0, min(r2s) - 0.1), 1.05)
    for bar, val in zip(bars, r2s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', va='bottom', fontsize=10)
    ax.set_title('Model Comparison')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'r2_comparison.png'), dpi=150)
    plt.close(fig)
    print(f"Saved R^2 comparison to {args.out_dir}/r2_comparison.png")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='dataset.pt')
    parser.add_argument('--model', default='GAT', choices=['GAT', 'GCN'])
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--force-scale', type=float, default=0.01, help='Scaling factor for force baseline')
    parser.add_argument('--out-dir', default='./results')
    args = parser.parse_args()
    train(args)
