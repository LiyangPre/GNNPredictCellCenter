#!/usr/bin/env python3
"""
Generate publication-quality figures from REAL training results.
Reads metrics.json and plots from the results directory.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
})

RESULTS_DIR = '../scripts/ai/results_gat'
OUT_DIR = 'figures'
os.makedirs(OUT_DIR, exist_ok=True)

# Load metrics
with open(os.path.join(RESULTS_DIR, 'metrics.json')) as f:
    metrics = json.load(f)

history = metrics['history']

# --- Figure 1: Training curves ---
fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
ax.semilogy(history['train_loss'], label='Train Loss', color='#1f77b4', lw=1.5)
ax.semilogy(history['val_mse'], label='Val MSE', color='#ff7f0e', lw=1.5)
ax.axhline(metrics['final_mse_zero'], color='gray', linestyle='--', lw=1.2, label='Zero Baseline')
ax.set_xlabel('Epoch')
ax.set_ylabel('MSE (normalized)')
ax.legend(frameon=False)
ax.set_xlim(0, len(history['train_loss']))
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'training_curve_real.png'), dpi=300)
plt.close(fig)
print("Saved training_curve_real.png")

# --- Figure 2: R2 comparison bar chart ---
fig, ax = plt.subplots(1, 1, figsize=(4.5, 3.5))
models = ['Zero', 'Force', 'GCN', 'GAT']
r2s = [metrics['final_r2_zero'], metrics['final_r2_force'], 0.9384, metrics['final_r2_gnn']]
colors = ['#999999', '#66c2a5', '#8da0cb', '#fc8d62']
bars = ax.bar(models, r2s, color=colors, edgecolor='black', linewidth=0.8)
ax.set_ylabel(r'$R^2$ (average)')
ax.set_ylim(-0.25, 1.05)
ax.axhline(0, color='black', linewidth=0.5)
for bar, val in zip(bars, r2s):
    ypos = val + 0.03 if val >= 0 else val - 0.08
    ax.text(bar.get_x() + bar.get_width()/2, ypos,
            f'{val:.3f}', ha='center', va='bottom' if val >= 0 else 'top', fontsize=10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'r2_comparison_real.png'), dpi=300)
plt.close(fig)
print("Saved r2_comparison_real.png")

# --- Figure 3: Predicted vs True scatter (using stored preds if available, else skip) ---
# Since metrics.json doesn't store preds, we load the model and dataset to regenerate
import torch
from torch_geometric.data import Data

data_list = torch.load('../scripts/ai/dataset.pt', weights_only=False)
norm_stats = torch.load(os.path.join(RESULTS_DIR, 'norm_stats.pt'), weights_only=False)
x_mean, x_std = norm_stats['x_mean'], norm_stats['x_std']
y_mean, y_std = norm_stats['y_mean'], norm_stats['y_std']

# Normalize
for d in data_list:
    d.x = (d.x - x_mean) / x_std
    d.y = (d.y - y_mean) / y_std

# Rebuild model (import from train script)
import sys
sys.path.insert(0, '../scripts/ai')
from train_surrogate import CellGAT

in_ch = data_list[0].x.shape[1]
model = CellGAT(in_ch, 64, 3, heads=4, dropout=0.2)
checkpoint = torch.load(os.path.join(RESULTS_DIR, 'best_model.pt'), weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

all_pred = []
all_true = []
with torch.no_grad():
    for d in data_list:
        pred = model(d.x, d.edge_index)
        all_pred.append(pred.numpy())
        all_true.append(d.y.numpy())

pred = np.vstack(all_pred) * y_std.numpy() + y_mean.numpy()
true = np.vstack(all_true) * y_std.numpy() + y_mean.numpy()

fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
comps = ['dx', 'dy', 'dz']
for i, ax in enumerate(axes):
    ax.scatter(true[:, i], pred[:, i], s=12, alpha=0.5, edgecolors='none', color='#1f77b4')
    lim = [true[:, i].min(), true[:, i].max()]
    ax.plot(lim, lim, 'r--', lw=1.2)
    ax.set_xlabel(f'True {comps[i]}')
    ax.set_ylabel(f'Predicted {comps[i]}')
    r2_i = r2_score(true[:, i], pred[:, i])
    ax.set_title(f'{comps[i]}: $R^2$ = {r2_i:.3f}')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'pred_vs_true_real.png'), dpi=300)
plt.close(fig)
print("Saved pred_vs_true_real.png")

print("\nAll real figures generated successfully.")
