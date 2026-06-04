#!/usr/bin/env python3
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from train_surrogate import CellGAT, evaluate
from sklearn.metrics import r2_score

device = torch.device('cpu')
data_list = torch.load('dataset.pt', weights_only=False)
stats = torch.load('results/norm_stats.pt', weights_only=False)
x_mean, x_std = stats['x_mean'], stats['x_std']
y_mean, y_std = stats['y_mean'], stats['y_std']

for d in data_list:
    d.x = (d.x - x_mean) / x_std
    d.y = (d.y - y_mean) / y_std

in_ch = data_list[0].x.shape[1]
out_ch = data_list[0].y.shape[1]
model = CellGAT(in_ch, 64, out_ch, heads=4, dropout=0.2).to(device)
model.load_state_dict(torch.load('results/best_model.pt'))

metrics = evaluate(model, data_list, device)
pred = metrics['pred'] * y_std.cpu().numpy() + y_mean.cpu().numpy()
true = metrics['true'] * y_std.cpu().numpy() + y_mean.cpu().numpy()

fig, axes = plt.subplots(1, 3, figsize=(12, 3))
comps = ['dx', 'dy', 'dz']
for i, ax in enumerate(axes):
    ax.scatter(true[:, i], pred[:, i], s=5, alpha=0.3)
    lim = [true[:, i].min(), true[:, i].max()]
    ax.plot(lim, lim, 'r--')
    ax.set_xlabel(f'True {comps[i]}')
    ax.set_ylabel(f'Pred {comps[i]}')
    ax.set_title(f'{comps[i]}: R2={r2_score(true[:, i], pred[:, i]):.3f}')
fig.tight_layout()
fig.savefig('results/pred_vs_true_fixed.png', dpi=150)
print("Saved results/pred_vs_true_fixed.png")
