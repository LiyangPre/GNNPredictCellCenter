#!/usr/bin/env python3
"""Quick evaluation of saved model on dataset without retraining."""
import os
import torch
import numpy as np
from train_surrogate import CellGAT, evaluate
from sklearn.metrics import r2_score

device = torch.device('cpu')
data_list = torch.load('dataset.pt', weights_only=False)
stats = torch.load('results/norm_stats.pt', weights_only=False)
x_mean, x_std = stats['x_mean'], stats['x_std']
y_mean, y_std = stats['y_mean'], stats['y_std']

# Normalize features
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

mse_gnn = np.mean((pred - true) ** 2)
mse_zero = np.mean((np.zeros_like(true) - true) ** 2)
r2_gnn = r2_score(true, pred, multioutput='uniform_average')
r2_zero = r2_score(true, np.zeros_like(true), multioutput='uniform_average')

print(f"GNN MSE: {mse_gnn:.6f} | R2: {r2_gnn:.4f}")
print(f"Zero  MSE: {mse_zero:.6f} | R2: {r2_zero:.4f}")
print(f"Improvement over zero: {mse_zero/mse_gnn:.1f}x")
