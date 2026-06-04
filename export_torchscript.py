#!/usr/bin/env python3
"""
Export the trained CellGAT model to TorchScript for C++ inference.
Also exports norm stats and edge index to binary files for easy C++ loading.
"""

import os
import json
import struct
import argparse
import numpy as np
import torch

from train_surrogate import CellGAT, CellGCN


def export(args):
    device = torch.device('cpu')
    data_list = torch.load(args.dataset, weights_only=False)
    in_ch = data_list[0].x.shape[1]
    out_ch = data_list[0].y.shape[1]

    # Load model
    if args.model == 'GAT':
        model = CellGAT(in_ch, args.hidden, out_ch, heads=args.heads, dropout=args.dropout).to(device)
    else:
        model = CellGCN(in_ch, args.hidden, out_ch, dropout=args.dropout).to(device)

    checkpoint = torch.load(args.checkpoint, weights_only=False)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    # Export to TorchScript
    os.makedirs(args.out_dir, exist_ok=True)

    # Create a wrapper that accepts x and edge_index as arguments (not kwargs)
    class JITWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x, edge_index):
            # edge_index needs to be LongTensor
            return self.model(x, edge_index)

    wrapped = JITWrapper(model)
    wrapped.eval()

    # Trace with example inputs
    example_x = data_list[0].x.clone()
    example_edge_index = data_list[0].edge_index.clone()
    traced = torch.jit.trace(wrapped, (example_x, example_edge_index))

    ts_path = os.path.join(args.out_dir, 'cellgat_model.pt')
    traced.save(ts_path)
    print(f"Saved TorchScript model to {ts_path}")

    # Export norm stats
    norm_stats = torch.load(args.norm_stats, weights_only=False)
    x_mean = norm_stats['x_mean'].numpy().astype(np.float32)
    x_std = norm_stats['x_std'].numpy().astype(np.float32)
    y_mean = norm_stats['y_mean'].numpy().astype(np.float32)
    y_std = norm_stats['y_std'].numpy().astype(np.float32)

    norm_path = os.path.join(args.out_dir, 'norm_stats.bin')
    with open(norm_path, 'wb') as f:
        # Write shapes first: 4 ints (each dim), then data
        f.write(struct.pack('i', x_mean.shape[0]))
        f.write(struct.pack('i', x_std.shape[0]))
        f.write(struct.pack('i', y_mean.shape[0]))
        f.write(struct.pack('i', y_std.shape[0]))
        f.write(x_mean.tobytes())
        f.write(x_std.tobytes())
        f.write(y_mean.tobytes())
        f.write(y_std.tobytes())
    print(f"Saved norm stats to {norm_path}")

    # Export edge index from first graph (static topology assumed)
    edge_index = data_list[0].edge_index.numpy().astype(np.int64)
    edge_path = os.path.join(args.out_dir, 'edge_index.bin')
    with open(edge_path, 'wb') as f:
        f.write(struct.pack('Q', edge_index.shape[0]))  # 2
        f.write(struct.pack('Q', edge_index.shape[1]))  # num_edges
        f.write(edge_index.tobytes())
    print(f"Saved edge index to {edge_path}")

    # Save metadata
    meta = {
        'model': args.model,
        'in_channels': in_ch,
        'hidden_channels': args.hidden,
        'out_channels': out_ch,
        'heads': args.heads,
        'dropout': args.dropout,
        'num_nodes': data_list[0].num_nodes,
        'num_edges': data_list[0].num_edges,
    }
    with open(os.path.join(args.out_dir, 'model_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"Saved metadata")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='dataset.pt')
    parser.add_argument('--checkpoint', default='results_gat/best_model.pt')
    parser.add_argument('--norm-stats', default='results_gat/norm_stats.pt')
    parser.add_argument('--model', default='GAT', choices=['GAT', 'GCN'])
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--out-dir', default='../../ai_models')
    args = parser.parse_args()
    export(args)
