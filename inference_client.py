#!/usr/bin/env python3
"""
Standalone inference client for C++ integration.
Reads input features + edge_index from binary files, runs TorchScript model,
writes predictions to binary file.

Usage:
    python inference_client.py --model ai_models/cellgat_model.pt \
        --norm ai_models/norm_stats.bin \
        --input /tmp/ai_input.bin \
        --output /tmp/ai_output.bin
"""

import os
import sys
import struct
import argparse
import numpy as np
import torch


def read_input_bin(path):
    with open(path, 'rb') as f:
        # Header: n_nodes (int), n_edges (int), in_channels (int)
        n_nodes = struct.unpack('i', f.read(4))[0]
        n_edges = struct.unpack('i', f.read(4))[0]
        in_ch = struct.unpack('i', f.read(4))[0]

        # Feature matrix [n_nodes, in_channels] float32
        x = np.fromfile(f, dtype=np.float32, count=n_nodes * in_ch).reshape(n_nodes, in_ch)

        # Edge index [2, n_edges] int64
        edge_index = np.fromfile(f, dtype=np.int64, count=2 * n_edges).reshape(2, n_edges)

    return x, edge_index


def read_norm_stats(path):
    with open(path, 'rb') as f:
        xm_dim = struct.unpack('i', f.read(4))[0]
        xs_dim = struct.unpack('i', f.read(4))[0]
        ym_dim = struct.unpack('i', f.read(4))[0]
        ys_dim = struct.unpack('i', f.read(4))[0]

        x_mean = np.fromfile(f, dtype=np.float32, count=xm_dim)
        x_std = np.fromfile(f, dtype=np.float32, count=xs_dim)
        y_mean = np.fromfile(f, dtype=np.float32, count=ym_dim)
        y_std = np.fromfile(f, dtype=np.float32, count=ys_dim)

    return x_mean, x_std, y_mean, y_std


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--norm', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    # Load model (TorchScript)
    model = torch.jit.load(args.model)
    model.eval()

    # Load norm stats
    x_mean, x_std, y_mean, y_std = read_norm_stats(args.norm)

    # Read input
    x_np, edge_np = read_input_bin(args.input)
    n_nodes = x_np.shape[0]

    # Normalize features
    x_np = (x_np - x_mean) / x_std

    # Tensors
    x_t = torch.from_numpy(x_np)
    edge_t = torch.from_numpy(edge_np)

    # Inference
    with torch.no_grad():
        pred_norm = model(x_t, edge_t).numpy()

    # Denormalize
    pred = pred_norm * y_std + y_mean

    # Write output: n_nodes (int), then [n_nodes, 3] float32
    with open(args.output, 'wb') as f:
        f.write(struct.pack('i', n_nodes))
        f.write(pred.astype(np.float32).tobytes())

    print(f"OK {n_nodes}")


if __name__ == '__main__':
    main()
