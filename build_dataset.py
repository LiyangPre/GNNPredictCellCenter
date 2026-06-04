#!/usr/bin/env python3
"""
Build PyTorch Geometric dataset from CytoMatrix3DM cell-state CSV dumps.

Usage:
    python build_dataset.py --topo ../../sample.topo --csv-dir ../../ --output dataset.pt
"""

import os
import re
import glob
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, InMemoryDataset


def parse_sample_topo(topo_path):
    """Parse sample.topo to build cell adjacency graph.
    Returns: edge_index (np.array [2, n_edges]), cell_id_to_idx (dict)
    """
    with open(topo_path, 'r') as f:
        lines = f.readlines()

    # State machine parsing
    mode = None
    cell_polygons = {}  # cell_id -> list of polygon ids
    for line in lines:
        line = line.strip()
        if not line:
            continue
        tokens = line.split()
        if tokens[0] == 'vertices':
            mode = 'vertices'
            continue
        elif tokens[0] == 'edges':
            mode = 'edges'
            continue
        elif tokens[0] == 'polygons':
            mode = 'polygons'
            continue
        elif tokens[0] == 'cells':
            mode = 'cells'
            continue

        if mode == 'cells':
            cell_id = int(tokens[0])
            # last token is cell type
            poly_ids = [int(t) for t in tokens[1:-1]]
            cell_polygons[cell_id] = poly_ids

    # Build polygon -> cells mapping
    poly_to_cells = defaultdict(list)
    for cid, pids in cell_polygons.items():
        for pid in pids:
            poly_to_cells[pid].append(cid)

    # Edges: cells sharing a polygon (face)
    edges = set()
    for pid, cids in poly_to_cells.items():
        if len(cids) == 2:
            a, b = cids[0], cids[1]
            if a != b:
                edges.add((a, b))

    # Create contiguous index mapping
    all_cell_ids = sorted(cell_polygons.keys())
    cell_id_to_idx = {cid: i for i, cid in enumerate(all_cell_ids)}

    edge_list = []
    for a, b in edges:
        if a in cell_id_to_idx and b in cell_id_to_idx:
            edge_list.append([cell_id_to_idx[a], cell_id_to_idx[b]])
            edge_list.append([cell_id_to_idx[b], cell_id_to_idx[a]])

    if len(edge_list) == 0:
        print("Warning: no adjacency edges found in topo file.")
        edge_index = np.zeros((2, 0), dtype=np.int64)
    else:
        edge_index = np.array(edge_list, dtype=np.int64).T

    return edge_index, cell_id_to_idx, all_cell_ids


def load_cell_states(csv_dir):
    """Load all cell_state_shear_*.csv files into a dict: shear_step -> DataFrame"""
    files = sorted(glob.glob(os.path.join(csv_dir, 'cell_state_shear_*.csv')))
    if not files:
        raise FileNotFoundError(f"No cell_state_shear_*.csv files found in {csv_dir}")

    states = {}
    for f in files:
        basename = os.path.basename(f)
        m = re.search(r'cell_state_shear_(\d+)\.csv', basename)
        if m:
            step = int(m.group(1))
            df = pd.read_csv(f)
            states[step] = df
    return states


def build_dataset(topo_path, csv_dir, output_path, feature_cols=None):
    edge_index, cell_id_to_idx, all_cell_ids = parse_sample_topo(topo_path)
    states = load_cell_states(csv_dir)
    steps = sorted(states.keys())
    print(f"Loaded {len(steps)} shear steps. Cells in topo: {len(all_cell_ids)}")

    if feature_cols is None:
        feature_cols = [
            'volume', 'pressure', 'shape_index',
            'center_x', 'center_y', 'center_z',
            'surface_area', 'n_neighbors', 'n_boundary_faces', 'n_links',
            'total_link_force_x', 'total_link_force_y', 'total_link_force_z',
            'mean_tension', 'mean_empty_tension', 'shear_step'
        ]

    target_cols = ['center_x', 'center_y', 'center_z']

    data_list = []
    for i in range(len(steps) - 1):
        t0 = steps[i]
        t1 = steps[i + 1]
        df0 = states[t0]
        df1 = states[t1]

        # Only keep cells present in both steps and in topo mapping
        common_ids = set(df0['cell_id']).intersection(df1['cell_id']).intersection(cell_id_to_idx.keys())
        common_ids = sorted(common_ids)
        if len(common_ids) == 0:
            print(f"Warning: no common cells between step {t0} and {t1}")
            continue

        idx_map = {cid: j for j, cid in enumerate(common_ids)}
        n_nodes = len(common_ids)

        # Build features (x) from df0
        x = np.zeros((n_nodes, len(feature_cols)), dtype=np.float32)
        for j, cid in enumerate(common_ids):
            row = df0[df0['cell_id'] == cid].iloc[0]
            x[j, :] = [row[c] for c in feature_cols]

        # Build targets (y): centroid displacement t0 -> t1
        y = np.zeros((n_nodes, 3), dtype=np.float32)
        for j, cid in enumerate(common_ids):
            row0 = df0[df0['cell_id'] == cid].iloc[0]
            row1 = df1[df1['cell_id'] == cid].iloc[0]
            y[j, 0] = row1['center_x'] - row0['center_x']
            y[j, 1] = row1['center_y'] - row0['center_y']
            y[j, 2] = row1['center_z'] - row0['center_z']

        # Remap edge_index to subgraph of common cells
        if edge_index.shape[1] > 0:
            mask = np.isin(edge_index[0], [cell_id_to_idx[cid] for cid in common_ids]) & \
                   np.isin(edge_index[1], [cell_id_to_idx[cid] for cid in common_ids])
            sub_edges = edge_index[:, mask]
            # Re-index
            new_edges = np.zeros_like(sub_edges)
            for old_idx, cid in enumerate(all_cell_ids):
                if cid in idx_map:
                    new_edges[sub_edges == old_idx] = idx_map[cid]
            edge_index_t = torch.from_numpy(new_edges)
        else:
            edge_index_t = torch.zeros((2, 0), dtype=torch.long)

        data = Data(
            x=torch.from_numpy(x),
            edge_index=edge_index_t,
            y=torch.from_numpy(y),
            cell_ids=torch.tensor(common_ids, dtype=torch.long),
            shear_step_t0=torch.tensor([t0], dtype=torch.float),
            shear_step_t1=torch.tensor([t1], dtype=torch.float),
        )
        data_list.append(data)
        print(f"  Step {t0} -> {t1}: {n_nodes} nodes, {edge_index_t.shape[1]} edges")

    if len(data_list) == 0:
        raise ValueError("No valid graph pairs could be constructed.")

    torch.save(data_list, output_path)
    print(f"Saved dataset with {len(data_list)} graphs to {output_path}")
    return data_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--topo', default='../../sample.topo', help='Path to sample.topo')
    parser.add_argument('--csv-dir', default='../../', help='Directory containing cell_state_shear_*.csv')
    parser.add_argument('--output', default='dataset.pt', help='Output PyTorch dataset path')
    args = parser.parse_args()

    build_dataset(args.topo, args.csv_dir, args.output)


if __name__ == '__main__':
    main()
