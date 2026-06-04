#!/usr/bin/env python3
"""
Generate synthetic cell-state CSVs for testing the AI pipeline
without running the full C++ simulation.

Usage:
    python generate_mock_data.py --n-cells 512 --n-steps 21 --output-dir ../../
"""

import os
import argparse
import numpy as np
import pandas as pd


def generate_mock_data(n_cells=512, n_steps=21, output_dir='../../', seed=42):
    np.random.seed(seed)

    # Create persistent cell identities
    cell_ids = np.arange(n_cells)
    cell_types = np.ones(n_cells, dtype=int)
    # Random boundary flag for some cells
    cell_types[:int(0.15 * n_cells)] = 2  # boundary-ish

    for step in range(n_steps):
        # Slowly evolve features to mimic shear response
        progress = step / max(n_steps - 1, 1)

        volume = 1.0 + 0.05 * np.sin(progress * np.pi) + 0.01 * np.random.randn(n_cells)
        pressure = -2.0 * 10.0 * (volume - 1.0)  # kv=10
        shape_index = 5.4 + 0.2 * progress + 0.05 * np.random.randn(n_cells)

        # Centroids drift in y-direction due to shear
        center_x = np.random.uniform(-8, 8, n_cells)
        center_y = np.random.uniform(-8, 8, n_cells) + 0.5 * progress + 0.02 * step * np.random.randn(n_cells)
        center_z = np.random.uniform(-8, 8, n_cells)

        surface_area = 5.0 + 0.5 * np.random.randn(n_cells)
        n_neighbors = np.random.poisson(12, n_cells)
        n_boundary_faces = np.random.poisson(2, n_cells) if step > 0 else np.zeros(n_cells, dtype=int)
        n_links = np.random.poisson(3, n_cells)

        total_link_force_x = 0.01 * np.random.randn(n_cells)
        total_link_force_y = 0.05 * progress + 0.02 * np.random.randn(n_cells)
        total_link_force_z = 0.01 * np.random.randn(n_cells)

        mean_tension = 1.0 + 0.1 * progress + 0.05 * np.random.randn(n_cells)
        mean_empty_tension = 0.5 + 0.05 * progress + 0.02 * np.random.randn(n_cells)

        df = pd.DataFrame({
            'cell_id': cell_ids,
            'type': cell_types,
            'volume': volume,
            'pressure': pressure,
            'shape_index': shape_index,
            'center_x': center_x,
            'center_y': center_y,
            'center_z': center_z,
            'surface_area': surface_area,
            'n_neighbors': n_neighbors,
            'n_boundary_faces': n_boundary_faces,
            'n_links': n_links,
            'total_link_force_x': total_link_force_x,
            'total_link_force_y': total_link_force_y,
            'total_link_force_z': total_link_force_z,
            'mean_tension': mean_tension,
            'mean_empty_tension': mean_empty_tension,
            'shear_step': step,
        })

        filename = os.path.join(output_dir, f'cell_state_shear_{step:02d}.csv')
        df.to_csv(filename, index=False)
        print(f"Wrote {filename}")

    print("Mock data generation complete.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-cells', type=int, default=512)
    parser.add_argument('--n-steps', type=int, default=21)
    parser.add_argument('--output-dir', default='../../')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    generate_mock_data(args.n_cells, args.n_steps, args.output_dir, args.seed)


if __name__ == '__main__':
    main()
