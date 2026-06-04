# AI Surrogate Pipeline for CytoMatrix3DM

Physics-informed Graph Neural Network (GNN) surrogate for predicting cell centroid displacement in a coupled 3D cell-ECM fiber vertex model under shear.

## What Was Implemented

1. **C++ CSV Dumper** (`Run/Run.cpp`)
   - Dumps per-cell mechanical features after each shear-step equilibrium (`cell_state_shear_XX.csv`).
   - Features: volume, pressure, shape index, centroid, surface area, neighbor count, boundary faces, fiber link count, total linker force, mean tension, and shear step.

2. **Dataset Builder** (`build_dataset.py`)
   - Parses `sample.topo` to build the cell-cell adjacency graph (two cells sharing a polygon = edge).
   - Reads all `cell_state_shear_*.csv` files.
   - Constructs PyTorch Geometric `Data` objects where:
     - `x` = node features at shear step *t*
     - `edge_index` = shared-face adjacency
     - `y` = centroid displacement from *t* to *t+1*
   - Saves dataset as a `.pt` file.

3. **GNN Surrogate** (`train_surrogate.py`)
   - 2-layer Graph Attention Network (GAT) with dropout.
   - **GCN baseline** for direct comparison with fixed neighbor averaging.
   - Predicts 3D cell centroid displacement between consecutive shear steps.
   - Automatic feature normalization.
   - **Baselines:** zero-displacement and force-proportional (computed on *unnormalized* features).
   - **Reproducible:** fixed random seed, deterministic train/val split.
   - Outputs training curves, prediction scatter plots, R² comparison, and `metrics.json`.

4. **Mock Data Generator** (`generate_mock_data.py`)
   - Generates synthetic cell-state CSVs for rapid pipeline testing without running the C++ simulator.

## Known Data Caveat

The current dataset (`cell_state_shear_*.csv` in the repo) was generated from a simulation run with **inactive ECM linkers** (`n_links = 0` for all cells). Consequently:
- The force baseline is degenerate (identical to zero).
- The model's ability to learn ECM-coupled dynamics is **not yet validated**.
- The high R² (~0.95) demonstrates accurate cell--cell mechanics prediction, but ECM coupling remains future work.

To test with active links, ensure the C++ simulation initializes fiber-polygon links before running the shear protocol.

## Quick Start

### 1. Install Python Dependencies

```bash
cd scripts/ai
python -m venv venv
source venv/Scripts/activate  # Windows
# source venv/bin/activate    # Linux/macOS
pip install -r requirements.txt
```

**Note:** If you see NumPy 2.x compatibility errors with PyTorch, downgrade:
```bash
pip install "numpy<2" --force-reinstall
```

### 2. Run the C++ Simulation (to generate real data)

```bash
cd build
./tvm.exe   # or ./tvm on Linux/macOS
```

After the simulation finishes, you will see `cell_state_shear_00.csv` through `cell_state_shear_20.csv` in the project root, plus the existing `sample.topo`.

### 3. Build the Dataset

```bash
cd scripts/ai
source venv/Scripts/activate
python build_dataset.py --topo ../../sample.topo --csv-dir ../../ --output dataset.pt
```

### 4. Train the GNN Surrogate

```bash
python train_surrogate.py --dataset dataset.pt --epochs 500 --out-dir results
```

Outputs:
- `results/best_model.pt` – trained model checkpoint (includes epoch, state dict, optimizer state)
- `results/norm_stats.pt` – feature normalization statistics
- `results/metrics.json` – full train/val metrics and final R² scores
- `results/training_curve.png` – loss vs. epoch
- `results/pred_vs_true.png` – predicted vs. true displacement scatter
- `results/r2_comparison.png` – bar chart comparing GAT vs. GCN vs. baselines

### 5. Test with Mock Data (no C++ simulation needed)

```bash
cd scripts/ai
source venv/Scripts/activate
python generate_mock_data.py --n-cells 512 --n-steps 21 --output-dir ../../
python build_dataset.py --topo ../../sample.topo --csv-dir ../../ --output mock_dataset.pt
python train_surrogate.py --dataset mock_dataset.pt --epochs 200 --out-dir mock_results
```

## Architecture & Design Choices

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Graph level | Cell-level | Biologically meaningful; ~512 nodes is tractable |
| Adjacency | Shared polygon (face) | Exact topological neighbor from vertex model |
| GNN layers | GATConv (2 layers) | Attention learns which neighbors matter most; interpretable |
| Target | Centroid displacement vector | Directly predicts migration; can be composed for long-term forecasting |
| Loss | MSE (normalized) | Standard regression; physics-informed terms can be added later |
| Baselines | Zero + Force-proportional + GCN | Validates that GNN actually learns something beyond trivial predictors and fixed aggregation |

## Next Steps / Extensions

1. **Physics-Informed Loss**
   - Add energy conservation penalty: predicted displacement should not create unphysical volume changes.
   - Add a term that penalizes divergence of the displacement field (incompressibility proxy).

2. **Neural Operator**
   - Replace the discrete GNN with a Fourier Neural Operator (FNO) or DeepONet to generalize across different shear magnitudes and system sizes.

3. **Generative Surrogate**
   - Train a diffusion model (DDPM) on equilibrium configurations conditioned on shear step and material parameters. Enables stochastic ensemble forecasting.

4. **Real-Time Inference**
   - Export the trained GNN to ONNX/TorchScript and embed it back into the C++ pipeline to replace FIRE minimization for interactive parameter sweeps.

## Files Added/Modified

- `Run/Run.h` – added `dumpCellStateCSV(int)` declaration
- `Run/Run.cpp` – added `dumpCellStateCSV()` implementation and hooked it into `FiberCellInteraction()`
- `scripts/ai/build_dataset.py` – dataset builder
- `scripts/ai/train_surrogate.py` – GNN trainer
- `scripts/ai/generate_mock_data.py` – mock data generator
- `scripts/ai/requirements.txt` – Python dependencies
- `scripts/ai/README.md` – this file
