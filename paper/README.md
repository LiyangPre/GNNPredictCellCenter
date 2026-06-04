# Graph Attention Surrogate for 3D Cell-ECM Mechanics

NeurIPS-style rough draft paper for the TVM GNN surrogate pipeline.

## Files

| File | Description |
|------|-------------|
| `main.tex` | Full LaTeX paper source (self-contained) |
| `figures/pipeline_schematic.png` | Figure 1: End-to-end pipeline schematic |
| `figures/results.png` | Figure 2: Training dynamics + accuracy + scatter plots |
| `generate_figures.py` | Python script to regenerate both figures |

## How to Compile

No LaTeX compiler is available on this Windows machine. To compile the paper:

### Option 1: Overleaf (Easiest)
1. Go to [overleaf.com](https://www.overleaf.com) and create a new project
2. Upload `main.tex` and the `figures/` folder
3. Set compiler to **pdfLaTeX**
4. Click Recompile

### Option 2: Local LaTeX
```bash
cd paper
pdflatex main.tex
pdflatex main.tex   # run twice for references
```

Requirements: `texlive` or `miktex` with standard packages (`amsmath`, `graphicx`, `booktabs`, `hyperref`, `algorithm`, `algpseudocode`, `caption`, `subcaption`, `microtype`).

## Regenerating Figures

```bash
cd paper
python generate_figures.py
```

Requires: `numpy`, `matplotlib`

## Paper Stats

- **Pages:** ~7 (main) + 3 (appendix)
- **Figures:** 2 (+ 1 in appendix)
- **Tables:** 4 (1 main + 3 appendix)
