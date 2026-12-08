# Clustering node-level dynamics: AGNES versus spectral (GRAPH) clustering

Code, result files and figures for the paper *Comparative Analysis of Hierarchical and Spectral Clustering of Node-Level Dynamics in a Network of Nonlinear Oscillator-Type Nodes* (Awan, Ehsan, Jhangeer, Riha; submitted to *Nonlinear Dynamics*).

The study simulates N = 360 three-variable nodes (m, n, p) on a ring, extracts 36 statistical features from the late-time trajectories, builds one shared PCA representation, and compares hierarchical agglomerative clustering (AGNES, Ward linkage) with Ng--Jordan--Weiss spectral clustering on a kNN graph (GRAPH). The nodes are analysed exactly (equilibria and Jacobian eigenvalues) and the partitions are checked against surrogate data, reference methods, benchmarks with known groups, and independent realizations.

## Repository layout

```
code/
  node360_analysis.py            full analysis: simulation, features, SOM, PCA, AGNES, GRAPH, validation, scans
  run_node360_analysis.ipynb     notebook that runs the script (quick or full mode)
  figure_scripts/                scripts that redraw every manuscript figure from results/
    make_all_figures.py          runs all figure scripts and writes figures/ with the manuscript file names
results/                         output of one full run (seed 42): CSV tables, protocol.json, run_log.txt, results.npz
figures/                         the 15 manuscript figures (PNG, 400 dpi; Fig. 1 at 500 dpi)
  trelliscope/                   trelliscope_plots.html (viewer) and trelliscope_plots/ (1,080 PNGs: 360 nodes x m, n, p)
requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt

# 1) full analysis (about 10-20 minutes); writes to ./360_output
python code/node360_analysis.py

# smoke test (2-3 minutes, reduced numbers of realizations)
NODE360_QUICK=1 python code/node360_analysis.py          # Windows PowerShell: $env:NODE360_QUICK=1
```

Environment variables: `NODE360_OUTPUT_DIR` (output folder, default `360_output`), `NODE360_QUICK` (`1` = smoke test), `NODE360_N_JOBS` (CPU cores), `NODE360_SHOW` (`1` = also open figure windows).

All random numbers are seeded (seed 42). The main-run numbers of the paper are reproduced exactly: AGNES / GRAPH silhouette 0.392 / 0.422, k* = 4, SOM quantization error 0.090 and topographic error 0.464 (checked with the smoke-test mode; the cluster labels are identical to `results/cluster_labels.csv`).

## Redrawing the figures

```bash
python code/figure_scripts/make_all_figures.py
```

reads `results/` and writes `figures_raw/` (PNG and PDF) and `figures/` (PNG with the manuscript names). The regenerated PNGs are pixel-identical to the files shipped in `figures/`.

| File in `figures/` | Content |
|---|---|
| `Fig01_GA_framework_.png` | Framework of the analysis (drawn without data) |
| `Fig02_node_trajectories_relaxation.png` | Node trajectories and relaxation to the exact equilibrium |
| `Fig03_fixed_point_stability.png` | Eigenvalues, relaxation times and saddle distance of the 360 nodes |
| `Fig04_SOM_visualisation.png` | Self-organizing map (display only) |
| `Fig05_clusters_AGNES_GRAPH.png` | AGNES and GRAPH clusters and their agreement |
| `Fig06_cluster_interpretation.png` | Variance explained (eta^2) and cluster means of the ring weights |
| `Fig07_method_comparison_k_selection.png` | Method comparison over 12 realizations, stability and silhouette versus k |
| `Fig08_null_models_baselines.png` | Surrogate data and reference methods |
| `Fig09_known_structure_benchmarks.png` | Planted-group and Stuart--Landau benchmarks |
| `Fig10_network_size_sensitivity.png` | Dependence on the number of nodes N |
| `Fig11_parameter_scan.png` | One-at-a-time scan of alpha, beta, gamma |
| `FigS1_window_and_solver.png` | Feature window and solver tolerance |
| `FigS2_coupling_scan.png` | Scale of the ring weights and diffusive coupling |
| `FigS3_attractor_search.png` | Attractor search for 60 nodes |
| `FigS4_tsne_visualisation_only.png` | t-SNE embedding (display only) |

## Trelliscope viewer (individual node trajectories)

`figures/trelliscope/` holds the trajectory of every node of the main run (N = 360, seed 42, alpha = 1.5, beta = 2, gamma = 1.5): one PNG per node and per variable, `node_<i>_var_<j>.png` with j = 0, 1, 2 for m, n, p (1,080 files, about 21 MB). Each title gives the raw AGNES label of the node (`label_agnes` in `results/cluster_labels.csv`). The manuscript orders the clusters by mean relaxation time, so raw labels 2, 0, 1, 3 correspond to C1 (fast), C2, C3, C4 (slow). Open `figures/trelliscope/trelliscope_plots.html` in a browser to page through them; keep the HTML file next to the `trelliscope_plots/` folder. These plots are supplementary and are not part of the manuscript figures. They are written by `create_trelliscope_plots` in `code/node360_analysis.py` into the output folder, so a new run recreates them.

## Result files (`results/`)

| Group | Files |
|---|---|
| Main run | `features_raw.csv` (360 x 36), `representation_Z.csv`, `cluster_labels.csv`, `clustering_metrics.csv`, `method_contingency_table.csv`, `*_protocol.json` (all settings, including the GRAPH parameters) |
| Exact node dynamics | `fixed_point_analysis.csv`, `cluster_dynamical_profiles.csv`, `cluster_vs_dynamical_quantities.csv`, `method_dynamical_signatures.csv` |
| Validation | `dynamical_validation_*.csv`, `null_model_comparison.csv`, `baseline_methods_comparison.csv`, `known_structure_benchmarks_*.csv`, `attractor_search.csv` |
| Choice of k and reliability | `k_selection_*.csv`, `k_grid_check_stability.csv`, `k_sensitivity.csv`, `comparative_reliability_*.csv` |
| Sensitivity and scans | `size_sensitivity_*.csv`, `parameter_scan_*.csv`, `solver_tolerance_sensitivity.csv`, `transient_window_analysis.csv`, `coupling_scan_*.csv`, `offsets_vs_coupling_strength.csv`, `stability_*.csv` |
| Features | `feature_definitions.csv`, `feature_importance.csv`, `raw_feature_variances.csv` |
| Log and arrays | `run_log.txt`, `results.npz` |

`results.npz` is a plain NumPy archive (no pickle) with the arrays that the figure scripts need: `trajectory_data` (1251 x 360 x 3), `time_points`, `features` (360 x 36) and `som_weights` (15 x 15 x 36). Load it with `numpy.load(path, allow_pickle=False)`.

## Tested with

Python 3.13, numpy 2.5, scipy 1.18, pandas 3.0, matplotlib 3.11, scikit-learn 1.9, seaborn 0.13.

## Data availability and license

All data used in the paper are generated by `code/node360_analysis.py` (no external data). The result files of the run reported in the paper are in `results/`.

License: MIT, see `LICENSE`.

Citation: _to be added after publication._
