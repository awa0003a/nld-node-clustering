"""Regenerate every figure of the manuscript from the files in ../../results.

    python make_all_figures.py

Raw output (PNG + PDF, 400 dpi) goes to ../../figures_raw/; the PNGs are then copied to ../../figures/
under the file names used in the manuscript.  The framework figure (Fig. 1) is drawn without data.
"""
import os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
RAW = os.environ.get('NODE360_FIG_RAW_DIR', os.path.join(REPO, 'figures_raw'))
FIG = os.path.join(REPO, 'figures')
os.makedirs(RAW, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

for script in ('figs_main.py', 'figs_som.py', 'figs_supp.py', 'fig_ga4.py'):
    print('running', script, flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, script)], check=True, cwd=HERE,
                   env=dict(os.environ, NODE360_FIG_RAW_DIR=RAW))

# raw file name -> name used in the manuscript
NAMES = {
    'Fig01_GA_framework_v4_500dpi': 'Fig01_GA_framework_',
    'Fig1_trajectories_relaxation': 'Fig02_node_trajectories_relaxation',
    'Fig2_fixed_point_stability': 'Fig03_fixed_point_stability',
    'FigSOM_visualisation': 'Fig04_SOM_visualisation',
    'Fig3_clusters_AGNES_GRAPH': 'Fig05_clusters_AGNES_GRAPH',
    'Fig4_cluster_interpretation': 'Fig06_cluster_interpretation',
    'Fig5_method_comparison_k_selection': 'Fig07_method_comparison_k_selection',
    'Fig6_null_models_baselines': 'Fig08_null_models_baselines',
    'Fig7_known_structure_benchmarks': 'Fig09_known_structure_benchmarks',
    'FigS1_network_size': 'Fig10_network_size_sensitivity',
    'FigS2_parameter_scan': 'Fig11_parameter_scan',
    'FigS3_window_and_solver': 'FigS1_window_and_solver',
    'FigS4_coupling_scan': 'FigS2_coupling_scan',
    'FigS8_attractor_search': 'FigS3_attractor_search',
    'FigS9_tsne_visualisation_only': 'FigS4_tsne_visualisation_only',
}
for raw, final in NAMES.items():
    src = os.path.join(RAW, raw + '.png')
    if os.path.exists(src):
        shutil.copyfile(src, os.path.join(FIG, final + '.png'))
        print('  ', raw, '->', final + '.png')
    else:
        print('  missing', src)
