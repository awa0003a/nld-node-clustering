import glob, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = os.environ.get('NODE360_RESULTS_DIR', os.path.join(REPO, 'results'))      # CSV / npz written by node360_analysis.py
OUT = os.environ.get('NODE360_FIG_RAW_DIR', os.path.join(REPO, 'figures_raw'))   # raw output of the scripts
os.makedirs(OUT, exist_ok=True)

INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
C_AG, C_GR, C_KM, C_GM, C_DN = '#257de0', '#f47230', '#00b894', '#f2a600', '#9c9c9c'
CL = ['#bdb1f3', '#8f7bec', '#5b3fd9', '#2b1b78']   # ordinal (relaxation time, fast -> slow)
MK = ['o', 's', '^', 'D']
CNAME = ['C1', 'C2', 'C3', 'C4']

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
    'axes.edgecolor': INK2, 'axes.linewidth': 0.7, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5, 'axes.axisbelow': True,
    'legend.frameon': False, 'figure.dpi': 110, 'savefig.dpi': 400, 'pdf.fonttype': 42,
    'lines.linewidth': 1.3, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
})


def up(s):
    exact = os.path.join(DATA, s)
    if os.path.exists(exact):
        return exact
    return sorted(glob.glob(os.path.join(DATA, f'*{s}')))[0]


def rd(s, **k):
    return pd.read_csv(up(s), **k)


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.png', bbox_inches='tight', facecolor='white')
    fig.savefig(f'{OUT}/{name}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('saved', name)


def panel(ax, letter, dx=-0.02, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='right')


# ---------- shared data ----------
fp = rd('fixed_point_analysis.csv').sort_values('node').reset_index(drop=True)
lab = rd('cluster_labels.csv').sort_values('node').reset_index(drop=True)
Z = rd('representation_Z.csv').values


def canon(method_col):
    """map raw labels -> C1..C4 ordered by mean relaxation time (fast -> slow)"""
    raw = lab[method_col].values
    order = sorted(np.unique(raw), key=lambda c: fp.tau_relax[raw == c].mean())
    m = {c: i for i, c in enumerate(order)}
    return np.array([m[c] for c in raw]), m


ca, map_a = canon('label_agnes')      # canonical AGNES labels 0..3
cg, map_g = canon('label_graph')      # canonical GRAPH labels 0..3

_res = None


def results():
    global _res
    if _res is None:
        z = np.load(up('results.npz'), allow_pickle=False)
        _res = {'trajectory_data': {'data': z['trajectory_data'], 'time_points': z['time_points']},
                'features': z['features'], 'som': {'weights': z['som_weights']}}
    return _res


def cluster_legend(ax, labels, loc='best', **kw):
    n = [(labels == i).sum() for i in range(4)]
    h = [Line2D([], [], marker=MK[i], ls='', mfc=CL[i], mec=INK, mew=0.4, ms=5.5,
                label=f'{CNAME[i]} (n={n[i]})') for i in range(4)]
    return ax.legend(handles=h, loc=loc, handletextpad=0.2, borderaxespad=0.2, **kw)
