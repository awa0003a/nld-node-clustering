from common import *
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import sys

def pf(p):
    return '< 0.001' if p < 0.001 else f'= {p:.3f}'

def two(ax, x, a, g, **kw):
    ax.plot(x, a, color=C_AG, marker='o', ms=3.2, label='AGNES', **kw)
    ax.plot(x, g, color=C_GR, marker='o', ms=3.2, label='GRAPH', **kw)

# ------------------------------------------------ S1 network size
def s1():
    r = rd('size_sensitivity_runs.csv'); r = r[r.ok]
    s = rd('size_sensitivity_summary.csv')
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    ax = axs[0]
    for col, c in [('silhouette_agnes', C_AG), ('silhouette_graph', C_GR)]:
        ax.scatter(r.N * (0.97 if 'agnes' in col else 1.03), r[col], s=10, c=c, alpha=0.55, edgecolors='none')
    two(ax, s.N, s.sil_agnes, s.sil_graph)
    ax.set_xscale('log'); ax.set_xticks(s.N); ax.set_xticklabels(s.N, rotation=45, fontsize=6.8); ax.minorticks_off()
    ax.set_xlabel('number of nodes N'); ax.set_ylabel('silhouette'); ax.set_title('Silhouette'); ax.legend(loc='lower right')
    panel(ax, 'a', dx=-0.22)
    ax = axs[1]
    ax.scatter(r.N, r.ARI_agnes_graph, s=12, c=INK2, alpha=0.6, edgecolors='none')
    ax.plot(s.N, s.ARI_methods, color=INK, marker='o', ms=3.2)
    ax.set_xscale('log'); ax.set_xticks(s.N); ax.set_xticklabels(s.N, rotation=45, fontsize=6.8); ax.minorticks_off()
    ax.set_xlabel('number of nodes N'); ax.set_ylabel('ARI, AGNES vs. GRAPH'); ax.set_title('Method agreement'); ax.set_ylim(0, 1.05)
    panel(ax, 'b', dx=-0.22)
    ax = axs[2]
    rng = np.random.default_rng(0)
    ax.scatter(r.N * np.exp(rng.uniform(-0.04, 0.04, len(r))), r.k_star, s=14, c=INK2, alpha=0.7, edgecolors='none')
    ax.plot(s.N, s.k_star_mean, color=INK, marker='o', ms=3.2)
    ax.set_xscale('log'); ax.set_xticks(s.N); ax.set_xticklabels(s.N, rotation=45, fontsize=6.8); ax.minorticks_off()
    ax.set_xlabel('number of nodes N'); ax.set_ylabel('k chosen by stability'); ax.set_title('Chosen k'); panel(ax, 'c', dx=-0.22)
    fig.tight_layout(w_pad=1.2); save(fig, 'FigS1_network_size')

# ------------------------------------------------ S2 parameter scan
def s2():
    r = rd('parameter_scan_runs.csv'); r = r[r.ok]
    s = rd('parameter_scan_summary.csv'); t = rd('parameter_scan_trend_tests.csv').set_index(['param', 'metric'])
    names = {'alpha': r'$\alpha$', 'beta': r'$\beta$', 'gamma': r'$\gamma$'}
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 6.0), sharex='col', sharey='row')
    rng = np.random.default_rng(0)
    for j, p in enumerate(['alpha', 'beta', 'gamma']):
        d = s[s.param == p]; rr = r[r.param == p]
        ax = axs[0, j]
        for col, c in [('silhouette_agnes', C_AG), ('silhouette_graph', C_GR)]:
            ax.scatter(rr.value, rr[col], s=6, c=c, alpha=0.3, edgecolors='none')
        two(ax, d.value, d.sil_agnes, d.sil_graph)
        ax.set_title(names[p]); ax.set_ylim(0.2, 0.55)
        rho = t.loc[(p, 'silhouette_graph')]
        ax.text(0.03, 0.97, f'GRAPH: ρ = {rho.spearman_rho:+.2f}, p {pf(rho.p_permutation)}', transform=ax.transAxes,
                fontsize=6.3, color=INK2, va='top')
        if j == 0: ax.set_ylabel('silhouette'); ax.legend(loc='lower right', fontsize=6.6)
        ax = axs[1, j]
        ax.scatter(rr.value, rr.k_star + rng.uniform(-0.15, 0.15, len(rr)), s=7, c=INK2, alpha=0.5, edgecolors='none')
        ax.plot(d.value, d.k_star, color=INK, marker='o', ms=3)
        if j == 0: ax.set_ylabel('k chosen by stability')
        ax = axs[2, j]
        ax.plot(d.value, d.median_tau, color=INK, marker='o', ms=3)
        rho = t.loc[(p, 'median_tau')]
        ax.text(0.03, 0.97, f'ρ = {rho.spearman_rho:+.2f}, p {pf(rho.p_permutation)}', transform=ax.transAxes, fontsize=6.3, color=INK2, va='top')
        ax.set_xlabel(names[p])
        if j == 0: ax.set_ylabel(r'median relaxation time $\tau$')
    for a, l in zip(axs[:, 0], 'abc'): panel(a, l, dx=-0.3)
    fig.tight_layout(h_pad=0.8, w_pad=1.0); save(fig, 'FigS2_parameter_scan')

# ------------------------------------------------ S3 transient window + solver tolerance
def s3():
    w = rd('transient_window_analysis.csv'); sv = rd('solver_tolerance_sensitivity.csv')
    short = ['transient\n0–5', 'transient\n2–7', 'late\n(main)']
    fig = plt.figure(figsize=(7.2, 2.8)); gs = GridSpec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.5)
    x = np.arange(3); h = 0.38
    ax = fig.add_subplot(gs[0])
    ax.bar(x - h / 2, w.ARI_vs_main_agnes, h, color=C_AG, label='AGNES'); ax.bar(x + h / 2, w.ARI_vs_main_graph, h, color=C_GR, label='GRAPH')
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=6.5); ax.set_ylabel('ARI vs. main analysis'); ax.set_title('Clusters change')
    for xi, v in zip(x - h / 2, w.ARI_vs_main_agnes): ax.text(xi, v + 0.02, f'{v:.2f}', ha='center', fontsize=5.6)
    for xi, v in zip(x + h / 2, w.ARI_vs_main_graph): ax.text(xi, v + 0.02, f'{v:.2f}', ha='center', fontsize=5.6)
    ax.set_ylim(0, 1.3); ax.set_yticks([0, .25, .5, .75, 1]); ax.legend(ncol=2, loc='upper center'); ax.grid(axis='x', visible=False); panel(ax, 'a', dx=-0.3)
    ax = fig.add_subplot(gs[1])
    ax.bar(x - h / 2, w.silhouette_agnes, h, color=C_AG); ax.bar(x + h / 2, w.silhouette_graph, h, color=C_GR)
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=6.5); ax.set_ylabel('silhouette'); ax.set_title('Window silhouette'); ax.grid(axis='x', visible=False)
    panel(ax, 'b', dx=-0.3)
    ax = fig.add_subplot(gs[2])
    on = sv[sv.features.str.contains('ON')].reset_index(drop=True); off = sv[sv.features.str.contains('OFF')].reset_index(drop=True)
    xx = np.arange(3); w2 = 0.2
    for k, (d, hat, lab_) in enumerate([(on, None, 'rule ON'), (off, '////', 'rule OFF')]):
        ax.bar(xx + (k * 2 - 1) * 0.0 + (-0.22 if k == 0 else 0.22) - w2 / 2, d.ARI_vs_default_agnes, w2, color=C_AG, hatch=hat, edgecolor='white', lw=0)
        ax.bar(xx + (-0.22 if k == 0 else 0.22) + w2 / 2, d.ARI_vs_default_graph, w2, color=C_GR, hatch=hat, edgecolor='white', lw=0)
    ax.set_xticks(xx); ax.set_xticklabels([f'rtol {v:.0e}' for v in on.rtol], fontsize=6.5)
    ax.set_ylim(0, 1.3); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_ylabel('ARI vs. default run'); ax.set_title('Solver tolerance')
    ax.legend(handles=[Patch(color=C_AG, label='AGNES'), Patch(color=C_GR, label='GRAPH'),
                       Patch(facecolor='#dddddd', label='fixed-point rule ON'), Patch(facecolor='#dddddd', hatch='////', edgecolor='#888', label='rule OFF')],
              ncol=2, loc='upper center', fontsize=6.2, columnspacing=0.8); ax.grid(axis='x', visible=False); panel(ax, 'c', dx=-0.25)
    save(fig, 'FigS3_window_and_solver')

# ------------------------------------------------ S4 coupling scan
def s4():
    c = rd('coupling_scan_summary.csv'); c0 = c[c.kappa == 0].sort_values('K_scale'); c1 = c[c.K_scale == 1].sort_values('kappa')
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.8))
    ax = axs[0, 0]
    ax.plot(c0.K_scale, c0.f_osc_T25, color=C_GR, marker='o', ms=3.5, label='observed to T = 25')
    ax.plot(c0.K_scale, c0.f_osc_T250, color=C_AG, marker='s', ms=3.5, label='observed to T = 250')
    ax.set_xscale('log'); ax.set_xlabel('coupling scale K'); ax.set_ylabel('fraction of nodes still oscillating')
    ax.set_title('Oscillation is a transient'); ax.legend(loc='upper right'); panel(ax, 'a', dx=-0.2)
    ax = axs[0, 1]
    ax.plot(c0.K_scale, c0.tau_max, color=INK, marker='o', ms=3.5); ax.axhline(25, color=INK2, ls=':', lw=0.9)
    ax.text(0.02, 25 * 0.86, 'simulation length T = 25', fontsize=6.4, color=INK2, va='top', ha='left')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('coupling scale K'); ax.set_ylabel(r'slowest relaxation time $\tau_{max}$')
    ax.set_title('Relaxation vs. window'); panel(ax, 'b', dx=-0.2)
    ax = axs[1, 0]
    ax.plot(c0.K_scale, c0.max_re_lambda, color=INK, marker='o', ms=3.5); ax.axhline(0, color=INK, lw=1)
    ax.set_xscale('log'); ax.set_xlabel('coupling scale K'); ax.set_ylabel(r'max Re $\lambda$ (all stable)'); ax.set_ylim(-2.6, 0.2)
    ax.set_title('Linear stability'); panel(ax, 'c', dx=-0.2)
    ax = axs[1, 1]
    ax.plot(c1.kappa, c1.frac_complex_modes, color=INK, marker='o', ms=3.5)
    ax.set_xlabel(r'$\kappa$ (at K = 1)'); ax.set_ylabel('fraction of complex modes'); ax.set_ylim(0.6, 1.02)
    ax.set_title('Oscillatory modes'); panel(ax, 'd', dx=-0.2)
    fig.tight_layout(h_pad=1.4, w_pad=1.4); save(fig, 'FigS4_coupling_scan')

# ------------------------------------------------ S5 equilibrium offsets
def s5():
    o = rd('offsets_vs_coupling_strength.csv')
    ps = [('alpha', r'$\alpha$'), ('beta', r'$\beta$'), ('gamma', r'$\gamma$'), ('K_scale', 'K')]
    fig, axs = plt.subplots(2, 4, figsize=(7.4, 3.9), sharey='row')
    for j, (p, nm) in enumerate(ps):
        d = o[o.varied == p]
        ax = axs[0, j]
        for col, c, lb in [('mean_m_star', C_AG, r'$m^*$'), ('mean_n_star', C_GR, r'$n^*$'), ('mean_p_star', C_KM, r'$p^*$')]:
            ax.plot(d.value, d[col], color=c, marker='o', ms=3, label=lb)
        ax.set_title(nm)
        if j == 0: ax.set_ylabel('mean equilibrium'); ax.legend(loc='upper left', fontsize=6.8, ncol=1)
        ax = axs[1, j]
        ax.plot(d.value, d.mean_tau, color=INK, marker='o', ms=3); ax.set_xlabel(nm)
        if j == 0: ax.set_ylabel(r'mean relaxation time $\tau$')
    for a_ in axs[:, 3]:
        a_.set_xscale('log'); a_.set_xticks([0.25, 0.5, 1, 2, 4]); a_.set_xticklabels(['0.25', '0.5', '1', '2', '4']); a_.minorticks_off()
    panel(axs[0, 0], 'a', dx=-0.3); panel(axs[1, 0], 'b', dx=-0.3)
    fig.tight_layout(h_pad=1.0, w_pad=0.8); save(fig, 'FigS5_equilibrium_offsets')

# ------------------------------------------------ S6 features
def s6():
    rv = rd('raw_feature_variances.csv'); fi = rd('feature_importance.csv')
    fig = plt.figure(figsize=(7.2, 2.9)); gs = GridSpec(1, 2, width_ratios=[1.5, 1], wspace=0.32)
    ax = fig.add_subplot(gs[0])
    nz = rv.raw_variance_with_fixed_point_handling > 0
    y = rv.raw_variance_no_fixed_point_handling.clip(lower=1e-32)
    x = np.arange(len(rv))
    ax.scatter(x[~nz], y[~nz], s=14, c='#b0b0b0', label='numerical noise only (33)')
    ax.scatter(x[nz], y[nz], s=26, c=C_AG, edgecolors='white', lw=0.4, label='true variation (3 means)', zorder=3)
    ax.set_yscale('log'); ax.set_xticks(x[nz]); ax.set_xticklabels(rv.feature[nz], rotation=0, fontsize=7)
    ax.set_xlabel('feature index (36 = 3 variables × 12 statistics)'); ax.set_ylabel('variance across nodes, no fixed-point rule')
    ax.set_title('Only the three means carry signal'); ax.legend(loc='center left', fontsize=6.6, bbox_to_anchor=(0.0, 0.62))
    panel(ax, 'a', dx=-0.14)
    ax = fig.add_subplot(gs[1])
    d = fi[fi.feature.isin(['m_mean', 'n_mean', 'p_mean'])].set_index('feature').loc[['m_mean', 'n_mean', 'p_mean']]
    xx = np.arange(3); h = 0.38
    ax.bar(xx - h / 2, d.eta2_agnes, h, color=C_AG, label='AGNES'); ax.bar(xx + h / 2, d.eta2_graph, h, color=C_GR, label='GRAPH')
    for i, (a_, g_) in enumerate(zip(d.eta2_agnes, d.eta2_graph)):
        ax.text(i - h / 2, a_ + 0.01, f'{a_:.2f}', ha='center', fontsize=6.2); ax.text(i + h / 2, g_ + 0.01, f'{g_:.2f}', ha='center', fontsize=6.2)
    ax.set_xticks(xx); ax.set_xticklabels(['m_mean', 'n_mean', 'p_mean']); ax.set_ylim(0, 1.2); ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_ylabel(r'$\eta^2$ with cluster label'); ax.set_title('Share explained by clusters'); ax.grid(axis='x', visible=False)
    ax.legend(loc='upper center', ncol=2, fontsize=6.8); panel(ax, 'b', dx=-0.22)
    save(fig, 'FigS6_feature_content')

# ------------------------------------------------ S7 k and kNN / sigma sensitivity
def s7():
    k = rd('k_sensitivity.csv'); k['cfg'] = k.graph_n_neighbors.fillna(0).astype(int).astype(str) + '_' + k.graph_sigma_scale.fillna(0).astype(str)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, col, ttl, yl, l in [(axs[0], 'silhouette', 'Silhouette', 'silhouette', 'a'), (axs[1], 'ari_vs_agnes', 'Agreement with AGNES', 'ARI vs. AGNES', 'b')]:
        for cf, d in k[(k.method == 'graph') & (~k.is_default)].groupby('cfg'):
            ax.plot(d.k, d[col], color=C_GR, alpha=0.28, lw=0.9)
        d = k[(k.method == 'graph') & (k.is_default)]; ax.plot(d.k, d[col], color=C_GR, lw=1.6, marker='o', ms=3, label='GRAPH (kNN 15, σ×1)')
        if col == 'silhouette':
            d = k[(k.method == 'agnes') & (k.is_default)]; ax.plot(d.k, d[col], color=C_AG, lw=1.6, marker='o', ms=3, label='AGNES')
        ax.axvspan(3, 4, color='#eeeeee', lw=0); ax.set_xlabel('number of clusters k'); ax.set_ylabel(yl); ax.set_title(ttl)
        ax.set_xticks([2, 4, 8, 12, 16, 20, 24]); panel(ax, l, dx=-0.2)
    axs[0].legend(handles=[Line2D([], [], color=C_AG, lw=1.6, label='AGNES'), Line2D([], [], color=C_GR, lw=1.6, label='GRAPH (default)'),
                           Line2D([], [], color=C_GR, alpha=0.4, lw=0.9, label='GRAPH, other kNN (9, 22)\nor σ scale (0.5, 2)')], loc='upper right', fontsize=6.6)
    fig.tight_layout(w_pad=1.5); save(fig, 'FigS7_graph_settings_and_k')

# ------------------------------------------------ S8 attractor search
def s8():
    a = rd('attractor_search.csv')
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    ax = axs[0]
    ax.hist(np.log10(a.max_dist_to_exact_eq), bins=14, color='#b9b9b9', edgecolor='white')
    ax.set_xlabel(r'$\log_{10}$ distance to equilibrium'); ax.set_ylabel('nodes (of 60 sampled)')
    ax.set_title('Every start converges'); panel(ax, 'a', dx=-0.22)
    ax = axs[1]
    vc = a['found_mean_eps0.01'].value_counts().sort_index()
    ax.bar(vc.index, vc.values, 0.5, color=C_AG); ax.set_xticks([1]); ax.set_xlim(0, 4)
    ax.set_xlabel('attractors found (ε = 0.01)'); ax.set_ylabel('nodes'); ax.set_title('Raw features: one'); ax.grid(axis='x', visible=False)
    ax.text(1, vc.values[0] + 1, f'{vc.values[0]} / 60', ha='center', fontsize=7); ax.set_ylim(0, 70); panel(ax, 'b', dx=-0.22)
    ax = axs[2]
    ax.hist(a['found_standardised_eps0.3'], bins=np.arange(0.5, 22, 1), color=C_GR, edgecolor='white')
    ax.set_xlabel('groups found (ε = 0.3)'); ax.set_ylabel('nodes'); ax.set_title('After standardising')
    panel(ax, 'c', dx=-0.22)
    fig.tight_layout(w_pad=1.2); save(fig, 'FigS8_attractor_search')

# ------------------------------------------------ S9 t-SNE (visualisation only)
def s9():
    from sklearn.manifold import TSNE
    T = TSNE(n_components=2, perplexity=30, init='pca', random_state=0).fit_transform(Z)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for ax, lab_, nm, l in [(axs[0], ca, 'AGNES', 'a'), (axs[1], cg, 'GRAPH', 'b')]:
        for c in range(4):
            m = lab_ == c
            ax.scatter(T[m, 0], T[m, 1], marker=MK[c], s=14, c=CL[c], edgecolors=INK, linewidths=0.3, alpha=0.92)
        ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2'); ax.set_title(f't-SNE of Z, coloured by {nm}'); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        panel(ax, l, dx=-0.04)
    fig.tight_layout(w_pad=1.2)
    cluster_legend(axs[0], ca, loc='upper center', bbox_to_anchor=(0.5, -0.1), fontsize=6.6, ncol=4, columnspacing=1.0)
    cluster_legend(axs[1], cg, loc='upper center', bbox_to_anchor=(0.5, -0.1), fontsize=6.6, ncol=4, columnspacing=1.0)
    save(fig, 'FigS9_tsne_visualisation_only')

if __name__ == '__main__':
    fn = dict(s1=s1, s2=s2, s3=s3, s4=s4, s5=s5, s6=s6, s7=s7, s8=s8, s9=s9)
    for t in (sys.argv[1:] or list(fn)): fn[t]()
