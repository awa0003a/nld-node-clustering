from common import *
from matplotlib.gridspec import GridSpec


# ------------------------------------------------------------------ Fig 1: trajectories
def fig_trajectories():
    r = results()
    D = r['trajectory_data']['data']; t = r['trajectory_data']['time_points']
    xs = fp[['m_star', 'n_star', 'p_star']].values
    reps = []
    for c in range(4):
        idx = np.where(ca == c)[0]
        med = np.median(fp.tau_relax[idx])
        reps.append(idx[np.argmin(np.abs(fp.tau_relax[idx] - med))])
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.3))
    names = ['m(t)', 'n(t)', 'p(t)']
    for v, ax in enumerate(axs.flat[:3]):
        for c, nd in enumerate(reps):
            ax.plot(t, D[:, nd, v], color=CL[c], lw=1.5, label=f'{CNAME[c]}, node {nd}')
            ax.axhline(xs[nd, v], color=CL[c], lw=0.8, ls=(0, (3, 2)))
        ax.set_xlabel('time'); ax.set_ylabel(names[v]); ax.set_xlim(0, 25)
        panel(ax, 'abc'[v])
    axs[0, 0].legend(title='representative node\n(AGNES cluster)', loc='upper right', fontsize=6.8,
                     title_fontsize=6.8, handlelength=1.4)
    ax = axs[1, 1]
    dist = np.linalg.norm(D - xs[None], axis=2)
    dist = np.maximum(dist, 1e-16)
    for j in range(360):
        ax.plot(t, dist[:, j], color='#c4c4c4', lw=0.3, alpha=0.5)
    ax.plot(t, np.median(dist, 1), color=INK, lw=1.6, label='median over 360 nodes')
    ax.plot(t, dist.max(1), color=C_GR, lw=1.1, label='slowest node (max)')
    ax.set_yscale('log'); ax.set_xlim(0, 25); ax.set_ylim(1e-14, 10)
    t0 = t[-300]
    ax.axvspan(t0, 25, color='#e8e1fb', alpha=.7, lw=0)
    ax.axhline(1e-2, color=INK2, lw=0.8, ls=':')
    ax.text(0.4, 1.6e-2, 'settling tolerance 0.01', fontsize=6.8, color=INK2)
    ax.text(t0 + 0.3, 1.5e-3, 'feature window', fontsize=6.8, color='#4a3a9a', va='center')
    ax.set_xlabel('time'); ax.set_ylabel(r'distance to exact equilibrium $\|x(t)-x^*\|$')
    ax.legend(loc='upper right', fontsize=6.8)
    panel(ax, 'd')
    fig.tight_layout(h_pad=1.4, w_pad=1.2)
    save(fig, 'Fig1_trajectories_relaxation')


# ------------------------------------------------------------------ Fig 2: fixed points / stability
def fig_stability():
    fig = plt.figure(figsize=(7.2, 2.9))
    gs = GridSpec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.42)
    ax = fig.add_subplot(gs[0])
    for c in range(4):
        m = ca == c
        re2, im = fp.eig_re2[m], fp.lead_im[m]
        kw = dict(marker=MK[c], s=14, c=CL[c], edgecolors=INK, linewidths=0.3, alpha=0.9)
        ax.scatter(re2, im, **kw); ax.scatter(re2, -im, **kw)
        ax.scatter(fp.eig_re1[m], np.zeros(m.sum()), **kw)
    ax.axvline(0, color=INK, lw=1.0)
    ax.text(0.05, 1.42, 'unstable', fontsize=6.8, color=INK2, va='top')
    ax.text(-0.08, 1.42, 'stable', fontsize=6.8, color=INK2, va='top', ha='right')
    ax.set_xlim(-3.1, 0.35); ax.set_ylim(-1.5, 1.5)
    ax.set_xlabel(r'Re $\lambda$'); ax.set_ylabel(r'Im $\lambda$')
    ax.set_title('Eigenvalues at stable point')
    cluster_legend(ax, ca, loc='center left', bbox_to_anchor=(0.0, 0.30), fontsize=6.6)
    panel(ax, 'a', dx=-0.14)
    ax = fig.add_subplot(gs[1])
    rng = np.random.default_rng(1)
    for c in range(4):
        v = fp.tau_relax[ca == c].values
        ax.scatter(c + rng.uniform(-.28, .28, len(v)), v, s=8, marker=MK[c], c=CL[c], edgecolors=INK,
                   linewidths=0.25, alpha=0.85)
        ax.hlines(np.median(v), c - .38, c + .38, color=INK, lw=1.6)
    ax.set_xticks(range(4)); ax.set_xticklabels(CNAME)
    ax.set_ylabel(r'relaxation time $\tau=-1/\max\,\mathrm{Re}\lambda$')
    ax.set_title('Relaxation time'); panel(ax, 'b', dx=-0.2)
    ax = fig.add_subplot(gs[2])
    ax.hist(fp.basin_margin, bins=24, color='#b9b9b9', edgecolor='white', lw=0.5)
    ax.axvline(fp.basin_margin.min(), color=C_GR, lw=1.2)
    ax.set_xlim(4.5, fp.basin_margin.max() + 0.5)
    ax.text(fp.basin_margin.min() + 0.12, ax.get_ylim()[1] * 0.97, f'min {fp.basin_margin.min():.1f}',
            fontsize=7, color=C_GR, va='top', ha='left')
    ax.set_xlabel('distance to saddle'); ax.set_ylabel('nodes')
    ax.set_title('Saddle is far away'); panel(ax, 'c', dx=-0.2)
    save(fig, 'Fig2_fixed_point_stability')


# ------------------------------------------------------------------ Fig 3: clusters and agreement
def fig_clusters():
    fig = plt.figure(figsize=(7.2, 2.95))
    gs = GridSpec(1, 3, width_ratios=[1.15, 1.15, 0.9], wspace=0.28)
    for k, (lab_, nm) in enumerate([(ca, 'AGNES'), (cg, 'GRAPH')]):
        ax = fig.add_subplot(gs[k])
        for c in range(4):
            m = lab_ == c
            ax.scatter(Z[m, 0], Z[m, 1], marker=MK[c], s=15, c=CL[c], edgecolors=INK, linewidths=0.3,
                       alpha=0.92)
        ax.set_xlim(-3.9, 3.3); ax.set_ylim(-3.6, 2.2); ax.set_box_aspect(0.85)
        ax.set_xlabel('PC 1'); ax.set_ylabel('PC 2'); ax.set_title(nm)
        cluster_legend(ax, lab_, loc='lower center', ncol=2, fontsize=6.4, columnspacing=1.0)
        panel(ax, 'ab'[k], dx=-0.12)
    ax = fig.add_subplot(gs[2])
    cm = np.zeros((4, 4), int)
    for i, j in zip(ca, cg):
        cm[i, j] += 1
    ax.imshow(cm, cmap='Blues', vmin=0, vmax=160)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=8,
                    color='white' if cm[i, j] > 90 else INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(CNAME); ax.set_yticks(range(4)); ax.set_yticklabels(CNAME)
    ax.set_xlabel('GRAPH'); ax.set_ylabel('AGNES'); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    agree = np.trace(cm) / cm.sum()
    ax.set_title(f'Agreement {agree*100:.1f}%\n(ARI 0.76)')
    panel(ax, 'c', dx=-0.25, dy=1.1)
    save(fig, 'Fig3_clusters_AGNES_GRAPH')


# ------------------------------------------------------------------ Fig 4: what the clusters mean
def fig_meaning():
    q = rd('cluster_vs_dynamical_quantities.csv')
    prof = rd('cluster_dynamical_profiles.csv')
    disp = {'K_zz_rowsum': r'$K_{zz}$ row sum', 'm_star': r'$m^*$ (input)', 'p_star': r'$p^*$ (input)',
            'n_star': r'$n^*$ (input)', 'damping_ratio': 'damping ratio', 'tau_relax': r'relaxation time $\tau$',
            'basin_margin': 'distance to saddle', 'K_yy_rowsum': r'$K_{yy}$ row sum', 'lead_im': r'Im $\lambda$',
            'd': 'd (control)', 'e': 'e (control)', 'f': 'f (control)'}
    qa = q[q.method == 'agnes'].set_index('quantity').eta2
    qg = q[q.method == 'graph'].set_index('quantity').eta2
    order = [k for k in qa.sort_values().index if k in disp]
    fig = plt.figure(figsize=(7.2, 3.6))
    gs = GridSpec(2, 2, width_ratios=[1.45, 1], hspace=0.35, wspace=0.62)
    ax = fig.add_subplot(gs[:, 0])
    y = np.arange(len(order)); h = 0.38
    for i, k in enumerate(order):
        hatch = '////' if k in ('m_star', 'n_star', 'p_star') else None
        ax.barh(i + h / 2, qg[k], h, color=C_GR, hatch=hatch, edgecolor='white', lw=0)
        ax.barh(i - h / 2, qa[k], h, color=C_AG, hatch=hatch, edgecolor='white', lw=0)
    ax.axvline(0.86, color=INK2, lw=0.9, ls=':')
    ax.text(0.855, -0.95, 'four equal-count bins of a\nnormal variable: 0.86', fontsize=6.6, color=INK2,
            ha='right', va='center')
    ax.set_yticks(y); ax.set_yticklabels([disp[k] for k in order]); ax.set_xlim(0, 1)
    ax.set_xlabel(r'share of variance explained by cluster ($\eta^2$)')
    ax.set_ylim(-1.5, len(order) - 0.4)
    from matplotlib.patches import Patch
    ax.legend(handles=[Line2D([], [], color=C_AG, lw=5, label='AGNES'), Line2D([], [], color=C_GR, lw=5, label='GRAPH'),
                       Patch(facecolor='#dddddd', edgecolor='#888888', hatch='////', label='clustering input\n(circular)')],
              loc='center right', bbox_to_anchor=(0.80, 0.30), fontsize=6.8)
    ax.grid(axis='y', visible=False)
    ax.set_title('Clusters vs. node properties'); panel(ax, 'a', dx=-0.52)
    for j, (col, ttl) in enumerate([('K_zz_rowsum', r'$K_{zz}$ row sum'), ('K_yy_rowsum', r'$K_{yy}$ row sum')]):
        ax = fig.add_subplot(gs[j, 1])
        for mth, cmap, colr, off in [('agnes', map_a, C_AG, -0.11), ('graph', map_g, C_GR, 0.11)]:
            p = prof[prof.method == mth].copy()
            p['c'] = p.cluster.map(cmap); p = p.sort_values('c')
            ax.errorbar(p.c + off, p[col + '_mean'], yerr=p[col + '_sd'], fmt='o', ms=4.5, color=colr,
                        capsize=2, lw=1.1, label=mth.upper())
        ax.set_xticks(range(4)); ax.set_xticklabels(CNAME); ax.set_ylabel(ttl + ' (mean ± SD)')
        if j == 0:
            ax.set_xticklabels([])
            ax.set_title('Cluster means')
        panel(ax, 'bc'[j], dx=-0.3)
    save(fig, 'Fig4_cluster_interpretation')


# ------------------------------------------------------------------ Fig 5: method comparison
def fig_methods():
    rel = rd('comparative_reliability_results.csv')
    st = rd('comparative_reliability_stats.csv').set_index('metric')
    kg = rd('k_grid_check_stability.csv')
    ks = rd('k_sensitivity.csv')
    fig = plt.figure(figsize=(7.2, 2.9))
    gs = GridSpec(1, 3, width_ratios=[0.8, 1.2, 1.2], wspace=0.38)
    ax = fig.add_subplot(gs[0])
    a = rel[rel.method == 'agnes'].set_index('run').silhouette; g = rel[rel.method == 'graph'].set_index('run').silhouette
    for r_ in a.index:
        ax.plot([0, 1], [a[r_], g[r_]], color='#b9b9b9', lw=0.8, zorder=1)
    ax.scatter(np.zeros(len(a)), a, s=16, c=C_AG, zorder=3, edgecolors='white', lw=0.3)
    ax.scatter(np.ones(len(g)), g, s=16, c=C_GR, zorder=3, edgecolors='white', lw=0.3)
    ax.plot([0, 1], [a.mean(), g.mean()], color=INK, lw=2, zorder=2)
    ax.set_xlim(-0.35, 1.35); ax.set_xticks([0, 1]); ax.set_xticklabels(['AGNES', 'GRAPH'])
    ax.set_ylabel('silhouette'); ax.set_title('12 realisations')
    s = st.loc['silhouette']
    ax.set_ylim(0.345, 0.468)
    ax.text(0.5, 0.985, f'mean diff +{s.mean_diff_GRAPH_minus_AGNES:.3f}\n95% CI [{s.boot95_low:.3f}, {s.boot95_high:.3f}]\nWilcoxon p = {s.wilcoxon_p_exact:.2f}',
            transform=ax.transAxes, ha='center', va='top', fontsize=6.6, color=INK2)
    panel(ax, 'a', dx=-0.25)
    ax = fig.add_subplot(gs[1])
    ax.axvspan(3, 4, color='#eeeeee', lw=0)
    for m_, c_, nm in [('agnes', C_AG, 'AGNES'), ('graph', C_GR, 'GRAPH')]:
        d = kg[kg.method == m_]
        ax.fill_between(d.k, d.stability_mean - d.stability_sd, d.stability_mean + d.stability_sd, color=c_, alpha=0.14, lw=0)
        ax.plot(d.k, d.stability_mean, color=c_, marker='o', ms=3, label=nm)
    ax.set_xlabel('number of clusters k'); ax.set_ylabel('subsample stability (ARI)')
    ax.set_title('Choice of k'); ax.legend(loc='upper right'); ax.set_xticks([2, 4, 8, 12, 16, 20, 24])
    ax.text(4.3, 0.37, 'k = 3–4', ha='left', va='center', fontsize=6.8, color=INK2)
    ax.set_ylim(0.34, 1.05)
    panel(ax, 'b', dx=-0.2)
    ax = fig.add_subplot(gs[2])
    ax.axvspan(3, 4, color='#eeeeee', lw=0)
    for m_, c_, nm in [('agnes', C_AG, 'AGNES'), ('graph', C_GR, 'GRAPH')]:
        d = ks[(ks.method == m_) & (ks.is_default)]
        ax.plot(d.k, d.silhouette, color=c_, marker='o', ms=3, label=nm)
    ax.set_xlabel('number of clusters k'); ax.set_ylabel('silhouette'); ax.set_title('Silhouette vs. k')
    ax.set_xticks([2, 4, 8, 12, 16, 20, 24]); ax.set_xlim(2.5, 24.5)
    ax.legend(loc='upper right')
    panel(ax, 'c', dx=-0.2)
    save(fig, 'Fig5_method_comparison_k_selection')


# ------------------------------------------------------------------ Fig 6: null models and baselines
def fig_null_baselines():
    nm = rd('null_model_comparison.csv'); nm = nm[nm.metric == 'silhouette']
    bl = rd('baseline_methods_comparison.csv')
    fig = plt.figure(figsize=(8.0, 3.3))
    ax = fig.add_axes([0.175, 0.30, 0.275, 0.60])
    rows = [('Gaussian (same mean/cov as Z)', 'Gaussian'), ('feature permutation', 'Permutation')]
    yy = 0; ticks = []; labs = []
    for nul, nlab in rows[::-1]:
        for m_, c_, mn in [('graph', C_GR, 'GRAPH'), ('agnes', C_AG, 'AGNES')]:
            d = nm[(nm.null_model == nul) & (nm.method == m_)].iloc[0]
            ax.hlines(yy, d.null_mean - 1.96 * d.null_sd, d.null_mean + 1.96 * d.null_sd, color='#c9c9c9', lw=5, zorder=1)
            ax.plot(d.null_mean, yy, '|', color=INK, ms=9, zorder=2)
            ax.scatter(d.observed, yy, marker='D', s=34, c=c_, edgecolors='white', lw=0.5, zorder=3)
            ax.text(0.585, yy, f'z = {d.z_score:.1f}', va='center', ha='right', fontsize=6.8, color=INK2)
            ticks.append(yy); labs.append(f'{nlab} · {mn}')
            yy += 1
        yy += 0.6
    ax.set_yticks(ticks); ax.set_yticklabels(labs, fontsize=7)
    ax.set_xlim(0.18, 0.59); ax.set_ylim(-0.6, yy - 1.0); ax.set_xlabel('silhouette'); ax.grid(axis='y', visible=False)
    ax.set_title('Observed vs. null data')
    ax.legend(handles=[Line2D([], [], marker='D', ls='', color=INK2, label='observed (colour = method)'),
                       Line2D([], [], color='#c9c9c9', lw=5, label='null mean ± 1.96 SD')],
              loc='upper center', fontsize=6.4, bbox_to_anchor=(0.45, -0.20), ncol=1, frameon=False)
    panel(ax, 'a', dx=-0.62)
    order = ['k-means (k-means++)', 'GRAPH (Ng-Jordan-Weiss)', 'AGNES (Ward)', 'Gaussian mixture (k=4)',
             'Gaussian mixture (k by BIC = 3)', 'HDBSCAN (min_cluster_size=N/40)']
    short = ['k-means', 'GRAPH', 'AGNES', 'GMM (k = 4)', 'GMM (BIC, k = 3)', 'HDBSCAN']
    col = [C_KM, C_GR, C_AG, C_GM, C_GM, C_DN]
    ax2 = fig.add_axes([0.5875, 0.30, 0.25, 0.60]); ax3 = fig.add_axes([0.869, 0.30, 0.125, 0.60], sharey=ax2)
    for i, (o, s_, c_) in enumerate(zip(order, short, col)):
        d = bl[bl.method == o].iloc[0]
        ax2.barh(i, d.silhouette, color=c_, height=0.62)
        extra = f'  k={int(d.n_clusters)}' + (f', {int(d.n_noise_points)} noise' if d.n_noise_points > 0 else '')
        ax2.text(d.silhouette + 0.008, i, f'{d.silhouette:.2f}{extra}', va='center', fontsize=6.4)
        if 'GRAPH' not in o:
            ax3.barh(i, d.ARI_vs_GRAPH, color=c_, height=0.62)
            ax3.text(d.ARI_vs_GRAPH + 0.02, i, f'{d.ARI_vs_GRAPH:.2f}', va='center', fontsize=6.4)
    d = bl[bl.method.str.startswith('DBSCAN')].iloc[0]
    ax2.text(0.008, len(order), '1 cluster + 8 noise: no silhouette', va='center', fontsize=6.4, color=INK2)
    ax3.text(0.02, len(order), f'{d.ARI_vs_GRAPH:.2f}', va='center', fontsize=6.4)
    ax2.set_yticks(range(len(order) + 1)); ax2.set_yticklabels(short + ['DBSCAN'], fontsize=7)
    ax2.set_ylim(len(order) + 0.6, -0.6)
    ax2.set_xlim(0, 0.8); ax2.set_xticks([0, 0.2, 0.4, 0.6]); ax2.set_xlabel('silhouette'); ax2.set_title('Baseline methods')
    ax3.set_xlim(0, 1.2); ax3.set_xticks([0, 0.5, 1.0]); ax3.set_xlabel('ARI vs. GRAPH')
    ax3.tick_params(left=False, labelleft=False)
    for a_ in (ax2, ax3):
        a_.grid(axis='y', visible=False)
    panel(ax2, 'b', dx=-0.52)
    panel(ax3, 'c', dx=-0.12)
    fig.text(0.175, 0.015, 'Null tests: p \u2264 0.005 (Gaussian, 200 surrogates) and p \u2264 0.010 (permutation, 100): both at the p-value floor.',
             fontsize=6.2, color=INK2, ha='left')
    save(fig, 'Fig6_null_models_baselines')


# ------------------------------------------------------------------ Fig 7: known-structure benchmark
def fig_known():
    kr = rd('known_structure_benchmarks_runs.csv')
    pl = kr[kr.benchmark == 'planted ODE groups'].copy(); pl['noise'] = pl.noise.astype(float)
    sl = kr[kr.benchmark.str.startswith('Stuart')]
    noises = sorted(pl.noise.unique()); xpos = {n: i for i, n in enumerate(noises)}
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2))
    rng = np.random.default_rng(3)
    meth = [('agnes', C_AG, 'AGNES', -0.12), ('graph', C_GR, 'GRAPH', 0.0), ('kmeans', C_KM, 'k-means', 0.12)]
    ax = axs[0, 0]
    for m_, c_, nm, off in meth:
        col = f'ARI_truth_{m_}_kG'
        mean = pl.groupby('noise')[col].mean()
        ax.plot([xpos[n] + off for n in mean.index], mean.values, color=c_, lw=1.2, label=nm)
        ax.scatter([xpos[n] + off for n in pl.noise], pl[col], s=16, c=c_, edgecolors='white', lw=0.3, zorder=3)
    ax.set_xticks(range(len(noises))); ax.set_xticklabels([str(n) for n in noises]); ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel('noise level'); ax.set_ylabel('ARI vs. planted groups'); ax.set_title('Known number of groups (k = 3)')
    ax.legend(loc='lower left'); panel(ax, 'a', dx=-0.16)
    ax = axs[0, 1]
    for m_, c_, nm, off in meth[:2]:
        col = f'ARI_truth_{m_}_kstar'
        mean = pl.groupby('noise')[col].mean()
        ax.plot([xpos[n] + off for n in mean.index], mean.values, color=c_, lw=1.2, label=nm)
        ax.scatter([xpos[n] + off for n in pl.noise], pl[col], s=16, c=c_, edgecolors='white', lw=0.3, zorder=3)
    wrong = sorted([(xpos[r.noise], r.ARI_truth_graph_kstar, int(r.k_star_by_stability))
                    for _, r in pl.iterrows() if r.k_star_by_stability != 3], key=lambda t: (t[0], t[1]))
    groups = []
    for x_, y_, k_ in wrong:
        if groups and groups[-1][0] == x_ and abs(groups[-1][1][-1] - y_) < 0.14:
            groups[-1][1].append(y_); groups[-1][2].append(k_)
        else:
            groups.append([x_, [y_], [k_]])
    for x_, ys, ks_ in groups:
        left = (x_ == 1)
        ax.text(x_ + (-0.2 if left else 0.2), float(np.mean(ys)), 'k* = ' + ', '.join(str(k) for k in ks_),
                fontsize=6.2, color=INK2, va='center', ha='right' if left else 'left')
    ax.set_xlim(-0.3, 3.75)
    ax.set_xticks(range(len(noises))); ax.set_xticklabels([str(n) for n in noises]); ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel('noise level'); ax.set_ylabel('ARI vs. planted groups')
    ax.set_title('k chosen by subsample stability'); ax.legend(loc='lower left'); panel(ax, 'b', dx=-0.16)
    ax = axs[1, 0]
    mk = {0.02: 'o', 0.1: 's', 0.2: '^', 0.4: 'D'}
    for n, mkr in mk.items():
        d = pl[pl.noise == n]
        ax.scatter(d.silhouette_agnes_kG, d.ARI_truth_agnes_kG, marker=mkr, s=34, c=C_AG, edgecolors=INK, lw=0.4,
                   label=f'noise {n}')
    ax.set_xlabel('silhouette (AGNES, true k)'); ax.set_ylabel('ARI vs. planted groups')
    ax.set_title('Silhouette is not a validity measure'); ax.set_ylim(-0.05, 1.05); ax.set_xlim(0.3, 1.0)
    ax.legend(loc='lower right', fontsize=6.6, ncol=1)
    panel(ax, 'c', dx=-0.16)
    ax = axs[1, 1]
    seeds = sorted(sl.seed.unique()); w = 0.24
    for j, (m_, c_, nm, off) in enumerate(meth):
        vals = [sl[sl.seed == s_][f'ARI_truth_{m_}_kG'].iloc[0] for s_ in seeds]
        ax.bar(np.arange(len(seeds)) + (j - 1) * w, vals, w * 0.92, color=c_, label=nm)
        for i, v in enumerate(vals):
            ax.text(i + (j - 1) * w, v + 0.02, f'{v:.2f}', ha='center', fontsize=6.2)
    ax.set_xticks(range(len(seeds)))
    ax.set_xticklabels([f'seed {s_}\n(k* = {int(sl[sl.seed == s_].k_star_by_stability.iloc[0])})' for s_ in seeds])
    ax.set_ylim(0, 1.32); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_ylabel('ARI vs. planted groups'); ax.grid(axis='x', visible=False)
    ax.set_title('Stuart–Landau frequency groups'); ax.legend(loc='upper center', fontsize=6.6, ncol=3, frameon=False)
    panel(ax, 'd', dx=-0.16)
    fig.tight_layout(h_pad=1.5, w_pad=1.5)
    save(fig, 'Fig7_known_structure_benchmarks')


if __name__ == '__main__':
    import sys
    todo = sys.argv[1:] or ['trajectories', 'stability', 'clusters', 'meaning', 'methods', 'null', 'known']
    fn = dict(trajectories=fig_trajectories, stability=fig_stability, clusters=fig_clusters, meaning=fig_meaning,
              methods=fig_methods, null=fig_null_baselines, known=fig_known)
    for t in todo:
        fn[t]()
