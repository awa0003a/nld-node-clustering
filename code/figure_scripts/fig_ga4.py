from common import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, FancyArrow, Rectangle, Circle, Polygon, Ellipse

r = results()
D = r['trajectory_data']['data']; t = r['trajectory_data']['time_points']
reps = []
for c in range(4):
    idx = np.where(ca == c)[0]; med = np.median(fp.tau_relax[idx])
    reps.append(idx[np.argmin(np.abs(fp.tau_relax[idx] - med))])

W, H = 7.48, 5.91
fig = plt.figure(figsize=(W, H))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis('off'); bg.grid(False)

SLATE, SLATE_L, CARD, EDGE = '#34455f', '#e8ecf3', '#fbfbfd', '#cfd5e0'
GOOD, BAD = '#17603c', '#8a3a1b'

def rbox(x, y, w, h, fc=CARD, ec=EDGE, lw=0.8, r=0.07, z=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z); bg.add_patch(p); return p

def T(x, y, s, size=6.2, color=INK, ha='left', va='center', **k):
    return bg.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, zorder=6, **k)

def inset(x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H]); a.grid(False); a.patch.set_alpha(0)
    a.tick_params(labelsize=5.3, length=2, pad=1.5, width=0.5)
    for s in a.spines.values(): s.set_linewidth(0.5)
    return a

# ---------------------------------------------------------------- icon library (line art, drawn in figure coords)
def L(xs, ys, c='white', lw=0.9, z=7, **k):
    bg.plot(xs, ys, color=c, lw=lw, zorder=z, solid_capstyle='round', solid_joinstyle='round', **k)

def ic_nodes(cx, cy, s, c='white'):          # three independent nodes
    for dx, dy in [(-0.55, 0.35), (0.55, 0.35), (0, -0.5)]:
        bg.add_patch(Circle((cx + dx * s, cy + dy * s), 0.33 * s, fc='none', ec=c, lw=0.9, zorder=7))
        bg.add_patch(Circle((cx + dx * s, cy + dy * s), 0.08 * s, fc=c, ec='none', zorder=7))
def ic_wave(cx, cy, s, c='white'):           # damped oscillation
    x = np.linspace(-1, 1, 60); y = np.exp(-1.3 * (x + 1)) * np.cos(7 * x + 0.2) * 0.9
    L(cx + x * s, cy + y * s, c)
    L([cx - s, cx + s], [cy - 0.9 * s] * 2, c, 0.6)
def ic_grid(cx, cy, s, c='white'):           # feature table
    for i in range(3):
        for j in range(3):
            bg.add_patch(Rectangle((cx + (j - 1.5) * 0.66 * s + 0.04 * s, cy + (1 - i) * 0.66 * s - 0.5 * s + 0.04 * s), 0.58 * s, 0.58 * s,
                                   fc=c if (i, j) == (0, 0) else 'none', ec=c, lw=0.7, zorder=7))
def ic_pca(cx, cy, s, c='white'):            # axes + data cloud
    L([cx - s, cx - s, cx + s], [cy + s, cy - s, cy - s], c, 0.9)
    rng = np.random.RandomState(3)
    for k in range(7):
        u = -0.6 + 1.5 * k / 6; bg.add_patch(Circle((cx + u * s * 0.9, cy + (u * 0.8 + rng.uniform(-.2, .2)) * s * 0.9), 0.1 * s, fc=c, ec='none', zorder=7))
def ic_clusters(cx, cy, s, c='white'):       # two groups
    for (dx, dy) in [(-0.5, 0.35), (0.55, -0.35)]:
        bg.add_patch(Ellipse((cx + dx * s, cy + dy * s), 1.1 * s, 0.9 * s, fc='none', ec=c, lw=0.8, zorder=7))
        for (ex, ey) in [(-0.2, 0.1), (0.15, 0.15), (0.0, -0.15)]:
            bg.add_patch(Circle((cx + (dx + ex) * s, cy + (dy + ey) * s), 0.09 * s, fc=c, ec='none', zorder=7))
def ic_shield(cx, cy, s, c='white'):
    pts = [(0, 1), (0.9, 0.65), (0.8, -0.2), (0, -1), (-0.8, -0.2), (-0.9, 0.65), (0, 1)]
    L([cx + a * s for a, b in pts], [cy + b * s for a, b in pts], c, 0.9)
    L([cx - 0.4 * s, cx - 0.05 * s, cx + 0.45 * s], [cy + 0.0 * s, cy - 0.35 * s, cy + 0.4 * s], c, 1.1)

# F-tile icons (dark ink on light disc)
def ic_null(cx, cy, s, c=SLATE):
    x = np.linspace(-1, 1, 60); y = 1.5 * np.exp(-(x / 0.42) ** 2) - 0.75
    L(cx + x * s, cy + y * s, c, 0.9); L([cx - s, cx + s], [cy - 0.75 * s] * 2, c, 0.6)
    L([cx + 0.72 * s] * 2, [cy - 0.75 * s, cy + 0.25 * s], C_GR, 0.9)
    bg.add_patch(Circle((cx + 0.72 * s, cy + 0.32 * s), 0.14 * s, fc=C_GR, ec='none', zorder=7))
def ic_bars(cx, cy, s, c=SLATE):
    for i, (h, col) in enumerate([(0.9, '#9aa6bb'), (1.4, C_GR), (1.3, C_KM)]):
        bg.add_patch(Rectangle((cx + (i - 1.5) * 0.62 * s + 0.06 * s, cy - 0.8 * s), 0.5 * s, h * s, fc=col, ec='none', zorder=7))
    L([cx - s, cx + s], [cy - 0.8 * s] * 2, c, 0.6)
def ic_repeat(cx, cy, s, c=SLATE):
    th = np.linspace(np.pi * 0.15, np.pi * 1.75, 50); L(cx + 0.8 * s * np.cos(th), cy + 0.8 * s * np.sin(th), c, 1.0)
    e = (cx + 0.8 * s * np.cos(th[-1]), cy + 0.8 * s * np.sin(th[-1]))
    bg.add_patch(Polygon([(e[0] - 0.3 * s, e[1] + 0.12 * s), (e[0] + 0.28 * s, e[1] + 0.25 * s), (e[0] + 0.12 * s, e[1] - 0.35 * s)], fc=c, ec='none', zorder=7))
    bg.text(cx, cy, '12', fontsize=5.0, fontweight='bold', color=c, ha='center', va='center', zorder=8)
def ic_groups(cx, cy, s, c=SLATE):
    for (dx, dy), col in zip([(-0.55, 0.45), (0.55, 0.45), (0, -0.55)], [CL[1], CL[2], CL[3]]):
        for (ex, ey) in [(-0.17, 0.0), (0.17, 0.0), (0, 0.17), (0, -0.17)]:
            bg.add_patch(Circle((cx + (dx + ex) * s, cy + (dy + ey) * s), 0.11 * s, fc=col, ec='none', zorder=7))
        bg.add_patch(Circle((cx + dx * s, cy + dy * s), 0.4 * s, fc='none', ec=c, lw=0.5, ls=(0, (2, 1.5)), zorder=7))
def ic_sliders(cx, cy, s, c=SLATE):
    for yy, xx in [(0.6, -0.3), (0, 0.45), (-0.6, -0.05)]:
        L([cx - s, cx + s], [cy + yy * s] * 2, c, 0.7)
        bg.add_patch(Circle((cx + xx * s, cy + yy * s), 0.2 * s, fc='white', ec=C_AG, lw=1.0, zorder=8))
def ic_lens(cx, cy, s, c=SLATE):
    bg.add_patch(Circle((cx - 0.15 * s, cy + 0.15 * s), 0.62 * s, fc='none', ec=c, lw=1.0, zorder=7))
    L([cx + 0.3 * s, cx + 0.95 * s], [cy - 0.3 * s, cy - 0.95 * s], c, 1.4)
    for i, h in enumerate([0.55, 0.38, 0.15]):
        bg.add_patch(Rectangle((cx - 0.5 * s + i * 0.3 * s, cy - 0.15 * s), 0.18 * s, h * s * 0.9, fc=C_GR if i < 2 else '#9aa6bb', ec='none', zorder=7))

def disc_icon(cx, cy, fn, R=0.19, fc=SLATE_L):
    bg.add_patch(Circle((cx, cy), R, fc=fc, ec='none', zorder=6)); fn(cx, cy, R * 0.62)

def status_icon(cx, cy, kind, col, R=0.17):
    bg.add_patch(Circle((cx, cy), R, fc=col, ec='none', zorder=6))
    if kind == 'check': L([cx - .08, cx - .02, cx + .09], [cy + 0.0, cy - .065, cy + .07], 'white', 1.6)
    if kind == 'eq': L([cx - .08, cx + .08], [cy + .035] * 2, 'white', 1.6); L([cx - .08, cx + .08], [cy - .035] * 2, 'white', 1.6)
    if kind == 'cross': L([cx - .065, cx + .065], [cy - .065, cy + .065], 'white', 1.6); L([cx - .065, cx + .065], [cy + .065, cy - .065], 'white', 1.6)

def card(x, y, w, h, letter, title, sub=None, icon=None):
    rbox(x, y, w, h, fc=CARD, ec=EDGE, lw=0.8)
    hh = 0.28
    bg.add_patch(FancyBboxPatch((x, y + h - hh), w, hh, boxstyle='round,pad=0,rounding_size=0.07', fc=SLATE, ec=SLATE, lw=0, zorder=2))
    bg.add_patch(Rectangle((x, y + h - hh), w, 0.12, fc=SLATE, ec='none', zorder=2))
    bg.add_patch(Circle((x + 0.17, y + h - hh / 2), 0.1, fc='white', ec='none', zorder=3))
    bg.text(x + 0.17, y + h - hh / 2 - 0.005, letter, fontsize=7.4, fontweight='bold', color=SLATE, ha='center', va='center', zorder=4)
    bg.text(x + 0.34, y + h - hh / 2, title, fontsize=7.6, fontweight='bold', color='white', ha='left', va='center', zorder=4)
    if sub: bg.text(x + w - (0.42 if icon else 0.09), y + h - hh / 2, sub, fontsize=5.7, color='#dfe5f0', ha='right', va='center', zorder=4)
    if icon: icon(x + w - 0.22, y + h - hh / 2, 0.085)
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.07', fc='none', ec='black', lw=1.1, zorder=9))

def chev(x0, x1, y, col=SLATE):          # horizontal block arrow
    bg.add_patch(FancyArrow(x0, y, x1 - x0, 0, width=0.085, head_width=0.22, head_length=0.12, length_includes_head=True, fc=col, ec='none', zorder=5))
def vchev(x, y0, y1, col=SLATE):
    bg.add_patch(FancyArrow(x, y0, 0, y1 - y0, width=0.085, head_width=0.22, head_length=0.12, length_includes_head=True, fc=col, ec='none', zorder=5))

m0, g = 0.12, 0.3
rg = 0.27
h1, h2, h3, h4 = 1.80, 1.85, 1.36, 0.60
y4 = 0.12; y3 = 0.12; y2 = y3 + h3 + rg; y1 = y2 + h2 + rg
avail = W - 2 * m0
# =============================================================== Row 1: A -> B -> C
wA, wB = 2.38, 2.30; wC = avail - wA - wB - 2 * g
xA = m0; xB = xA + wA + g; xC = xB + wB + g
card(xA, y1, wA, h1, 'A', 'Node model', 'N = 360', ic_nodes)
T(xA + 0.1, y1 + 1.36, r'$\dot m_i=-n_i-p_i+k^{z}_i(\alpha-m_i)$', 6.3)
T(xA + 0.1, y1 + 1.13, r'$\dot n_i=m_i+d_i\,n_i+k^{y}_i(\beta-n_i)$', 6.3)
T(xA + 0.1, y1 + 0.90, r'$\dot p_i=e_i-f_i\,p_i+m_i\,p_i+k^{z}_i(\gamma-p_i)$', 6.3)
T(xA + 0.1, y1 + 0.66, r'$k^{z}_i=\sum_j K^{zz}_{ij},\;k^{y}_i=\sum_j K^{yy}_{ij}$', 5.7, INK2)
T(xA + 0.1, y1 + 0.47, r'$d\sim N(0,0.1)$,  $e,f\sim N(1,0.1)$', 5.7, INK2)
rbox(xA + 0.08, y1 + 0.07, wA - 0.16, 0.27, fc='#fdf4ee', ec='#f0d3c0', r=0.05, z=2)
T(xA + wA / 2, y1 + 0.205, 'independent nodes: $K$ acts only via row sums', 5.6, '#8a4a20', ha='center')
chev(xA + wA + 0.03, xB - 0.03, y1 + h1 / 2)

card(xB, y1, wB, h1, 'B', 'Dynamics', 'LSODA, T = 25', ic_wave)
a = inset(xB + 0.34, y1 + 0.52, 0.86, 0.85)
for c, nd in enumerate(reps):
    a.plot(t, D[:, nd, 0], color=CL[c], lw=0.9)
    a.axhline(fp[['m_star']].values[nd, 0], color=CL[c], lw=0.5, ls=(0, (2, 2)))
a.set_xlim(0, 12); a.set_xlabel('time', fontsize=5.5, labelpad=0.5); a.set_ylabel('m(t)', fontsize=5.5, labelpad=0.5)
a2 = inset(xB + 1.42, y1 + 0.52, 0.80, 0.85)
for c in range(4):
    mk = ca == c
    for s_ in (1, -1):
        a2.scatter(fp.eig_re2[mk], s_ * fp.lead_im[mk], s=2.2, c=CL[c], marker=MK[c], linewidths=0)
    a2.scatter(fp.eig_re1[mk], np.zeros(mk.sum()), s=2.2, c=CL[c], marker=MK[c], linewidths=0)
a2.axvline(0, color=INK, lw=0.8); a2.set_xlim(-3.1, 0.5); a2.set_ylim(-1.5, 1.5); a2.set_yticks([-1, 0, 1]); a2.set_xticks([-3, -2, -1, 0])
a2.set_xlabel(r'Re $\lambda$', fontsize=5.5, labelpad=0.5); a2.set_ylabel(r'Im $\lambda$', fontsize=5.5, labelpad=0.5)
T(xB + 0.1, y1 + 0.14, 'per node: 1 stable focus + 1 saddle,  $\\tau$ = 0.56–1.46', 5.7, INK2)
chev(xB + wB + 0.03, xC - 0.03, y1 + h1 / 2)

card(xC, y1, wC, h1, 'C', 'Features', 't = 19–25', ic_grid)
gx, gy, cw, ch = xC + 0.2, y1 + 0.66, 0.118, 0.19
for rr, lb in enumerate(['m', 'n', 'p']):
    T(gx - 0.03, gy + (2 - rr) * (ch + 0.03) + ch / 2, lb, 5.6, INK2, ha='right')
    for cc in range(12):
        bg.add_patch(Rectangle((gx + cc * (cw + 0.01), gy + (2 - rr) * (ch + 0.03)), cw, ch, fc=C_AG if cc == 0 else '#dfe3ea', ec='white', lw=0.4, zorder=3))
T(gx, gy + 3 * (ch + 0.03) + 0.06, '3 variables × 12 statistics = 36', 5.8, INK)
bg.add_patch(Rectangle((gx, gy + (2 - 2) * (ch + 0.03) - 0.04), 0.001, 0.001, fc='none'))
bg.add_patch(Circle((gx + 0.06, y1 + 0.5), 0.055, fc=C_AG, ec='none', zorder=4))
T(gx + 0.17, y1 + 0.5, 'only the 3 means vary', 5.9, C_AG, weight='bold')
T(gx + 0.17, y1 + 0.3, '33 are numerical noise', 5.6, INK2)
T(gx + 0.17, y1 + 0.14, '(fixed-point rule → 0)', 5.4, INK2)

# =============================================================== Row 2: D -> E
wD = 2.0; wE = avail - wD - g
xD = m0; xE = xD + wD + g
# elbow connector C -> D
yc = y1 - 0.09
xs_c = xC + wC / 2; xs_d = xD + wD / 2
bg.plot([xs_c, xs_c, xs_d], [y1, yc, yc], color=SLATE, lw=2.0, zorder=5, solid_capstyle='butt', solid_joinstyle='round')
bg.add_patch(FancyArrow(xs_d, yc, 0, -(yc - (y2 + h2)) + 0.0, width=0.0, head_width=0.2, head_length=0.12, length_includes_head=True, fc=SLATE, ec=SLATE, lw=2.0, zorder=5))
card(xD, y2, wD, h2, 'D', 'Shared 2-D space', None, ic_pca)
T(xD + 0.1, y2 + 1.38, 'StandardScaler → PCA', 6.1, INK, weight='bold')
T(xD + 0.1, y2 + 1.2, '97.6 % variance · $Z\\in\\mathbb{R}^{360\\times2}$', 5.8, INK2)
a = inset(xD + 0.32, y2 + 0.42, 1.46, 0.68)
for c in range(4):
    mk = ca == c; a.scatter(Z[mk, 0], Z[mk, 1], s=2.8, c=CL[c], marker=MK[c], linewidths=0)
a.set_xlabel('PC 1', fontsize=5.5, labelpad=0.5); a.set_ylabel('PC 2', fontsize=5.5, labelpad=0.5); a.set_xticks([-2, 0, 2]); a.set_yticks([-2, 0, 2])
for c in range(4):
    bg.add_patch(Circle((xD + 0.32 + c * 0.32 + 0.03, y2 + 0.15), 0.035, fc=CL[c], ec=INK, lw=0.3, zorder=7))
    T(xD + 0.32 + c * 0.32 + 0.09, y2 + 0.15, CNAME[c], 5.4, INK2)
T(xD + 0.1, y2 + 0.15, '', 5)
T(xD + wD - 0.08, y2 + 0.15, 'fast→slow', 5.0, INK2, ha='right')
chev(xD + wD + 0.03, xE - 0.03, y2 + h2 / 2)

card(xE, y2, wE, h2, 'E', 'Two clusterings, same k', 'k* = 4  (subsample stability)', ic_clusters)
cw_ = 1.55
sil = {'AGNES': 0.392, 'GRAPH': 0.422}
for k_, (lab_, nm, c0, desc) in enumerate([(ca, 'AGNES', C_AG, 'Ward linkage'), (cg, 'GRAPH', C_GR, 'NJW spectral')]):
    x0 = xE + 0.1 + k_ * (cw_ + 1.55 + 0.15)
    rbox(x0, y2 + 0.1, cw_, 1.42, fc='white', ec=c0, lw=1.1, r=0.05, z=2)
    T(x0 + 0.09, y2 + 1.39, nm, 7.2, c0, weight='bold'); T(x0 + cw_ - 0.08, y2 + 1.39, desc, 5.5, INK2, ha='right')
    a = inset(x0 + 0.1, y2 + 0.36, cw_ - 0.2, 0.82)
    T(x0 + cw_ / 2, y2 + 0.21, f'silhouette  {sil[nm]:.2f}', 6.0, INK, weight='bold', ha='center')
    for c in range(4):
        mk = lab_ == c; a.scatter(Z[mk, 0], Z[mk, 1], s=2.4, c=CL[c], marker=MK[c], linewidths=0)
    a.set_xticks([]); a.set_yticks([])
cm = np.zeros((4, 4), int)
for i, j in zip(ca, cg): cm[i, j] += 1
hx = xE + 0.1 + cw_ + 0.27
ax_h = inset(hx, y2 + 0.38, 0.98, 0.78)
ax_h.imshow(cm, cmap='Blues', vmin=0, vmax=160)
for i in range(4):
    for j in range(4): ax_h.text(j, i, cm[i, j], ha='center', va='center', fontsize=4.9, color='white' if cm[i, j] > 90 else INK)
ax_h.set_xticks(range(4)); ax_h.set_xticklabels(CNAME, fontsize=4.8); ax_h.set_yticks(range(4)); ax_h.set_yticklabels(CNAME, fontsize=4.8)
for s_ in ax_h.spines.values(): s_.set_visible(False)
ax_h.set_xlabel('GRAPH', fontsize=5.4, labelpad=1, color=C_GR, fontweight='bold'); ax_h.set_ylabel('AGNES', fontsize=5.4, labelpad=1, color=C_AG, fontweight='bold')
# agreement badge between the two method boxes
bx = hx + 0.49
rbox(bx - 0.5, y2 + 1.27, 1.0, 0.24, fc='#eef3fb', ec='#c9d6ec', r=0.1, z=3)
T(bx, y2 + 1.39, 'ARI 0.76 · 91.4 % match', 5.5, INK, ha='center', weight='bold')
vchev(W / 2, y2 - 0.01, y3 + h3 + 0.01)
T(W / 2 + 0.17, y3 + h3 + rg / 2, 'validate', 5.8, SLATE, weight='bold')

# =============================================================== Row 3: validation battery (icons + one number each)
card(m0, y3, avail, h3, 'F', 'Validation battery', 'six tests', ic_shield)
items = [
    (ic_null, 'Null models', 'silhouette\nz = 3.1 – 16'),
    (ic_bars, 'Baselines', 'k-means 0.43\n≈ GRAPH 0.42'),
    (ic_repeat, 'Reliability', 'Δ sil. +0.010\np = 0.15'),
    (ic_groups, 'Known groups', 'silhouette\n≠ ARI'),
    (ic_sliders, 'Sensitivity', 'N = 60 – 720\nα, β, γ, window'),
    (ic_lens, 'Interpretation', 'η² (K$_{zz}$)\n0.88 / 0.90'),
]
n_ = len(items); pad = 0.1; gp = 0.07
tw_ = (avail - 2 * pad - (n_ - 1) * gp) / n_; th_ = h3 - 0.28 - 0.14
for i, (fn, ttl, val) in enumerate(items):
    cx = m0 + pad + i * (tw_ + gp); cy = y3 + 0.07
    rbox(cx, cy, tw_, th_, fc='white', ec=EDGE, r=0.05, z=2)
    disc_icon(cx + tw_ / 2, cy + th_ - 0.27, fn, R=0.2)
    T(cx + tw_ / 2, cy + th_ - 0.57, ttl, 6.5, SLATE, weight='bold', ha='center')
    T(cx + tw_ / 2, cy + 0.2, val, 5.7, INK, ha='center', weight='bold', linespacing=1.25)
fig.savefig(OUT+'/Fig01_GA_framework_v4_500dpi.png', dpi=500, bbox_inches='tight', facecolor='white')
fig.savefig(OUT+'/Fig01_GA_framework_v4.pdf', bbox_inches='tight', facecolor='white')
