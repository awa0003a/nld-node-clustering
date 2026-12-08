from common import *
from sklearn.preprocessing import StandardScaler

def fig_som():
    r = results(); W = r['som']['weights']; X = np.asarray(r['features'], float)
    Xn = StandardScaler().fit_transform(X); G = W.shape[:2]
    d = np.linalg.norm(Xn[:, None, None, :] - W[None], axis=3).reshape(len(Xn), -1)
    o = np.argsort(d, 1); b1 = np.array(np.unravel_index(o[:, 0], G)).T; b2 = np.array(np.unravel_index(o[:, 1], G)).T
    QE = d[np.arange(len(Xn)), o[:, 0]].mean(); TE = (np.abs(b1 - b2).sum(1) > 1).mean()
    # U-matrix: mean distance of each neuron's weight vector to its 4-neighbours
    U = np.zeros(G)
    for i in range(G[0]):
        for j in range(G[1]):
            nb = [(i + a, j + b) for a, b in [(1, 0), (-1, 0), (0, 1), (0, -1)] if 0 <= i + a < G[0] and 0 <= j + b < G[1]]
            U[i, j] = np.mean([np.linalg.norm(W[i, j] - W[p, q]) for p, q in nb])
    hits = np.zeros(G, int); votes = np.zeros(G + (4,), int)
    for (i, j), c in zip(b1, ca): hits[i, j] += 1; votes[i, j, c] += 1
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3))
    ax = axs[0]
    im = ax.imshow(U.T, origin='lower', cmap='Greys', interpolation='nearest')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label('distance to neighbouring neurons', fontsize=7); cb.outline.set_visible(False)
    ax.set_title('U-matrix'); ax.set_xlabel('SOM column'); ax.set_ylabel('SOM row'); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    panel(ax, 'a', dx=-0.12)
    ax = axs[1]
    ax.set_facecolor('#f7f7f7')
    for i in range(G[0]):
        for j in range(G[1]):
            if hits[i, j]:
                c = votes[i, j].argmax()
                ax.scatter(i, j, marker=MK[c], s=10 + 9 * hits[i, j], c=CL[c], edgecolors=INK, linewidths=0.35, zorder=3)
    ax.set_xlim(-0.7, G[0] - 0.3); ax.set_ylim(-0.7, G[1] - 0.3); ax.set_aspect('equal'); ax.grid(False)
    ax.set_xlabel('SOM column'); ax.set_ylabel('SOM row'); ax.set_title('Neurons with hits, by majority AGNES cluster')
    cluster_legend(ax, ca, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=6.2, columnspacing=0.8)
    ax.text(0.5, -0.43, f'marker size = number of nodes won;  quantization error {QE:.3f},  topographic error {TE:.3f}', transform=ax.transAxes,
            ha='center', fontsize=6.4, color=INK2)
    panel(ax, 'b', dx=-0.12)
    fig.tight_layout(w_pad=1.5)
    save(fig, 'FigSOM_visualisation')

if __name__ == '__main__':
    fig_som()
