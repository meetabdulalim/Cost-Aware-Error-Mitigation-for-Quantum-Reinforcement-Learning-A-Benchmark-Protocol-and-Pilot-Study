"""Result figures generated directly from results/raw/results.jsonl (same copy rules as analyze.py)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # project root
sys.path.insert(0, str(ROOT / 'src'))
RAW, PROC, PLOTS = ROOT / 'results' / 'raw', ROOT / 'results' / 'processed', ROOT / 'results' / 'plots'
for _d in (RAW, PROC, PLOTS): _d.mkdir(parents=True, exist_ok=True)
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import gymnasium as gym
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
                     'font.size': 7, 'axes.linewidth': 0.6})
df = pd.DataFrame([json.loads(l) for l in open(RAW / 'results.jsonl')]); df['cfg'] = df.noise + '/' + df.level.astype(str)
SEEDS = sorted(df.seed.unique())
ORDER = ['none', 'zne', 'dd', 'ro', 'dd+ro+zne']; LAB = ['None', 'ZNE', 'DD', 'Read.', 'All']
COL = ['#7f7f7f', '#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd']
def get(cfg, mit): return df[(df.cfg == cfg) & (df.mit == mit)].set_index('seed').perf.reindex(SEEDS)
def full(cfg):
    o = {m: get(cfg, m) for m in ORDER}; copy = set()
    if cfg.startswith(('shot', 'coherent')): o['dd'] = o['none']; o['ro'] = o['none']; o['dd+ro+zne'] = o['zne']; copy = {'dd', 'ro', 'dd+ro+zne'}
    if cfg.startswith('incoherent'): o['ro'] = o['none']; copy = {'ro'}
    return o, copy
def ci(x): x = np.asarray(x, float); return x.mean(), stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
env = gym.make('CartPole-v1', max_episode_steps=200); env.action_space.seed(0); rr = []
for i in range(300):
    env.reset(seed=i); d = False; R = 0
    while not d:
        _, r, t, tr, _ = env.step(env.action_space.sample()); R += r; d = t or tr
    rr.append(R)
rand = np.mean(rr); base = get('none/0', 'none')
SET = [('shot/5', 'Shot\n(100 shots)'), ('coherent/10', 'Coherent\n(0.10 rad)'), ('incoherent/10', 'Incoherent\n($\\mu$=0.10)'), ('combined/0', 'Combined')]

# ---- Fig A: mean reward with 95% CI and per-seed points
fig, ax = plt.subplots(figsize=(3.45, 2.35), dpi=300); rng = np.random.default_rng(0)
w = 0.15; x0 = 0.0
bm, bh = ci(base)
ax.bar(x0, bm, 0.3, color='#4d4d4d', yerr=bh, capsize=1.5, error_kw=dict(lw=0.6), zorder=2)
ax.scatter(x0 + rng.uniform(-.06, .06, len(base)), base, s=3, c='k', zorder=3)
xt = [x0]; xl = ['Noiseless']
for gi, (cfg, name) in enumerate(SET, start=1):
    f, copy = full(cfg)
    for j, m in enumerate(ORDER):
        xc = gi + (j - 2) * w
        mean, h = ci(f[m])
        ax.bar(xc, mean, w * 0.92, color=COL[j], alpha=0.45 if m in copy else 1, hatch='////' if m in copy else None,
               edgecolor='white' if m in copy else COL[j], lw=0.3, yerr=h, capsize=1, error_kw=dict(lw=0.5), zorder=2)
        ax.scatter(xc + rng.uniform(-w * .3, w * .3, len(f[m])), f[m], s=2, c='k', zorder=3, lw=0)
    xt.append(gi); xl.append(name)
ax.axhline(rand, color='crimson', ls=':', lw=0.8, zorder=1)
ax.axhline(bm, color='#4d4d4d', ls='--', lw=0.6, zorder=1)
ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=6); ax.set_ylabel('Mean eval. reward (200-step cap)')
ax.set_ylim(0, 92)
hs = [plt.Rectangle((0, 0), 1, 1, color=COL[j]) for j in range(5)] + [plt.Rectangle((0, 0), 1, 1, fc='#bbbbbb', hatch='////', ec='white')]
from matplotlib.lines import Line2D
hs += [Line2D([0], [0], color='#4d4d4d', ls='--', lw=0.7), Line2D([0], [0], color='crimson', ls=':', lw=0.9)]
ax.legend(hs, LAB + ['copy of verified run', 'noiseless mean', 'random policy'], ncol=4, fontsize=5.3, frameon=False,
          loc='upper left', columnspacing=0.7, handlelength=1.4, labelspacing=0.3)
fig.tight_layout(pad=0.3); fig.savefig(PLOTS / 'fig_results_bars.png'); plt.close(fig)

# ---- Fig B: difference vs unmitigated with Welch 95% CI (distinct conditions only)
rows = []
for cfg, name in SET:
    f, copy = full(cfg)
    for m, lab in zip(ORDER[1:], LAB[1:]):
        if m in copy: continue
        a, b = f[m].values, f['none'].values
        d = a.mean() - b.mean(); va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        dfw = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); h = stats.t.ppf(.975, dfw) * np.sqrt(va + vb)
        p = stats.ttest_ind(a, b, equal_var=False).pvalue
        rows.append((name.replace('\n', ' '), lab, m, d, h, p, {'none': 1, 'zne': 3, 'dd': 1, 'ro': 1, 'dd+ro+zne': 3}[m], cfg))
ps = sorted((r[5], k) for k, r in enumerate(rows)); holm = {}; prev = 0
for rank, (pv, k) in enumerate(ps):
    prev = max(prev, min(1, (len(rows) - rank) * pv)); holm[k] = prev
fig, ax = plt.subplots(figsize=(3.45, 2.35), dpi=300)
for i, (name, lab, m, d, h, p, Rm, cfg) in enumerate(rows):
    y = len(rows) - 1 - i; c = COL[ORDER.index(m)]
    ax.errorbar(d, y, xerr=h, fmt='o', ms=3, color=c, elinewidth=0.8, capsize=1.5)
    ax.text(1.03, y, ('p=%.2g' % p) + (' \u2020' if holm[i] < .05 else (' *' if p < .05 else '')), fontsize=5.5, va='center', ha='left', transform=ax.get_yaxis_transform())
ax.axvline(0, color='k', lw=0.6)
ax.set_yticks(range(len(rows))); ax.set_yticklabels(['%s: %s (R=%d)' % (r[0], r[1], r[6]) for r in rows][::-1], fontsize=5.5)
ax.set_xlim(-50, 50); ax.set_xlabel('Change in reward vs. unmitigated (95% Welch CI)')
ax.set_ylim(-0.6, len(rows) - 0.1 + 0.5)
ax.text(1.03, len(rows) - 0.3 + 0.35, 'p (unadj.)', fontsize=5.5, ha='left', va='center', transform=ax.get_yaxis_transform())
fig.subplots_adjust(left=0.43, right=0.80, top=0.97, bottom=0.14); fig.savefig(PLOTS / 'fig_results_forest.png'); plt.close(fig)
print('ok', len(rows), 'rows; random=%.1f' % rand)
