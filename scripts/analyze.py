import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # project root
sys.path.insert(0, str(ROOT / 'src'))
RAW, PROC, PLOTS = ROOT / 'results' / 'raw', ROOT / 'results' / 'processed', ROOT / 'results' / 'plots'
for _d in (RAW, PROC, PLOTS): _d.mkdir(parents=True, exist_ok=True)
import json, numpy as np, pandas as pd
from scipy import stats
df = pd.DataFrame([json.loads(l) for l in open(RAW / 'results.jsonl')])
df['cfg'] = df.noise + '/' + df.level.astype(str)
SEEDS = sorted(df.seed.unique()); n = len(SEEDS)
ORDER = ['none', 'zne', 'dd', 'ro', 'dd+ro+zne']
def get(cfg, mit):
    d = df[(df.cfg == cfg) & (df.mit == mit)].set_index('seed').perf
    return d.reindex(SEEDS)
def full(cfg):
    out = {m: get(cfg, m) for m in ORDER}
    if cfg.startswith(('shot', 'coherent')):          # inert: DD/readout absent error source
        out['dd'] = out['none']; out['ro'] = out['none']; out['dd+ro+zne'] = out['zne']
    if cfg.startswith('incoherent'):                  # readout inert
        out['ro'] = out['none']
    return out
# verify that skipped runs are identical where the extra runs exist
for cfg, pairs in [('shot/5', [('dd', 'none'), ('ro', 'none'), ('dd+ro+zne', 'zne')])]:
    for a, b in pairs:
        x, y = get(cfg, a).dropna(), get(cfg, b)
        if len(x): print('verify', cfg, a, '==', b, bool(np.allclose(x.values, y.loc[x.index].values)), 'on seeds', list(x.index))
for v in json.load(open(RAW / 'verification_runs.json')): print('verify (extra run)', v)
def ci(x):
    x = np.asarray(x, float); return x.mean(), stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
base = get('none/0', 'none')
print('noiseless: %.1f +- %.1f  sd=%.1f  %s' % (*ci(base), base.std(ddof=1), base.round(1).tolist()))
import gymnasium as gym
env = gym.make('CartPole-v1', max_episode_steps=200); env.action_space.seed(0); rr = []
for i in range(300):
    env.reset(seed=i); d = False; Rw = 0
    while not d:
        _, r_, t_, tr_, _ = env.step(env.action_space.sample()); Rw += r_; d = t_ or tr_
    rr.append(Rw)
print('random policy: %.1f (SD %.1f, n=300)' % (np.mean(rr), np.std(rr)))
for cfg in ['shot/5', 'coherent/10', 'incoherent/10', 'combined/0']:
    print('between-seed SD (none)', cfg, round(get(cfg, 'none').std(ddof=1), 1))
rows = []; tests = []
for cfg in ['shot/5', 'coherent/10', 'incoherent/10', 'combined/0']:
    f = full(cfg); none = f['none']
    gap = base.mean() - none.mean(); gp = stats.ttest_ind(base, none, equal_var=False).pvalue
    print('\n%s noisy-none %.1f +- %.1f | gap %.1f Welch p=%.3f' % (cfg, *ci(none), gap, gp))
    for m in ORDER:
        x = f[m]; mean, h = ci(x)
        distinct = m != 'none' and not np.allclose(x.values, none.values)
        copy_of_zne = (m == 'dd+ro+zne' and cfg.startswith(('shot', 'coherent')))
        p = stats.ttest_ind(x, none, equal_var=False).pvalue if distinct else np.nan
        if distinct and not copy_of_zne: tests.append((cfg, m, p))
        rows.append(dict(cfg=cfg, mit=m, mean=mean, ci=h, p=p, diff=mean - none.mean(), gap=gap, gap_p=gp, seeds=x.round(1).tolist()))
res = pd.DataFrame(rows)
# Holm over distinct mitigated-vs-none tests
tests.sort(key=lambda t: t[2]); mtests = len(tests); prev = 0; adj = {}
for i, (c, m, p) in enumerate(tests):
    prev = max(prev, min(1, (mtests - i) * p)); adj[(c, m)] = prev
res['p_holm'] = [adj.get((r.cfg, 'zne' if (r.mit == 'dd+ro+zne' and r.cfg.startswith(('shot', 'coherent'))) else r.mit), np.nan) for r in res.itertuples()]
# Gap-closure only where gap is significant (Welch p<0.05) and positive
res['GC'] = np.where((res.gap_p < .05) & (res.gap > 0), res['diff'] / res.gap * 100, np.nan)
R = {'none': 1, 'zne': 3, 'dd': 1, 'ro': 1, 'dd+ro+zne': 3}
res['R_calls'] = res.mit.map(R); res['RAG'] = res.GC / res.R_calls
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(res.drop(columns='seeds').round(3).to_string())
print('\nn tests for Holm:', mtests)
res.to_csv(PROC / 'summary.csv', index=False)
