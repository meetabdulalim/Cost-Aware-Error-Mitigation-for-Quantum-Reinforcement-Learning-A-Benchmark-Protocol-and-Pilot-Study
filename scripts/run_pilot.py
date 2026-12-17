"""Resumable pilot driver. Each call runs as many pending runs as fit in --budget seconds.
Results are appended to results/raw/results.jsonl (one JSON object per run)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # project root
sys.path.insert(0, str(ROOT / 'src'))
RAW, PROC, PLOTS = ROOT / 'results' / 'raw', ROOT / 'results' / 'processed', ROOT / 'results' / 'plots'
for _d in (RAW, PROC, PLOTS): _d.mkdir(parents=True, exist_ok=True)
import json, os, sys, time, itertools
import qrl_pilot as q

EPISODES, EVALS, SEEDS = 250, 20, list(range(10, 20))   # seeds 10-14 = first batch, 15-19 = second batch
MITS = [[], ['zne'], ['dd'], ['ro'], ['dd', 'ro', 'zne']]
SETTINGS = [('shot', 5), ('coherent', 10), ('incoherent', 10), ('combined', 0)]
def needed(k, m):
    # Runs that are bit-identical to another run (same seed, mitigation acts on an error source that is absent)
    # are not repeated: analyze.py copies them. shot/coherent: DD and readout are inert, 'all' == ZNE.
    # incoherent: readout is inert. combined: every strategy differs.
    if k in ('shot', 'coherent'): return m in ([], ['zne'])
    if k == 'incoherent': return m != ['ro']
    return True
CONFIGS = [('none', 0, [])] + [(k, l, m) for (k, l) in SETTINGS for m in MITS if needed(k, m)]
OUT = RAW / 'results.jsonl'

def key(r): return (r['noise'], r['level'], r['mit'], r['seed'])
done = set()
if os.path.exists(OUT):
    done = {key(json.loads(x)) for x in open(OUT)}
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 270
t0 = time.time(); n = 0
for seed in SEEDS:
    for (k, l, m) in CONFIGS:
        mit = '+'.join(sorted(m)) or 'none'
        if (k, l, mit, seed) in done: continue
        if time.time() - t0 > budget: print('budget reached; ran', n); sys.exit(0)
        t = time.time()
        r = q.run('cartpole', k, l, m, seed, EPISODES, EVALS)
        r['seconds'] = round(time.time() - t, 1)
        open(OUT, 'a').write(json.dumps(r) + '\n'); n += 1
print('ALL DONE; ran', n)
