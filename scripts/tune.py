import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]          # project root
sys.path.insert(0, str(ROOT / 'src'))
RAW, PROC, PLOTS = ROOT / 'results' / 'raw', ROOT / 'results' / 'processed', ROOT / 'results' / 'plots'
for _d in (RAW, PROC, PLOTS): _d.mkdir(parents=True, exist_ok=True)
import sys, json, time, numpy as np, qrl_pilot as q
variants = {
 'A_win3':      dict(win0=3.0),
 'B_win3_g95':  dict(win0=3.0, gamma=0.95, w0=10.0, b0=10.0, tgt=200, clip=3.0),
 'C_sc_small':  dict(win0=3.0, sc=(2.4, 1.5, 0.21, 2.0)),
}
for name in sys.argv[1:]:
    q.CFG.update(variants[name]); t=time.time()
    out=[q.run('cartpole','none',0,[],sd,250,10) for sd in (0,1)]
    print(name, [round(o['perf'],1) for o in out], [round(o['train_return_last20'],1) for o in out], round(time.time()-t), flush=True)
    q.CFG.update(dict(win0=1.5, sc=(2.4, 3.0, 0.21, 3.0), gamma=0.9, tgt=100, clip=None, w0=5.0, b0=5.0))
