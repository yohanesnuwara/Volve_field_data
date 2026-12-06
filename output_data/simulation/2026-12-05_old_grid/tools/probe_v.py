import sys, time, os
sys.path.insert(0, '/home/yohanuwa/projects/reservoir-simulator')
import numpy as np, pandas as pd
from resim.config import load_config
from resim.model import build_model
from resim.history import read_history, history_controls
import resim.simulator as S
cfg = load_config(sys.argv[1]); model = build_model(cfg)
hist = read_history(os.path.join(cfg['_base_dir'], cfg['history']['file']), model.units, pd.Timestamp(cfg['start_date']))
steps = history_controls(model, hist, cfg['history'])[:int(sys.argv[2])]
sim = model.simulator()
t0 = time.time()
on = int(sys.argv[3])
orig_newton = S.Simulator._newton
def newton(self, s, dt):
    ok, its, info = orig_newton(self, s, dt)
    if self._dbg:
        bhp = {w.name: round(float(b),1) for w, b in zip(self.wells, s.bhp)}
        mode = {w.name: ('R' if r else 'B') for w, r in zip(self.wells, self.c_rate)}
        print(f'  t={s.t:.1f} dt={dt:.3f} ok={ok} its={its} pmin={s.p.min():.1f} pmax={s.p.max():.1f} swmax={s.sw.max():.3f} bhp={bhp} mode={mode}', flush=True)
    return ok, its, info
S.Simulator._newton = newton
sim._dbg = False
def prog(i, n, t):
    print(f'step {i+1}/{n} t={t:.0f} wall {time.time()-t0:.0f}s steps {sim.steps_total} newton {sim.newton_total} cuts {sim.cuts_total}', flush=True)
    sim._dbg = (i + 2 >= on)
res = sim.run(steps, None, prog)
