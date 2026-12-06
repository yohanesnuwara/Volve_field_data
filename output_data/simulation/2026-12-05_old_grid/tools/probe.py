import sys, time, os
sys.path.insert(0, '/home/yohanuwa/projects/reservoir-simulator')
import pandas as pd
from resim.config import load_config
from resim.model import build_model
from resim.history import read_history, history_controls
cfg = load_config(sys.argv[1])
nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
model = build_model(cfg)
g = model.grid
print('active cells', g.n, 'faces', g.nf, 'throw conns', getattr(g, 'n_throw_connections', 0), flush=True)
hist = read_history(os.path.join(cfg['_base_dir'], cfg['history']['file']), model.units, pd.Timestamp(cfg['start_date']))
steps = history_controls(model, hist, cfg['history'])[:nmax]
sim = model.simulator()
t0 = time.time()
def prog(i, n, t):
    print(f'step {i+1}/{n} t={t:.0f} d  wall {time.time()-t0:.0f} s  steps {sim.steps_total} newton {sim.newton_total} cuts {sim.cuts_total}', flush=True)
res = sim.run(steps, None, prog)
print('done', time.time() - t0, res.stats, flush=True)
