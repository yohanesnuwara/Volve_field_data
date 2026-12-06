"""resim's `run` command (run_and_save) with a per-month progress line."""
import sys, time
sys.path.insert(0, '/home/yohanuwa/projects/reservoir-simulator')
import resim.simulator as S
from resim.case import run_and_save
orig = S.Simulator.run
def run(self, schedule, econ=None, progress=None):
    t0 = time.time()
    def prog(i, n, t):
        print(f'month {i+1}/{n} t={t:.0f} d wall {time.time()-t0:.0f} s steps {self.steps_total} newton {self.newton_total} cuts {self.cuts_total}', flush=True)
    return orig(self, schedule, econ, prog)
S.Simulator.run = run
s = run_and_save(sys.argv[1], sys.argv[3:], out=sys.argv[2])
print('DONE', flush=True)
