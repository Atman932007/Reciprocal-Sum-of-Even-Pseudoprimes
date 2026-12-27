"""
run_all.py - run every simulation in order.

  python run_all.py            # full run (about 2-3 minutes; the A1 script is the slow one)
  python run_all.py --quick    # smaller search, skips the slow k > 120 part of script 03
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

FULL = [
    ["01_find_even_pseudoprimes.py", "--limit", "1e9", "--check-filter", "2e7"],
    ["02_lemma10_order_counts.py"],
    ["03_A1_smooth_bound.py"],
    ["04_tail_bounds.py"],
]
QUICK = [
    ["01_find_even_pseudoprimes.py", "--limit", "1e8", "--check-filter", "1e7"],
    ["02_lemma10_order_counts.py"],
    ["03_A1_smooth_bound.py", "--kmax", "130"],
    ["04_tail_bounds.py"],
]

bfile = HERE / "b006935.txt"
plan = QUICK if "--quick" in sys.argv else FULL
if bfile.exists():
    plan[0] = plan[0] + ["--bfile", str(bfile)]

for cmd in plan:
    print("\n" + "#" * 72 + f"\n# {' '.join(cmd)}\n" + "#" * 72, flush=True)
    t = time.time()
    subprocess.run([sys.executable, str(HERE / cmd[0]), *cmd[1:]], check=True, cwd=HERE)
    print(f"# finished in {time.time() - t:.1f} s", flush=True)
