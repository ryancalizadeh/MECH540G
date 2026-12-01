"""Run the solver check and all three experiments of Sec. V (writes to results/)."""
import subprocess
import sys

STEPS = [
    ["check_solvers.py"],
    ["exp1_closed_loop.py"],
    ["exp2_warm_start.py"],
    ["exp3_budget.py"],                          # nominal plant, as in the paper
    ["exp3_budget.py", "--disturbance", "0.05"],  # bounded velocity disturbance
]

if __name__ == "__main__":
    for step in STEPS:
        print(f"\n=== python {' '.join(step)}", flush=True)
        subprocess.run([sys.executable, *step], check=True)
