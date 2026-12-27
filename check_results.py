"""Self-check for the four-gene study.

Run this after the study script, from the folder that holds `results/`:

    python check_results.py

It reads the saved result files and compares the key numbers with the values
printed in the paper tables. It prints PASS or FAIL for each check and stops
with exit code 1 if any check fails. It does not rerun the model.

Needs Python 3 only (no extra packages).
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))


def load(name):
    with open(os.path.join(RES, name), "r", encoding="utf-8") as f:
        return json.load(f)


def close(a, b, tol):
    return abs(a - b) <= tol


def close_all(a_list, b_list, tol):
    return len(a_list) == len(b_list) and all(close(a, b, tol) for a, b in zip(a_list, b_list))


# 1. Reproduction of the paper's Fig. 2 (Table 1 and Table 2)
repro = load("repro.json")
fp = repro["0.98"]
check("FP at K13 = 0.98 is (0.9919, 0.7842, 0.4200, 0.0012)",
      fp["state"] == "FP" and close_all(fp["fixed_point"], [0.9919, 0.7842, 0.4200, 0.0012], 5e-4),
      str([round(v, 4) for v in fp["fixed_point"]]))
fd = repro["0.58"]
check("FD at K13 = 0.58 is (0, 0, 0.4406, 0.4683)",
      fd["state"] == "FD" and close_all(fd["fixed_point"], [0.0, 0.0, 0.4406, 0.4683], 5e-4),
      str([round(v, 4) for v in fd["fixed_point"]]))
osc = repro["0.78"]
check("O at K13 = 0.78 has period 11.543",
      osc["state"] == "O" and close(osc["period"], 11.543, 0.01),
      str(round(osc["period"], 3)))
k31 = repro["K31_test"]
check("K31 = 0.44 gives FP x3 near 0.0073 and removes the O cycle",
      close(k31["FP_x3"], 0.0073, 0.0002) and k31["cycle_removed"] is True,
      f"x3 = {round(k31['FP_x3'], 4)}, cycle removed = {k31['cycle_removed']}")

# 2. Attractor map across K13 (Table 3 and Table 4)
EXPECTED_REGIONS = [
    ("FD", 0.40, 0.45), ("FP+FD", 0.46, 0.52), ("FD+O", 0.53, 0.58),
    ("FD", 0.59, 0.73), ("FD+O", 0.74, 0.79), ("FP+FD", 0.80, 1.10),
]


def region_list(data):
    return [(r["states"], round(r["k_start"], 2), round(r["k_end"], 2)) for r in data["regions"]]


phase = load("phase.json")
check("Phase map has 71 K13 values and 24 starts per value",
      len(phase["rows"]) == 71 and phase["n_starts"] == 24,
      f"{len(phase['rows'])} values, {phase['n_starts']} starts")
check("Phase map gives the six regions in Table 4",
      region_list(phase) == EXPECTED_REGIONS, str(region_list(phase)))
check("No K13 value has all three states",
      phase["three_state_values"] == [], str(phase["three_state_values"]))
check("Small O basin at K13 = 0.58 stays O in a long run to t = 2000",
      phase["long_run_058"]["state"] == "O" and close(phase["long_run_058"]["period"], 4.4375, 0.01),
      f"period {round(phase['long_run_058']['period'], 4)}")

phase2 = load("phase_seed.json")
same_states = [r["states"] for r in phase["rows"]] == [r["states"] for r in phase2["rows"]]
check("Second start seed 2027 gives the same six regions",
      region_list(phase2) == EXPECTED_REGIONS, str(region_list(phase2)))
check("Second start seed 2027 gives the same state list at all 71 values",
      same_states and phase2["three_state_values"] == [])

# 3. Full model (Tables 5 and 6)
def mean_sd(rows):
    return [(round(r["fd_fraction_mean"] * 100, 1), round(r["fd_fraction_sd"] * 100, 1)) for r in rows]


full = load("full_model.json")
check("Full model, 30 runs: A 15.9+-3.9, B 80.7+-17.7, C 100, D 99.4+-2.1, E 0",
      mean_sd(full) == [(15.9, 3.9), (80.7, 17.7), (100.0, 0.0), (99.4, 2.1), (0.0, 0.0)],
      str(mean_sd(full)))
div2 = load("full_model_div2.json")
check("Second division rule, 30 runs: A 17.7+-4.6, B 85.0+-15.8, C 100, D 99.6+-1.1, E 0",
      mean_sd(div2) == [(17.7, 4.6), (85.0, 15.8), (100.0, 0.0), (99.6, 1.1), (0.0, 0.0)],
      str(mean_sd(div2)))
b100 = load("full_b100.json")
check("Setting B with 100 runs (seed 8): 82.0+-16.6, range 53.1 to 100.0",
      b100["n_runs"] == 100 and b100["seed"] == 8
      and close(b100["fd_fraction_mean"] * 100, 82.0, 0.05)
      and close(b100["fd_fraction_sd"] * 100, 16.6, 0.05)
      and close(b100["fd_fraction_min"] * 100, 53.1, 0.05)
      and close(b100["fd_fraction_max"] * 100, 100.0, 0.05),
      f"{round(b100['fd_fraction_mean']*100, 1)} +- {round(b100['fd_fraction_sd']*100, 1)}")

# 4. Noise step scaling check (Table 7)
noise = load("noise_scaling.json")
good = sorted([r for r in noise["rows"] if r["proper"]], key=lambda r: r["dt"])
bad = sorted([r for r in noise["rows"] if not r["proper"]], key=lambda r: r["dt"])
check("Correct step: SD of x1 is 0.0222, 0.0226, 0.0224 at steps 0.005, 0.01, 0.02",
      [round(r["sd_x1"], 4) for r in good] == [0.0222, 0.0226, 0.0224]
      and all(round(r["fp_fraction"] * 100, 1) == 100.0 for r in good),
      str([round(r["sd_x1"], 4) for r in good]))
check("Wrong step: FP share is 1.0%, 21.0%, 59.5% at steps 0.005, 0.01, 0.02",
      [round(r["fp_fraction"] * 100, 1) for r in bad] == [1.0, 21.0, 59.5],
      str([round(r["fp_fraction"] * 100, 1) for r in bad]))
check("Wrong step: effective sigma is 0.424, 0.300, 0.212",
      [round(r["effective_sigma"], 3) for r in bad] == [0.424, 0.300, 0.212],
      str([round(r["effective_sigma"], 3) for r in bad]))

# 5. Circulation test (Table 8)
circ = load("circ.json")
EXPECTED_CIRC = {
    (0.01, "third"): 68.4, (0.01, "two_thirds"): 0.056, (0.01, "one_period"): 0.472,
    (0.03, "third"): 18.7, (0.03, "two_thirds"): 0.349, (0.03, "one_period"): 1.25,
}
for trial in circ["trials"]:
    sigma = round(trial["sigma"], 2)
    for key, want in EXPECTED_CIRC.items():
        if key[0] != sigma:
            continue
        at = trial["at"][key[1]]
        tol = 0.01 if want >= 1 else 0.001
        if want in (68.4, 18.7):
            tol = 0.06
        check(f"Circulation: sigma = {sigma}, lag = {at['tau']} gives rho = {want}",
              close(at["rho"], want, tol), str(round(at["rho"], 4)))

# Report
bad_count = 0
for name, ok, detail in checks:
    print(("PASS  " if ok else "FAIL  ") + name + (f"  [{detail}]" if detail else ""))
    bad_count += 0 if ok else 1
print()
print(f"{len(checks) - bad_count} of {len(checks)} checks passed.")
if bad_count:
    print("Some checks failed. Rerun the study script, or check the result files.")
    sys.exit(1)
print("All key numbers checked here match the saved results.")
