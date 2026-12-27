"""
Four-gene regulatory network study (Miyamoto et al. 2015).

Run one part at a time, or all parts:
    python full_model_study.py repro
    python full_model_study.py phase
    python full_model_study.py full
    python full_model_study.py noise
    python full_model_study.py circ
    python full_model_study.py figs
    python full_model_study.py all

Outputs go to the `results` folder next to this script.
The figure files go to the parent folder (files/) so the paper can use them.

Model (four-gene core):
    dx1/dt = H+(x1;K11) H-(x3;K13) - x1 + noise
    dx2/dt = H+(x1;K21) - x2 + noise
    dx3/dt = H-(x1;K31) H-(x4;K34) - x3 + noise
    dx4/dt = H-(x2;K42) H+(x3;K43) - x4 + D (mean(x4) - x4) + noise

H+(z;K) = z^n/(K^n + z^n), H-(z;K) = K^n/(K^n + z^n), n = 6.
Noise is treated as an Ito SDE with step sigma*sqrt(x*dt)*z, z ~ N(0,1).
The time step rule and the division rule are stated in the paper.
"""

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)

N_HILL = 6
BASE = dict(K11=0.35, K21=0.80, K31=0.94, K34=0.45, K42=0.30, K43=0.45)
PAPER_START = np.array([0.8, 0.8, 0.2, 0.2])
FD_START = np.array([0.0, 0.0, 0.8, 0.8])


# model core
def rhs_det(X, K13):
    """Deterministic right side. X has shape (..., 4). K13 may be scalar or array."""
    x1, x2, x3, x4 = X[..., 0], X[..., 1], X[..., 2], X[..., 3]

    def hp(z, k):
        return z ** N_HILL / (k ** N_HILL + z ** N_HILL)

    def hm(z, k):
        return k ** N_HILL / (k ** N_HILL + z ** N_HILL)

    return np.stack(
        [
            hp(x1, BASE["K11"]) * hm(x3, K13) - x1,
            hp(x1, BASE["K21"]) - x2,
            hm(x1, BASE["K31"]) * hm(x4, BASE["K34"]) - x3,
            hm(x2, BASE["K42"]) * hp(x3, BASE["K43"]) - x4,
        ],
        axis=-1,
    )


def rk4_det(X, dt, K13):
    k1 = rhs_det(X, K13)
    k2 = rhs_det(X + 0.5 * dt * k1, K13)
    k3 = rhs_det(X + 0.5 * dt * k2, K13)
    k4 = rhs_det(X + dt * k3, K13)
    return X + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def drift_pop(X, active, D, K13=0.78):
    """Drift for a population of cells. X shape (R, M, 4), active shape (R, M)."""
    x1, x2, x3, x4 = X[..., 0], X[..., 1], X[..., 2], X[..., 3]

    def hp(z, k):
        return z ** N_HILL / (k ** N_HILL + z ** N_HILL)

    def hm(z, k):
        return k ** N_HILL / (k ** N_HILL + z ** N_HILL)

    F = np.empty_like(X)
    F[..., 0] = hp(x1, BASE["K11"]) * hm(x3, K13) - x1
    F[..., 1] = hp(x1, BASE["K21"]) - x2
    F[..., 2] = hm(x1, BASE["K31"]) * hm(x4, BASE["K34"]) - x3
    F[..., 3] = hm(x2, BASE["K42"]) * hp(x3, BASE["K43"]) - x4
    if D:
        cnt = active.sum(axis=1, keepdims=True)
        mean4 = (x4 * active).sum(axis=1, keepdims=True) / cnt
        F[..., 3] += D * (mean4 - x4)
    F[~active] = 0.0
    return F


def save_json(name, obj):
    def conv(v):
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        raise TypeError(type(v))

    with open(os.path.join(RES, name), "w") as f:
        json.dump(obj, f, indent=2, default=conv)


def load_json(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


# 1. reproduce Fig. 2
def part_repro():
    """Independent recomputation of the three Fig. 2 results from the paper start."""
    out = {}
    dt = 0.005
    for K13 in (0.98, 0.58, 0.78):
        T = 250.0
        nst = int(T / dt)
        X = PAPER_START.copy()
        rec_t, rec_x = [], []
        for i in range(1, nst + 1):
            X = rk4_det(X, dt, K13)
            if i % 2 == 0:  # every 0.01 time units
                rec_t.append(i * dt)
                rec_x.append(X.copy())
        rec_t = np.array(rec_t)
        rec_x = np.array(rec_x)
        win = (rec_t >= T - 100)
        x1 = rec_x[win, 0]
        amp = float(x1.max() - x1.min())
        if amp > 0.10:
            # period from peaks of x1 with parabolic refinement
            seg = x1
            ts = rec_t[win]
            peaks = []
            for j in range(1, len(seg) - 1):
                if seg[j] > seg[j - 1] and seg[j] >= seg[j + 1] and seg[j] > 0.8:
                    y0, y1, y2 = seg[j - 1], seg[j], seg[j + 1]
                    den = y0 - 2 * y1 + y2
                    shift = 0.5 * (y0 - y2) / den if den != 0 else 0.0
                    peaks.append(ts[j] + shift * (ts[j + 1] - ts[j]))
            periods = np.diff(peaks)
            out[str(K13)] = dict(
                state="O",
                period=float(np.mean(periods)),
                period_sd=float(np.std(periods, ddof=1)),
                x_min=rec_x[win].min(axis=0).tolist(),
                x_max=rec_x[win].max(axis=0).tolist(),
            )
        else:
            final = rec_x[win].mean(axis=0)
            out[str(K13)] = dict(
                state="FP" if final[0] > 0.5 else "FD",
                fixed_point=final.tolist(),
                amplitude=amp,
            )

    # Same check with a larger step, dt = 0.01
    check = {}
    dt2 = 0.01
    for K13 in (0.98, 0.58, 0.78):
        T = 250.0
        nst = int(round(T / dt2))
        X = PAPER_START.copy()
        rec = []
        for i in range(1, nst + 1):
            X = rk4_det(X, dt2, K13)
            rec.append(X.copy())
        A = np.array(rec[-int(round(100.0 / dt2)):])
        x1 = A[:, 0]
        amp = float(x1.max() - x1.min())
        if amp > 0.10:
            peaks = [j * dt2 for j in range(1, len(x1) - 1)
                     if x1[j] > x1[j - 1] and x1[j] >= x1[j + 1] and x1[j] > 0.8]
            check[str(K13)] = dict(
                state="O",
                period=float(np.mean(np.diff(peaks))),
                amplitude=amp,
            )
        else:
            check[str(K13)] = dict(
                state="FP" if x1.mean() > 0.5 else "FD",
                fixed_point=A.mean(axis=0).tolist(),
                amplitude=amp,
            )
    out["check_dt01"] = check

    # K31 test: lower K31 to 0.44 and check Fig. 2A (FP) and Fig. 2C (cycle)
    k31_old = BASE["K31"]
    BASE["K31"] = 0.44
    try:
        X = PAPER_START.copy()
        rec = []
        for i in range(1, int(round(250.0 / 0.01)) + 1):
            X = rk4_det(X, 0.01, 0.98)
            rec.append(X.copy())
        fp = np.array(rec[-int(round(100.0 / 0.01)):]).mean(axis=0)
        X = PAPER_START.copy()
        rec = []
        for i in range(1, int(round(250.0 / 0.01)) + 1):
            X = rk4_det(X, 0.01, 0.78)
            rec.append(X.copy())
        x1c = np.array(rec[-int(round(100.0 / 0.01)):])[:, 0]
        amp_c = float(x1c.max() - x1c.min())
    finally:
        BASE["K31"] = k31_old
    out["K31_test"] = dict(
        K31=0.44,
        dt=0.01,
        FP=fp.tolist(),
        FP_x3=float(fp[2]),
        cycle_amplitude_x1_at_078=amp_c,
        cycle_removed=bool(amp_c <= 0.10),
    )
    save_json("repro.json", out)
    for k in ("0.98", "0.58", "0.78"):
        print("K13", k, out[k])


# 2. attractor map across K13
def classify_series(S):
    """S shape (n_samples, n_runs), x1 time series over a late time window."""
    amp = S.max(axis=0) - S.min(axis=0)
    mean = S.mean(axis=0)
    lab = np.full(S.shape[1], "?", dtype=object)
    lab[amp > 0.10] = "O"
    lab[(amp <= 0.10) & (mean > 0.5)] = "FP"
    lab[(amp <= 0.10) & (mean < 0.05)] = "FD"
    return lab, amp, mean


def part_phase():
    t0 = time.time()
    K13s = np.round(np.arange(0.40, 1.101, 0.01), 3)
    rng = np.random.default_rng(2026)
    starts = np.vstack([PAPER_START, rng.uniform(0.02, 0.98, size=(23, 4))])
    n_start = len(starts)
    n_k = len(K13s)
    X = np.tile(starts, (n_k, 1))
    K13 = np.repeat(K13s, n_start)
    dt = 0.01
    T = 400.0
    nst = int(T / dt)
    rec_from = int((T - 80.0) / dt)
    rec_every = 25  # every 0.25 time units
    series = []
    for i in range(1, nst + 1):
        X = rk4_det(X, dt, K13)
        if i >= rec_from and i % rec_every == 0:
            series.append(X[:, 0].copy())
    S = np.array(series)
    lab, amp, mean = classify_series(S)
    rows = []
    for k in K13s:
        m = K13 == k
        cnt = {s: int(np.sum(lab[m] == s)) for s in ("FP", "FD", "O", "?")}
        present = [s for s in ("FP", "FD", "O") if cnt[s] > 0]
        rows.append(dict(K13=float(k), **cnt, states="+".join(present) if present else "none"))
    # group into ranges with the same attractor set
    regions = []
    for r in rows:
        if regions and regions[-1]["states"] == r["states"]:
            regions[-1]["k_end"] = r["K13"]
        else:
            regions.append(dict(states=r["states"], k_start=r["K13"], k_end=r["K13"]))
    triple = [r["K13"] for r in rows if r["states"] == "FP+FD+O"]

    # Long check of the narrow case at K13 = 0.58: run any start that reached O
    # to t = 2000 and confirm a stable cycle.
    long058 = None
    idx58 = np.where(K13 == 0.58)[0]
    o_local = [int(j) for j in idx58 if lab[j] == "O"]
    if o_local:
        start_j = o_local[0] - idx58[0]
        x0 = starts[start_j]
        Xl = x0.copy()
        Tl = 2000.0
        dtl = 0.01
        nstl = int(round(Tl / dtl))
        rfrom = int(round((Tl - 200.0) / dtl))
        ts, xs = [], []
        for i in range(1, nstl + 1):
            Xl = rk4_det(Xl, dtl, 0.58)
            if i >= rfrom and i % 25 == 0:
                ts.append(i * dtl)
                xs.append(Xl.copy())
        A = np.array(xs)
        x1 = A[:, 0]
        peaks = [ts[j] for j in range(1, len(x1) - 1)
                 if x1[j] > x1[j - 1] and x1[j] >= x1[j + 1] and x1[j] > 0.5]
        long058 = dict(
            start=x0.tolist(),
            T=Tl,
            dt=dtl,
            K13=0.58,
            x1_min=float(x1.min()),
            x1_max=float(x1.max()),
            amplitude=float(x1.max() - x1.min()),
            period=float(np.mean(np.diff(peaks))) if len(peaks) > 1 else None,
            state="O" if (x1.max() - x1.min()) > 0.10 else "not O",
        )
        print("long run at 0.58:", long058)

    out = dict(
        dt=dt,
        T=T,
        n_starts=n_start,
        seed=2026,
        amp_threshold=0.10,
        rows=rows,
        regions=regions,
        three_state_values=triple,
        long_run_058=long058,
    )
    save_json("phase.json", out)
    with open(os.path.join(RES, "phase_scan.csv"), "w") as f:
        f.write("K13,n_FP,n_FD,n_O,n_other,states\n")
        for r in rows:
            f.write(
                f"{r['K13']:.2f},{r['FP']},{r['FD']},{r['O']},{r['?']},{r['states']}\n"
            )
    print("phase scan time", round(time.time() - t0, 1), "s")
    print("regions:")
    for reg in regions:
        print(" ", reg)
    print("values with all three states:", triple)


# 3. full model (cells, noise, division)
def run_full(
    D=2.0,
    sigma=0.0,
    R=30,
    T=200.0,
    dt=0.01,
    seed=7,
    record=False,
    div_rule="split",
):
    """Full model with division every 25 time units up to 32 cells.

    Division rule "split" (main rule): each cell gives two daughters,
    x*(1+u) and x*(1-u), with one u ~ U(0, 1e-3) shared by the pair for
    each gene. Division rule "independent" (check rule): the two daughters
    get separate random changes, x*(1+u_1) and x*(1-u_2), with u_1, u_2 ~
    U(0, 1e-3) drawn independently for each daughter and gene.
    """
    rng = np.random.default_rng(seed)
    M = 32
    X = np.zeros((R, M, 4))
    active = np.zeros((R, M), dtype=bool)
    X[:, 0] = PAPER_START
    active[:, 0] = True
    N = 1
    nst = int(round(T / dt))
    div_every = int(round(25.0 / dt))
    rec_t, rec_x, rec_mask = [], [], []
    for i in range(1, nst + 1):
        k1 = drift_pop(X, active, D)
        k2 = drift_pop(X + 0.5 * dt * k1, active, D)
        k3 = drift_pop(X + 0.5 * dt * k2, active, D)
        k4 = drift_pop(X + dt * k3, active, D)
        X = X + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if sigma:
            X = X + sigma * np.sqrt(np.maximum(X, 0.0) * dt) * rng.standard_normal(
                X.shape
            )
        X = np.maximum(X, 0.0)
        if i % div_every == 0 and N < M:
            parent = X[:, :N].copy()
            u = rng.uniform(0.0, 1e-3, size=(R, N, 4))
            if div_rule == "independent":
                u2 = rng.uniform(0.0, 1e-3, size=(R, N, 4))
            else:
                u2 = u
            X[:, :N] = parent * (1.0 + u)
            X[:, N : 2 * N] = parent * (1.0 - u2)
            active[:, N : 2 * N] = True
            N *= 2
        if record and i % 25 == 0:
            rec_t.append(i * dt)
            rec_x.append(np.where(active, X[:, :, 0], np.nan))
            rec_mask.append(active.copy())
    fd = (X[..., 0] < 0.2) & active
    frac = fd.sum(axis=1) / active.sum(axis=1)
    if record:
        return frac, np.array(rec_t), np.array(rec_x)
    return frac


def part_full():
    t0 = time.time()
    settings = [
        ("A", "Coupling only", 2.0, 0.0, True),
        ("B", "Coupling + low noise", 2.0, 0.1, True),
        ("C", "Coupling + high noise", 2.0, 0.3, True),
        ("D", "Noise only (no coupling)", 0.0, 0.1, True),
        ("E", "Control (no coupling, no noise)", 0.0, 0.0, True),
    ]
    results = []
    ts = {}
    for i, (code, label, D, sigma, div) in enumerate(settings):
        keep_ts = code in ("A", "B")
        res = run_full(D=D, sigma=sigma, R=30, seed=7 + i, record=keep_ts)
        if keep_ts:
            frac, tt, xx = res
        else:
            frac = res
        rec = dict(
            code=code,
            label=label,
            D=D,
            sigma=sigma,
            division=div,
            n_runs=30,
            fd_fraction_mean=float(frac.mean()),
            fd_fraction_sd=float(frac.std(ddof=1)),
            fd_fraction_min=float(frac.min()),
            fd_fraction_max=float(frac.max()),
        )
        results.append(rec)
        print(code, label, "FD mean", round(rec["fd_fraction_mean"], 3),
              "sd", round(rec["fd_fraction_sd"], 3),
              "t", round(time.time() - t0, 1))
        if code in ("A", "B"):
            ts[code + "_t"] = tt
            ts[code + "_x1"] = xx
    save_json("full_model.json", results)
    np.savez_compressed(
        os.path.join(RES, "full_timeseries.npz"),
        **ts,
    )
    print("full model time", round(time.time() - t0, 1))


def part_full_div2():
    """Check of the division rule: separate random change for each daughter."""
    t0 = time.time()
    settings = [
        ("A", "Coupling only", 2.0, 0.0),
        ("B", "Coupling + low noise", 2.0, 0.1),
        ("C", "Coupling + high noise", 2.0, 0.3),
        ("D", "Noise only (no coupling)", 0.0, 0.1),
        ("E", "Control (no coupling, no noise)", 0.0, 0.0),
    ]
    results = []
    for i, (code, label, D, sigma) in enumerate(settings):
        frac = run_full(D=D, sigma=sigma, R=30, seed=7 + i, div_rule="independent")
        rec = dict(
            code=code,
            label=label,
            D=D,
            sigma=sigma,
            div_rule="independent",
            n_runs=30,
            fd_fraction_mean=float(frac.mean()),
            fd_fraction_sd=float(frac.std(ddof=1)),
            fd_fraction_min=float(frac.min()),
            fd_fraction_max=float(frac.max()),
        )
        results.append(rec)
        print(code, label, "independent rule FD mean", round(rec["fd_fraction_mean"], 3),
              "sd", round(rec["fd_fraction_sd"], 3),
              "t", round(time.time() - t0, 1))
    save_json("full_model_div2.json", results)
    print("full model division check time", round(time.time() - t0, 1))


def part_full_b100():
    """Setting B (coupling + low noise) with 100 runs instead of 30."""
    t0 = time.time()
    frac = run_full(D=2.0, sigma=0.1, R=100, T=200.0, dt=0.01, seed=8)
    rec = dict(
        code="B",
        label="Coupling + low noise",
        D=2.0,
        sigma=0.1,
        div_rule="split",
        n_runs=100,
        seed=8,
        fd_fraction_mean=float(frac.mean()),
        fd_fraction_sd=float(frac.std(ddof=1)),
        fd_fraction_min=float(frac.min()),
        fd_fraction_max=float(frac.max()),
        frac_all=frac.tolist(),
    )
    save_json("full_b100.json", rec)
    print("B 100 runs FD mean", round(rec["fd_fraction_mean"], 3),
          "sd", round(rec["fd_fraction_sd"], 3),
          "min", round(rec["fd_fraction_min"], 3),
          "max", round(rec["fd_fraction_max"], 3),
          "t", round(time.time() - t0, 1))


def part_phase_seed():
    """Repeat of the 24-start phase map with a second random seed (2027)."""
    t0 = time.time()
    K13s = np.round(np.arange(0.40, 1.101, 0.01), 3)
    rng = np.random.default_rng(2027)
    starts = np.vstack([PAPER_START, rng.uniform(0.02, 0.98, size=(23, 4))])
    n_start = len(starts)
    n_k = len(K13s)
    X = np.tile(starts, (n_k, 1))
    K13 = np.repeat(K13s, n_start)
    dt = 0.01
    T = 400.0
    nst = int(T / dt)
    rec_from = int((T - 80.0) / dt)
    rec_every = 25
    series = []
    for i in range(1, nst + 1):
        X = rk4_det(X, dt, K13)
        if i >= rec_from and i % rec_every == 0:
            series.append(X[:, 0].copy())
    S = np.array(series)
    lab, amp, mean = classify_series(S)
    rows = []
    for k in K13s:
        m = K13 == k
        cnt = {s: int(np.sum(lab[m] == s)) for s in ("FP", "FD", "O", "?")}
        present = [s for s in ("FP", "FD", "O") if cnt[s] > 0]
        rows.append(dict(K13=float(k), **cnt, states="+".join(present) if present else "none"))
    regions = []
    for r in rows:
        if regions and regions[-1]["states"] == r["states"]:
            regions[-1]["k_end"] = r["K13"]
        else:
            regions.append(dict(states=r["states"], k_start=r["K13"], k_end=r["K13"]))
    triple = [r["K13"] for r in rows if r["states"] == "FP+FD+O"]
    out = dict(
        dt=dt, T=T, n_starts=n_start, seed=2027,
        amp_threshold=0.10,
        starts=starts.tolist(),
        rows=rows,
        regions=regions,
        three_state_values=triple,
    )
    save_json("phase_seed.json", out)
    with open(os.path.join(RES, "phase_scan_seed2027.csv"), "w") as f:
        f.write("K13,n_FP,n_FD,n_O,n_other,states\n")
        for r in rows:
            f.write(f"{r['K13']:.2f},{r['FP']},{r['FD']},{r['O']},{r['?']},{r['states']}\n")
    print("phase seed 2027 time", round(time.time() - t0, 1), "s")
    print("seed 2027 regions:")
    for reg in regions:
        print(" ", reg)
    print("seed 2027 values with all three states:", triple)


# 4. noise step scaling
def run_noise_scaling(dt, sigma=0.03, proper=True, T=80.0, R=200, seed=11):
    rng = np.random.default_rng(seed)
    X = np.tile(np.array([0.9919, 0.7842, 0.4200, 0.0012]), (R, 1))
    nst = int(round(T / dt))
    rec = []
    every = int(round(0.5 / dt))
    rec_from = int(round((T - 40.0) / dt))
    for i in range(1, nst + 1):
        X = rk4_det(X, dt, 0.98)
        if proper:
            X = X + sigma * np.sqrt(np.maximum(X, 0.0) * dt) * rng.standard_normal(
                X.shape
            )
        else:
            X = X + sigma * np.sqrt(np.maximum(X, 0.0)) * rng.standard_normal(
                X.shape
            )
        X = np.maximum(X, 0.0)
        if i >= rec_from and i % every == 0:
            rec.append(X[:, 0].copy())
    S = np.array(rec)
    return dict(
        dt=dt,
        proper=proper,
        mean_x1=float(S.mean()),
        sd_x1=float(S.std()),
        fp_fraction=float((X[:, 0] > 0.5).mean()),
        effective_sigma=float(sigma / np.sqrt(dt)) if not proper else float(sigma),
    )


def part_noise():
    sigma = 0.03
    out = dict(
        sigma=sigma,
        K13=0.98,
        T=80.0,
        n_cells=200,
        rows=[],
    )
    for proper in (True, False):
        for dt in (0.005, 0.01, 0.02):
            r = run_noise_scaling(dt, sigma=sigma, proper=proper)
            out["rows"].append(r)
            print(("proper " if proper else "wrong  "), dt, r)
    save_json("noise_scaling.json", out)


# 5. circulation test
def part_circ():
    rng = np.random.default_rng(5)
    # one deterministic orbit at K13 = 0.78 to set phase thresholds
    dtc = 0.005
    X = PAPER_START.copy()
    cyc = []
    for i in range(int(120.0 / dtc)):
        X = rk4_det(X, dtc, 0.78)
        if i >= int(80.0 / dtc):
            cyc.append(X.copy())
    cyc = np.array(cyc)
    q1, q2 = np.quantile(cyc[:, 0], [1 / 3, 2 / 3])
    th_a, th_b = round(float(q2), 2), round(float(q1), 2)  # high, low edges
    # A = high x1, B = middle x1, C = low x1. Time order is A -> B -> C -> A.
    out = dict(
        K13=0.78,
        bands=dict(A_high_min=th_a, B_mid_min=th_b, C_low_max=th_b),
        note="A: x1 >= %.2f, B: %.2f <= x1 < %.2f, C: x1 < %.2f"
        % (th_a, th_b, th_a, th_b),
        trials=[],
    )
    lags = np.round(np.arange(0.25, 20.01, 0.25), 2)
    for sigma in (0.01, 0.03):
        R = 200
        idx = rng.integers(0, len(cyc), size=R)
        X = cyc[idx].copy()
        dt = 0.01
        T = 120.0
        nst = int(T / dt)
        rec = []
        every = 25  # 0.25 time units
        rec_from = int(40.0 / dt)
        for i in range(1, nst + 1):
            X = rk4_det(X, dt, 0.78)
            X = X + sigma * np.sqrt(np.maximum(X, 0.0) * dt) * rng.standard_normal(
                X.shape
            )
            X = np.maximum(X, 0.0)
            if i >= rec_from and i % every == 0:
                rec.append(X[:, 0].copy())
        S = np.array(rec)  # (ns, R)
        states = np.where(S >= th_a, 0, np.where(S >= th_b, 1, 2))  # A,B,C
        curves = []
        for tau in lags:
            k = int(round(tau / 0.25))
            if k >= len(S):
                continue
            a = states[:-k].ravel()
            b = states[k:].ravel()
            P = np.zeros((3, 3))
            for u in range(3):
                m = a == u
                if m.sum():
                    for v in range(3):
                        P[u, v] = (b[m] == v).mean()
            F = P[0, 1] * P[1, 2] * P[2, 0]
            Rv = P[0, 2] * P[2, 1] * P[1, 0]
            rho = float(F / Rv) if Rv > 0 else float("inf")
            curves.append(
                dict(tau=float(tau), F=float(F), R=float(Rv),
                     rho=None if Rv == 0 else rho, delta=float(F - Rv),
                     P=P.tolist())
            )
        def at(tau_target):
            return min(curves, key=lambda c: abs(c["tau"] - tau_target))

        rec = dict(
            sigma=sigma,
            n_cells=R,
            fd_fraction_end=float((X[:, 0] < 0.2).mean()),
            curves=curves,
            at=dict(
                third=min(curves, key=lambda c: abs(c["tau"] - 3.85)),
                two_thirds=min(curves, key=lambda c: abs(c["tau"] - 7.70)),
                one_period=min(curves, key=lambda c: abs(c["tau"] - 11.54)),
            ),
        )
        out["trials"].append(rec)
        for key, row in rec["at"].items():
            print("sigma", sigma, key, "tau", row["tau"], "rho", row["rho"],
                  "F", round(row["F"], 4), "R", round(row["R"], 4),
                  "Delta", round(row["delta"], 4))
    save_json("circ.json", out)


# 6. figures 3 to 7
def part_figs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
        }
    )
    c_fp, c_fd, c_o = "#2F49C9", "#2F9E44", "#E8590C"
    DPI = 220

    # Figure 1: check of the paper's Fig. 2 (single-cell dynamics)
    from PIL import Image as PILImage
    c = ["#2F49C9", "#2F9E44", "#E03131", "#1FAFC4"]
    labs = [r"$x_1$", r"$x_2$", r"$x_3$", r"$x_4$"]

    def sim_case(K13, T):
        dt = 0.005
        n = int(round(T / dt))
        t = np.arange(n + 1) * dt
        out = np.empty((n + 1, 4))
        x = PAPER_START.copy()
        out[0] = x
        for i in range(1, n + 1):
            x = rk4_det(x, dt, K13)
            out[i] = x
        return t, out

    def style_axis(ax, title, ylabel=False):
        ax.set_xlim(0, ax.get_xlim()[1])
        ax.set_ylim(-0.2, 1.2)
        ax.set_yticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
        ax.set_xlabel("time", fontsize=10)
        if ylabel:
            ax.set_ylabel("gene expression", fontsize=10)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=6)
        ax.tick_params(labelsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    fig = plt.figure(figsize=(11, 6.3), dpi=250)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.12], hspace=0.36, wspace=0.18,
                          left=0.075, right=0.985, top=0.90, bottom=0.09)
    cases = [
        (0.98, 10, "A   $K_{13}$ = 0.98   (FP)", "FP", True),
        (0.58, 10, "B   $K_{13}$ = 0.58   (FD)", "FD", False),
        (0.78, 60, "C   $K_{13}$ = 0.78   (O), period = 11.54", "O", True),
    ]
    for idx, (k13, T, title, tag, ylab) in enumerate(cases):
        ax = fig.add_subplot(gs[idx // 2, idx % 2]) if idx < 2 else fig.add_subplot(gs[1, 0])
        t, out = sim_case(k13, T)
        for j in range(4):
            ax.plot(t, out[:, j], color=c[j], lw=1.55, label=labs[j])
        ax.set_xlim(0, T)
        style_axis(ax, title, ylabel=ylab)
        if tag == "FP":
            ax.text(0.985, 0.62, r"$x_3$ = 0.420", transform=ax.transAxes, ha="right",
                    va="center", fontsize=9.5, color=c[2], fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=c[2],
                              lw=0.8, alpha=0.9))
        elif tag == "FD":
            ax.text(0.985, 0.62, r"$x_3$ = 0.441, $x_4$ = 0.468", transform=ax.transAxes,
                    ha="right", va="center", fontsize=9.2, color="#333333",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#999999",
                              lw=0.7, alpha=0.9))
    axleg = fig.add_subplot(gs[1, 1])
    axleg.axis("off")
    handles = [plt.Line2D([0], [0], color=c[j], lw=2.2) for j in range(4)]
    leg = axleg.legend(
        handles,
        [r"$x_1$  (Nanog)", r"$x_2$  (Oct4)", r"$x_3$  (Gata6)", r"$x_4$  (Gata4)"],
        loc="upper left", bbox_to_anchor=(0.02, 1.0), frameon=False, fontsize=10.5,
        handlelength=2.2, labelspacing=0.85, borderaxespad=0.0, title="Genes",
        title_fontsize=11.5)
    leg.get_title().set_fontweight("bold")
    axleg.text(
        0.02, 0.04,
        "Deterministic check: noise, coupling, and division off.\n"
        "Initial state: $(x_1,x_2,x_3,x_4)=(0.8,0.8,0.2,0.2)$.\n"
        "Other $K$ values fixed at the paper values.",
        transform=axleg.transAxes, fontsize=8.8, color="#444444", va="bottom",
        linespacing=1.45)
    fig.suptitle("Check of Miyamoto et al. (2015), Fig. 2: single-cell dynamics",
                 fontsize=15, fontweight="bold", y=0.965)
    fig.savefig(os.path.join(HERE, "fig2-reproduction.png"), dpi=250, facecolor="white",
                metadata={"Software": None})
    plt.close(fig)

    # Figure 2: Fig. 2A x3 close comparison
    src = PILImage.open(os.path.join(HERE, "miyamoto-fig2.jpg")).convert("RGB")
    crop = src.crop((0, 0, 350, 193))
    fig = plt.figure(figsize=(11.2, 5.35), dpi=250)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.0], wspace=0.16,
                          left=0.055, right=0.985, top=0.84, bottom=0.26)
    axL = fig.add_subplot(gs[0, 0])
    axL.imshow(crop)
    axL.axis("off")
    axL.set_title("Published Fig. 2A: what the drawing shows", loc="left",
                  fontsize=12.3, fontweight="bold", pad=7)
    axL.text(0.02, -0.055,
             "Green $x_2$ sits near 0.78. The line near 0 is cyan $x_4$.",
             transform=axL.transAxes, fontsize=9.3, color="#444444", va="top")
    axL.text(0.02, -0.13,
             "No red $x_3$ curve is visible in this panel.",
             transform=axL.transAxes, fontsize=9.6, color=c[2], va="top",
             fontweight="bold")
    axL.text(0.02, -0.205,
             "Left panel: Fig. 2A of Miyamoto et al. (2015).",
             transform=axL.transAxes, fontsize=9.3, color="#444444", va="top",
             style="italic")
    axR = fig.add_subplot(gs[0, 1])
    t, out = sim_case(0.98, 10)
    for j in range(4):
        axR.plot(t, out[:, j], color=c[j], lw=1.9, label=labs[j])
    axR.set_xlim(0, 11.6)
    style_axis(axR, "Model at $K_{13}$ = 0.98: FP", ylabel=False)
    axR.set_ylabel("gene expression", fontsize=10)
    axR.annotate(r"$x_3$ = 0.420", xy=(8.6, out[-1, 2]), xytext=(5.2, 0.18),
                 fontsize=11, color=c[2], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=c[2], lw=1.5))
    for j in range(4):
        axR.text(10.28, out[-1, j], labs[j], color=c[j], fontsize=10.5,
                 va="center", fontweight="bold")
    fig.text(0.535, 0.085, "The equations give $x_3=0.420$ for this fixed point.",
             fontsize=9.8, color="#333333", va="top")
    fig.text(0.535, 0.038,
             "Changing $K_{31}$ to force $x_3\\approx0$ removes the Fig. 2C cycle.",
             fontsize=9.4, color="#444444", va="top")
    fig.suptitle("Why the Fig. 2A $x_3$ value differs: a missing curve, not a model difference",
                 fontsize=13.8, fontweight="bold", y=0.965)
    fig.savefig(os.path.join(HERE, "fig2a-x3-check.png"), dpi=250, facecolor="white",
                metadata={"Software": None})
    plt.close(fig)

    # Figure 3: phase map across K13
    ph = load_json("phase.json")
    rows = ph["rows"]
    k = np.array([r["K13"] for r in rows])
    fp = np.array([r["FP"] for r in rows]) / ph["n_starts"] * 100
    fd = np.array([r["FD"] for r in rows]) / ph["n_starts"] * 100
    oo = np.array([r["O"] for r in rows]) / ph["n_starts"] * 100
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    ax.stackplot(k, fp, fd, oo, colors=[c_fp, c_fd, c_o],
                 labels=["FP (pluripotent)", "FD (differentiated)", "O (oscillatory)"],
                 alpha=0.88, edgecolor="white", linewidth=0.0)
    for kv, name, col in ((0.58, "Fig. 2B", "#333333"), (0.78, "Fig. 2C", "#333333"),
                          (0.98, "Fig. 2A", "#333333")):
        ax.axvline(kv, color="black", ls="--", lw=1.0, alpha=0.8)
        ax.text(kv, 102, name, ha="center", va="bottom", fontsize=8.5)
    # region labels
    regs = [r for r in ph["regions"]]
    ax.set_xlim(0.40, 1.10)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("$K_{13}$ value")
    ax.set_ylabel("Starts ending in each state (%)")
    ax.set_title("Attractor map across $K_{13}$ (24 starts at each value)", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(0.015, 0.50), framealpha=0.92,
              edgecolor="#888888", fontsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.01, 0.012,
             "Long runs: T = 400, dt = 0.01, fixed starts (seed 2026). Three states never coexist at one $K_{13}$.",
             fontsize=8.2, color="#444444")
    fig.tight_layout(rect=(0, 0.035, 1, 0.97))
    fig.savefig(os.path.join(HERE, "fig3-phase-map.png"), dpi=DPI,
                metadata={"Software": None})
    plt.close(fig)

    # Figure 4: full model time courses (x1 of all cells)
    fm = {r["code"]: r for r in load_json("full_model.json")}
    ts = np.load(os.path.join(RES, "full_timeseries.npz"))
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 6.2), sharex=True)
    for ax, code, title in (
        (axes[0], "A", "A  Coupling only ($D=2.0$, $\\sigma=0$)"),
        (axes[1], "B", "B  Coupling + noise ($D=2.0$, $\\sigma=0.1$)"),
    ):
        t = ts[code + "_t"]
        x = ts[code + "_x1"]  # (nt, R, M)
        for cell in range(x.shape[2]):
            for run in range(0, x.shape[1], 6):
                ax.plot(t, x[:, run, cell], color="#2F49C9", alpha=0.16, lw=0.8)
        for dv in (25, 50, 75, 100, 125):
            ax.axvline(dv, color="#888888", ls=":", lw=0.9)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(0, 200)
        ax.set_ylabel("$x_1$ (Nanog)")
        ax.set_title(title, loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.text(0.992, 0.90,
                "FD cells at $t=200$: %.1f%%" % (100 * fm[code]["fd_fraction_mean"]),
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#999999", lw=0.7))
    axes[1].set_xlabel("time")
    fig.suptitle("Full model with division every 25 time units (32 cells, 30 runs)",
                 fontsize=12.5, fontweight="bold", x=0.012, ha="left")
    fig.text(0.012, 0.012,
             "One line per cell (every 6th run shown). Dotted lines: division times. "
             "FD fraction is the mean over 30 runs.", fontsize=8.2, color="#444444")
    fig.tight_layout(rect=(0, 0.035, 1, 0.955))
    fig.savefig(os.path.join(HERE, "fig4-full-model.png"), dpi=DPI,
                metadata={"Software": None})
    plt.close(fig)

    # Figure 5: 30-run comparison with error bars
    codes = [r["code"] for r in fm.values()] if False else ["A", "B", "C", "D", "E"]
    short = {
        "A": "Coupling only\n($D=2$, $\\sigma=0$)",
        "B": "Coupling +\nlow noise ($\\sigma=0.1$)",
        "C": "Coupling +\nhigh noise ($\\sigma=0.3$)",
        "D": "Noise only,\nno coupling ($\\sigma=0.1$)",
        "E": "Control\n(no noise, no coupling)",
    }
    means = [100 * fm[c]["fd_fraction_mean"] for c in codes]
    sds = [100 * fm[c]["fd_fraction_sd"] for c in codes]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    bars = ax.bar(range(len(codes)), means, yerr=sds, capsize=4,
                  color=["#4C6EF5", "#748FFC", "#9775FA", "#F76707", "#868E96"],
                  edgecolor="#333333", linewidth=0.7)
    for i, (m, s) in enumerate(zip(means, sds)):
        ax.text(i, min(m + s + 3, 106), "%.1f%%" % m, ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(range(len(codes)))
    ax.set_xticklabels([short[c] for c in codes], fontsize=8.8)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Cells in FD at $t=200$ (%)")
    ax.set_title("Full model: differentiated cell fraction over 30 runs per setting (mean ± SD)", loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig5-full-model-bars.png"), dpi=DPI,
                metadata={"Software": None})
    plt.close(fig)

    # Figure 6: noise step scaling check
    ns = load_json("noise_scaling.json")
    dts = [0.005, 0.01, 0.02]
    proper = {r["dt"]: r for r in ns["rows"] if r["proper"]}
    wrong = {r["dt"]: r for r in ns["rows"] if not r["proper"]}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3))
    xpos = np.arange(len(dts))
    ax = axes[0]
    ax.plot(xpos, [100 * proper[d]["fp_fraction"] for d in dts], "o-",
            color="#2F9E44", lw=2, ms=7, label="With $\\sqrt{\\Delta t}$ (correct)")
    ax.plot(xpos, [100 * wrong[d]["fp_fraction"] for d in dts], "s--",
            color="#E03131", lw=2, ms=7, label="Without $\\sqrt{\\Delta t}$ (wrong)")
    ax.set_xticks(xpos)
    ax.set_xticklabels(["0.005", "0.01", "0.02"])
    ax.set_ylim(-5, 108)
    ax.set_xlabel("time step $\\Delta t$")
    ax.set_ylabel("Cells still in FP at $t=80$ (%)")
    ax.set_title("A  Cells that stay pluripotent", loc="left")
    ax.legend(fontsize=8.2, loc="center left")
    ax.grid(alpha=0.25)
    ax = axes[1]
    ax.plot(xpos, [proper[d]["sd_x1"] for d in dts], "o-",
            color="#2F9E44", lw=2, ms=7, label="With $\\sqrt{\\Delta t}$ (correct)")
    ax.plot(xpos, [wrong[d]["sd_x1"] for d in dts], "s--",
            color="#E03131", lw=2, ms=7, label="Without $\\sqrt{\\Delta t}$ (wrong)")
    ax.set_xticks(xpos)
    ax.set_xticklabels(["0.005", "0.01", "0.02"])
    ax.set_xlabel("time step $\\Delta t$")
    ax.set_ylabel("Spread of $x_1$ (SD)")
    ax.set_title("B  Spread of gene amount", loc="left")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left")
    for ax in axes:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Noise scaling check at $K_{13}=0.98$ (FP, $\\sigma=0.03$, 200 cells)",
                 fontsize=12, fontweight="bold", x=0.012, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(HERE, "fig6-noise-scaling.png"), dpi=DPI,
                metadata={"Software": None})
    plt.close(fig)

    # Figure 7: circulation measure
    cj = load_json("circ.json")
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    colors = {0.01: "#2F49C9", 0.03: "#E8590C"}
    for tr in cj["trials"]:
        taus = [c["tau"] for c in tr["curves"] if c["rho"] is not None and np.isfinite(c["rho"])]
        rhos = [c["rho"] for c in tr["curves"] if c["rho"] is not None and np.isfinite(c["rho"])]
        # clip for display
        rhos = np.minimum(rhos, 100)
        ax.plot(taus, rhos, lw=2, color=colors[tr["sigma"]],
                label="$\\sigma=%.2f$" % tr["sigma"])
    ax.axhline(1, color="#555555", lw=1, ls=":")
    ax.axvline(3.85, color="#888888", ls="--", lw=1)
    ax.axvline(7.70, color="#888888", ls="--", lw=1)
    ax.axvline(11.54, color="#888888", ls="--", lw=1)
    ax.text(3.85, 112, "P/3", ha="center", fontsize=8.5)
    ax.text(7.70, 112, "2P/3", ha="center", fontsize=8.5)
    ax.text(11.54, 112, "P", ha="center", fontsize=8.5)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 150)
    ax.set_xlim(0, 20)
    ax.set_xlabel("time lag $\\tau$")
    ax.set_ylabel("cycle score $\\rho$ (log scale)")
    ax.set_title("Circulation test for the oscillatory state at $K_{13}=0.78$", loc="left")
    ax.legend(fontsize=8.8, loc="upper right")
    ax.grid(alpha=0.25, which="both")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.01, 0.012,
             "A = high $x_1$, B = middle $x_1$, C = low $x_1$; 200 cells; values above 100 are clipped for display. "
             "Dotted line: $\\rho=1$ (no net cycle).",
             fontsize=8.2, color="#444444")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(os.path.join(HERE, "fig7-circulation.png"), dpi=DPI,
                metadata={"Software": None})
    plt.close(fig)
    print("figures 3-7 written")


PARTS = dict(
    repro=part_repro,
    phase=part_phase,
    full=part_full,
    full_div2=part_full_div2,
    full_b100=part_full_b100,
    phase_seed=part_phase_seed,
    noise=part_noise,
    circ=part_circ,
    figs=part_figs,
)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which == "all":
        for name, fn in PARTS.items():
            print("=== part:", name)
            fn()
    elif which in PARTS:
        PARTS[which]()
    else:
        print("unknown part:", which, "choose from", list(PARTS) + ["all"])


if __name__ == "__main__":
    main()
