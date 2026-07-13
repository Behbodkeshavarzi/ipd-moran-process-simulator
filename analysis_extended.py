"""Extended analyses addressing the NEJCS reviewer report (major revision).

This module builds on ``simulation.py`` and adds:

* R2  self-play: tournament leaderboard WITH same-strategy encounters.
* R3  a genuine rare-invader Moran test (single mutant in N-1 residents),
      solved exactly by the birth-death recursion and cross-checked by
      stochastic simulation, across N in {10, 25, 50, 100}.  The original
      5-vs-5 design is retained but relabelled as an equal-frequency
      fixation test (neutral benchmark 1/2).
* R6  robustness sweeps: forgiveness probability, match length, payoff
      matrix, selection intensity, and initial ecological composition.
* R7  statistical uncertainty: paired bootstrap for the top-two noisy
      strategies, rank-stability across independent seeds, and a bootstrap
      confidence band for the ecological trajectories.

Run:
    python analysis_extended.py

Outputs are written to ./data (CSV) and ./figures (PDF) and a machine
readable summary to ./data/extended_summary.json.
"""
from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

import simulation as sim
from simulation import (
    STRATEGIES,
    BASE_SEED,
    TURNS,
    play_match,
    stable_seed,
    tournament,
    wilson_interval,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
DATA.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

RECIP = "Reciprocator Brand"
N_IDX = {s: i for i, s in enumerate(STRATEGIES)}


# --------------------------------------------------------------------------- #
# Shared building block: a per-repetition pairwise payoff tensor.
# tensor[r, i, j] = per-round payoff to i against j in repetition r.
# Averaging over r gives the expected payoff matrix A used by the ecological
# and Moran analyses; resampling over r gives bootstrap replicates.
# --------------------------------------------------------------------------- #
def pairwise_tensor(epsilon: float, repetitions: int, turns: int = TURNS,
                    payoff=None) -> np.ndarray:
    n = len(STRATEGIES)
    tensor = np.zeros((repetitions, n, n))
    original = sim.PAYOFF
    if payoff is not None:
        sim.PAYOFF = payoff
    try:
        for i, s1 in enumerate(STRATEGIES):
            for j, s2 in enumerate(STRATEGIES):
                for rep in range(repetitions):
                    seed = stable_seed(BASE_SEED, "tensor", epsilon, rep, i, j)
                    tensor[rep, i, j] = play_match(s1, s2, turns, epsilon, seed)[0]
    finally:
        sim.PAYOFF = original
    return tensor


def replicator(matrix: np.ndarray, x0: np.ndarray, generations: int) -> np.ndarray:
    x = x0.copy()
    hist = [x.copy()]
    for _ in range(generations):
        fit = matrix @ x
        phi = float(x @ fit)
        x = x * fit / phi
        x = np.maximum(x, 0)
        x = x / x.sum()
        hist.append(x.copy())
    return np.asarray(hist)


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# R2. Tournament WITH same-strategy self-play.
# --------------------------------------------------------------------------- #
def selfplay_tables() -> Dict[str, object]:
    out = {}
    for eps, tag in [(0.00, "noise0"), (0.05, "noise005")]:
        _, rows = tournament(eps, include_self_play=True)
        write_csv(DATA / f"tournament_selfplay_{tag}.csv", rows)
        out[tag] = [(r["rank"], r["strategy"], round(r["mean"], 4), round(r["sd"], 4)) for r in rows]
    return out


# --------------------------------------------------------------------------- #
# R3. Rare-invader Moran process (single mutant), exact + simulated.
# --------------------------------------------------------------------------- #
def moran_fixation_exact(a_II, a_IR, a_RI, a_RR, N, w=1.0) -> float:
    """Exact fixation probability of ONE invader in N-1 residents."""
    def fI(k):
        pi = ((k - 1) * a_II + (N - k) * a_IR) / (N - 1)
        return max(1e-9, 1 - w + w * pi)

    def fR(k):
        pi = (k * a_RI + (N - k - 1) * a_RR) / (N - 1)
        return max(1e-9, 1 - w + w * pi)

    # rho_1 = 1 / (1 + sum_{m=1}^{N-1} prod_{k=1}^{m} fR(k)/fI(k))
    log_prod = 0.0
    total = 0.0
    for m in range(1, N):
        log_prod += math.log(fR(m)) - math.log(fI(m))
        total += math.exp(log_prod)
    return 1.0 / (1.0 + total)


def moran_fixation_sim(invader, matrix, N, w=1.0, trials=2000, epsilon=0.05):
    """Stochastic single-mutant Moran, fitness from composition counts (2 types)."""
    I, R = N_IDX[invader], N_IDX[RECIP]
    a_II, a_IR = matrix[I, I], matrix[I, R]
    a_RI, a_RR = matrix[R, I], matrix[R, R]
    successes = 0
    steps_list = []
    for t in range(trials):
        rng = random.Random(stable_seed(BASE_SEED, "moran_rare", invader, N, t))
        k = 1  # number of invaders
        steps = 0
        while 0 < k < N and steps < 200000:
            steps += 1
            piI = ((k - 1) * a_II + (N - k) * a_IR) / (N - 1)
            piR = (k * a_RI + (N - k - 1) * a_RR) / (N - 1)
            fI = max(1e-9, 1 - w + w * piI)
            fR = max(1e-9, 1 - w + w * piR)
            tot = k * fI + (N - k) * fR
            # choose reproducer proportional to fitness
            if rng.random() < (k * fI) / tot:
                birth_invader = True
            else:
                birth_invader = False
            # choose death uniformly
            death_invader = rng.random() < k / N
            if birth_invader and not death_invader:
                k += 1
            elif not birth_invader and death_invader:
                k -= 1
        steps_list.append(steps)
        if k == N:
            successes += 1
    lo, hi = wilson_interval(successes, trials)
    return successes, trials, successes / trials, lo, hi, float(np.mean(steps_list))


def rare_invader_moran(matrix) -> List[Dict[str, object]]:
    rows = []
    invaders = [s for s in STRATEGIES if s != RECIP]
    R = N_IDX[RECIP]
    for N in [10, 25, 50, 100]:
        for inv in invaders:
            I = N_IDX[inv]
            exact = moran_fixation_exact(
                matrix[I, I], matrix[I, R], matrix[R, I], matrix[R, R], N)
            row = {
                "invader": inv, "resident": RECIP, "N": N,
                "neutral_1_over_N": round(1.0 / N, 5),
                "fixation_exact": round(exact, 5),
                "ratio_to_neutral": round(exact / (1.0 / N), 3),
            }
            # stochastic cross-check only at N=10 (cheap, validates the exact value)
            if N == 10:
                s, tr, p, lo, hi, mst = moran_fixation_sim(inv, matrix, N, trials=3000)
                row.update({
                    "fixation_sim": round(p, 5),
                    "sim_trials": tr,
                    "sim_ci_low": round(lo, 5),
                    "sim_ci_high": round(hi, 5),
                    "mean_absorption_steps": round(mst, 1),
                })
            else:
                row.update({"fixation_sim": "", "sim_trials": "",
                            "sim_ci_low": "", "sim_ci_high": "", "mean_absorption_steps": ""})
            rows.append(row)
    rows.sort(key=lambda r: (r["N"], -r["fixation_exact"]))
    write_csv(DATA / "moran_rare_invader.csv", rows)

    # Figure 7: fixation vs N against the neutral 1/N benchmark.
    from collections import defaultdict
    Ns = [10, 25, 50, 100]
    inv_order = ["Loyalist Brand", "Forgiving Brand", "Patient Brand", "Pragmatic Brand",
                 "Erratic Brand", "Opportunist Brand", "Vindictive Brand"]
    byinv = defaultdict(dict)
    for r in rows:
        byinv[r["invader"]][r["N"]] = r["fixation_exact"]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    cmap = plt.get_cmap("tab10")
    for i, inv in enumerate(inv_order):
        ax.plot(Ns, [byinv[inv][N] for N in Ns], marker="o", label=inv, color=cmap(i))
    ax.plot(Ns, [1.0 / N for N in Ns], "k--", linewidth=1.3, label="Neutral drift (1/N)")
    ax.set_xlabel("Population size $N$")
    ax.set_ylabel("Fixation probability of a single invader")
    ax.set_title("Rare-invader Moran test vs. Reciprocator incumbent (noise = 0.05)")
    ax.set_xscale("log"); ax.set_xticks(Ns); ax.set_xticklabels(Ns)
    ax.grid(alpha=0.25); ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "fig7_moran_rare.pdf"); plt.close(fig)
    return rows


# --------------------------------------------------------------------------- #
# R7a. Paired bootstrap: top-two strategies in the noisy tournament.
# --------------------------------------------------------------------------- #
def paired_topclose(epsilon=0.05, reps=50, boot=10000):
    scores, rows = tournament(epsilon, repetitions=reps)
    a, b = rows[0]["strategy"], rows[1]["strategy"]
    da = np.asarray(scores[a]); db = np.asarray(scores[b])
    diff = da - db  # paired by repetition (matched seeds)
    obs = float(diff.mean())
    rng = np.random.default_rng(BASE_SEED)
    boots = np.array([rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(boot)])
    ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    # two-sided bootstrap p-value for H0: mean diff = 0
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    result = {
        "epsilon": epsilon, "top1": a, "top2": b,
        "mean_diff": round(obs, 4),
        "ci_low": round(ci[0], 4), "ci_high": round(ci[1], 4),
        "boot_p_value": round(float(p), 4),
        "significant_at_05": bool(ci[0] > 0 or ci[1] < 0),
    }
    write_csv(DATA / "toptwo_paired_bootstrap.csv", [result])
    return result


# --------------------------------------------------------------------------- #
# R7b. Rank stability across independent random seeds.
# --------------------------------------------------------------------------- #
def rank_stability(epsilon=0.05, n_seeds=40, reps=20):
    counts = {s: {r: 0 for r in range(1, len(STRATEGIES) + 1)} for s in STRATEGIES}
    modal_top = {}
    saved = sim.BASE_SEED
    try:
        for seed in range(n_seeds):
            sim.BASE_SEED = 100000 + seed
            _, rows = tournament(epsilon, repetitions=reps)
            for row in rows:
                counts[row["strategy"]][row["rank"]] += 1
    finally:
        sim.BASE_SEED = saved
    rows = []
    for s in STRATEGIES:
        dist = counts[s]
        modal = max(dist, key=dist.get)
        rows.append({
            "strategy": s,
            "modal_rank": modal,
            "modal_rank_freq": round(dist[modal] / n_seeds, 3),
            "prob_top2": round((dist[1] + dist[2]) / n_seeds, 3),
            "prob_bottom2": round((dist[len(STRATEGIES)] + dist[len(STRATEGIES) - 1]) / n_seeds, 3),
            "n_seeds": n_seeds,
        })
    rows.sort(key=lambda r: r["modal_rank"])
    write_csv(DATA / "rank_stability_noise005.csv", rows)
    return rows


# --------------------------------------------------------------------------- #
# R7c. Ecological dynamics with a bootstrap confidence band.
# --------------------------------------------------------------------------- #
def ecology_band(tensor, generations=200, n_boot=400):
    reps = tensor.shape[0]
    x0 = np.ones(len(STRATEGIES)) / len(STRATEGIES)
    point = replicator(tensor.mean(axis=0), x0, generations)
    rng = np.random.default_rng(BASE_SEED)
    draws = np.zeros((n_boot, generations + 1, len(STRATEGIES)))
    for b in range(n_boot):
        idx = rng.integers(0, reps, size=reps)
        A = tensor[idx].mean(axis=0)
        draws[b] = replicator(A, x0, generations)
    lo = np.percentile(draws, 2.5, axis=0)
    hi = np.percentile(draws, 97.5, axis=0)

    # figure
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    gens = np.arange(generations + 1)
    cmap = plt.get_cmap("tab10")
    for i, s in enumerate(STRATEGIES):
        ax.plot(gens, point[:, i], color=cmap(i), label=s, linewidth=1.6)
        ax.fill_between(gens, lo[:, i], hi[:, i], color=cmap(i), alpha=0.18)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Population share")
    ax.set_title("Ecological dynamics with 95% bootstrap band (noise = 0.05)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(FIG / "fig6_ecology_band.pdf")
    plt.close(fig)

    # final-generation shares with band
    rows = []
    for i, s in enumerate(STRATEGIES):
        rows.append({
            "strategy": s,
            "final_share_point": round(float(point[-1, i]), 5),
            "final_share_ci_low": round(float(lo[-1, i]), 5),
            "final_share_ci_high": round(float(hi[-1, i]), 5),
        })
    rows.sort(key=lambda r: r["final_share_point"], reverse=True)
    write_csv(DATA / "ecology_final_band.csv", rows)
    return rows


# --------------------------------------------------------------------------- #
# R6a. Forgiveness-probability sweep.
# --------------------------------------------------------------------------- #
def forgiveness_sweep(epsilon=0.05, reps=20, generations=200):
    rows = []
    original = sim.choose_action.__defaults__
    x0 = np.ones(len(STRATEGIES)) / len(STRATEGIES)
    for p in [0.0, 0.1, 0.2, 0.33, 0.5, 0.7, 1.0]:
        # patch default forgiveness probability
        sim.choose_action.__defaults__ = (p,)
        _, trows = tournament(epsilon, repetitions=reps)
        forg_rank = next(r["rank"] for r in trows if r["strategy"] == "Forgiving Brand")
        forg_mean = next(r["mean"] for r in trows if r["strategy"] == "Forgiving Brand")
        tensor = pairwise_tensor(epsilon, repetitions=reps)
        hist = replicator(tensor.mean(axis=0), x0, generations)
        final = hist[-1]
        winner = STRATEGIES[int(np.argmax(final))]
        rows.append({
            "forgiveness_probability": p,
            "forgiving_tournament_rank": forg_rank,
            "forgiving_tournament_mean": round(forg_mean, 4),
            "forgiving_final_share": round(float(final[N_IDX["Forgiving Brand"]]), 4),
            "patient_final_share": round(float(final[N_IDX["Patient Brand"]]), 4),
            "ecology_winner": winner,
        })
    sim.choose_action.__defaults__ = original
    write_csv(DATA / "robust_forgiveness.csv", rows)
    return rows


# --------------------------------------------------------------------------- #
# R6b. Match-length sweep.
# --------------------------------------------------------------------------- #
def matchlength_sweep(epsilon=0.05, reps=20):
    rows = []
    for T in [50, 100, 200, 400]:
        scores = {s: [] for s in STRATEGIES}
        for rep in range(reps):
            totals = {s: 0.0 for s in STRATEGIES}; counts = {s: 0 for s in STRATEGIES}
            for i, s1 in enumerate(STRATEGIES):
                for j, s2 in enumerate(STRATEGIES):
                    if j <= i:
                        continue
                    seed = stable_seed(BASE_SEED, "mlen", epsilon, T, rep, i, j)
                    p1, p2 = play_match(s1, s2, T, epsilon, seed)
                    totals[s1] += p1; counts[s1] += 1
                    totals[s2] += p2; counts[s2] += 1
            for s in STRATEGIES:
                scores[s].append(totals[s] / counts[s])
        means = {s: float(np.mean(scores[s])) for s in STRATEGIES}
        order = sorted(STRATEGIES, key=lambda s: means[s], reverse=True)
        rows.append({
            "match_length": T,
            "rank1": order[0], "rank2": order[1], "rank3": order[2],
            "loyalist_mean": round(means["Loyalist Brand"], 4),
            "forgiving_mean": round(means["Forgiving Brand"], 4),
        })
    write_csv(DATA / "robust_matchlength.csv", rows)
    return rows


# --------------------------------------------------------------------------- #
# R6c. Payoff-matrix robustness (ecology winner under alternative T,R,P,S).
# --------------------------------------------------------------------------- #
def payoff_robustness(epsilon=0.05, reps=20, generations=200):
    variants = {
        "(5,3,1,0) baseline": {(sim.C, sim.C): (3, 3), (sim.C, sim.D): (0, 5),
                               (sim.D, sim.C): (5, 0), (sim.D, sim.D): (1, 1)},
        "(5,4,2,0)": {(sim.C, sim.C): (4, 4), (sim.C, sim.D): (0, 5),
                      (sim.D, sim.C): (5, 0), (sim.D, sim.D): (2, 2)},
        "(4,3,1,0)": {(sim.C, sim.C): (3, 3), (sim.C, sim.D): (0, 4),
                      (sim.D, sim.C): (4, 0), (sim.D, sim.D): (1, 1)},
        "(6,3,1,0)": {(sim.C, sim.C): (3, 3), (sim.C, sim.D): (0, 6),
                      (sim.D, sim.C): (6, 0), (sim.D, sim.D): (1, 1)},
    }
    x0 = np.ones(len(STRATEGIES)) / len(STRATEGIES)
    rows = []
    saved_reward = sim.REWARD
    for name, payoff in variants.items():
        # Pragmatic (WSLS) threshold uses REWARD == R (the CC payoff)
        sim.REWARD = payoff[(sim.C, sim.C)][0]
        tensor = pairwise_tensor(epsilon, reps, payoff=payoff)
        hist = replicator(tensor.mean(axis=0), x0, generations)
        final = hist[-1]
        order = np.argsort(final)[::-1]
        rows.append({
            "payoff_TRPS": name,
            "ecology_winner": STRATEGIES[order[0]],
            "ecology_second": STRATEGIES[order[1]],
            "forgiving_final": round(float(final[N_IDX["Forgiving Brand"]]), 4),
            "patient_final": round(float(final[N_IDX["Patient Brand"]]), 4),
            "opportunist_final": round(float(final[N_IDX["Opportunist Brand"]]), 4),
            "vindictive_final": round(float(final[N_IDX["Vindictive Brand"]]), 4),
        })
    sim.REWARD = saved_reward
    write_csv(DATA / "robust_payoff.csv", rows)
    return rows


# --------------------------------------------------------------------------- #
# R6d. Selection-intensity robustness (Moran, rare invader, N=50).
# --------------------------------------------------------------------------- #
def selection_intensity(matrix, N=50):
    rows = []
    R = N_IDX[RECIP]
    for w in [0.05, 0.1, 0.25, 0.5, 1.0]:
        for inv in [s for s in STRATEGIES if s != RECIP]:
            I = N_IDX[inv]
            ex = moran_fixation_exact(matrix[I, I], matrix[I, R],
                                      matrix[R, I], matrix[R, R], N, w=w)
            rows.append({"selection_strength": w, "invader": inv, "N": N,
                         "fixation_exact": round(ex, 5),
                         "ratio_to_neutral": round(ex / (1.0 / N), 3)})
    write_csv(DATA / "robust_selection_intensity.csv", rows)
    return rows


# --------------------------------------------------------------------------- #
# R6e. Initial-composition robustness for the ecology.
# --------------------------------------------------------------------------- #
def initial_composition(tensor, generations=200):
    A = tensor.mean(axis=0)
    rng = np.random.default_rng(BASE_SEED)
    rows = []
    n = len(STRATEGIES)
    configs = {"equal": np.ones(n) / n,
               "exploiter_heavy": None, "cooperator_heavy": None}
    # exploiter-heavy: 50% mass on Opportunist+Vindictive
    eh = np.ones(n)
    eh[N_IDX["Opportunist Brand"]] = 4.0
    eh[N_IDX["Vindictive Brand"]] = 4.0
    configs["exploiter_heavy"] = eh / eh.sum()
    ch = np.ones(n)
    ch[N_IDX["Loyalist Brand"]] = 4.0
    ch[N_IDX["Forgiving Brand"]] = 4.0
    configs["cooperator_heavy"] = ch / ch.sum()
    # plus 20 random Dirichlet starts, record winner distribution
    winners = {}
    for _ in range(20):
        x0 = rng.dirichlet(np.ones(n))
        w = STRATEGIES[int(np.argmax(replicator(A, x0, generations)[-1]))]
        winners[w] = winners.get(w, 0) + 1
    for name, x0 in configs.items():
        final = replicator(A, x0, generations)[-1]
        order = np.argsort(final)[::-1]
        rows.append({
            "initial_composition": name,
            "ecology_winner": STRATEGIES[order[0]],
            "ecology_second": STRATEGIES[order[1]],
            "forgiving_final": round(float(final[N_IDX["Forgiving Brand"]]), 4),
            "patient_final": round(float(final[N_IDX["Patient Brand"]]), 4),
        })
    rows.append({"initial_composition": "20 random Dirichlet starts",
                 "ecology_winner": "|".join(f"{k}:{v}" for k, v in sorted(winners.items(), key=lambda kv: -kv[1])),
                 "ecology_second": "", "forgiving_final": "", "patient_final": ""})
    write_csv(DATA / "robust_initial_composition.csv", rows)
    return rows


def main():
    print("Building pairwise payoff tensor (epsilon=0.05, 50 reps)...")
    tensor = pairwise_tensor(0.05, repetitions=50)
    matrix = tensor.mean(axis=0)

    summary = {}
    print("R2  self-play tables...")
    summary["selfplay"] = selfplay_tables()
    print("R3  rare-invader Moran (exact + simulated)...")
    summary["rare_invader"] = rare_invader_moran(matrix)
    print("R7a top-two paired bootstrap...")
    summary["toptwo"] = paired_topclose()
    print("R7b rank stability...")
    summary["rank_stability"] = rank_stability()
    print("R7c ecology bootstrap band...")
    summary["ecology_band"] = ecology_band(tensor)
    print("R6a forgiveness sweep...")
    summary["forgiveness"] = forgiveness_sweep()
    print("R6b match-length sweep...")
    summary["matchlength"] = matchlength_sweep()
    print("R6c payoff robustness...")
    summary["payoff"] = payoff_robustness()
    print("R6d selection intensity...")
    summary["selection"] = selection_intensity(matrix)
    print("R6e initial composition...")
    summary["initial_composition"] = initial_composition(tensor)

    with (DATA / "extended_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print("DONE. Wrote extended CSVs, figures, and extended_summary.json")


if __name__ == "__main__":
    main()
