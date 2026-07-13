"""Reproducible core simulations for:
Provocable Forgiveness in Noisy Brand-Consumer Systems:
An Agent-Based Study of Repeated Interaction (NEJCS, revised version).

Run:
    python simulation.py

This script produces the headline leaderboards (with and without same-strategy
self-play), the noise sweep, the replicator-dynamics ecology, and the
equal-frequency Moran test. The extended analyses requested by the reviewer
(rare-invader Moran across population sizes, the self-play leaderboard table,
the robustness battery, and the statistical-uncertainty analyses) are in the
companion script ``analysis_extended.py``.

The population analyses (ecology and Moran) use the full pairwise payoff matrix
INCLUDING its diagonal, so same-type encounters are part of every strategy's
fitness. Only the descriptive leaderboard optionally excludes self-play.

The script creates CSV tables in ./data and publication figures in ./figures.
It has no dependency on the Axelrod package; the eight strategies are implemented
explicitly so the paper can be regenerated in a minimal Python environment.
Seeds are documented in config.json; pinned versions in requirements.txt.
"""
from __future__ import annotations

import csv
import hashlib
import math
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

C, D = "C", "D"
REWARD = 3
PAYOFF: Dict[Tuple[str, str], Tuple[int, int]] = {
    (C, C): (3, 3),
    (C, D): (0, 5),
    (D, C): (5, 0),
    (D, D): (1, 1),
}

STRATEGIES: List[str] = [
    "Loyalist Brand",
    "Opportunist Brand",
    "Reciprocator Brand",
    "Forgiving Brand",
    "Vindictive Brand",
    "Pragmatic Brand",
    "Patient Brand",
    "Erratic Brand",
]

BASE_SEED = 2026
TURNS = 200
TOURNAMENT_REPS = 50
SWEEP_REPS = 20
NOISE_GRID = [0.00, 0.02, 0.05, 0.10, 0.15, 0.20]
ECOLOGY_GENERATIONS = 200
MORAN_TRIALS = 200


def stable_seed(*parts: object) -> int:
    """Return a platform-independent pseudo-random seed."""
    text = "|".join(map(str, parts))
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16) % (2**32 - 1)


def flip(action: str) -> str:
    return D if action == C else C


def choose_action(
    strategy: str,
    my_history: Sequence[str],
    opponent_history: Sequence[str],
    my_payoffs: Sequence[int],
    rng: random.Random,
    forgiveness_probability: float = 0.33,
) -> str:
    """Strategy rule using realised/observed past actions."""
    if strategy == "Loyalist Brand":
        return C
    if strategy == "Opportunist Brand":
        return D
    if strategy == "Reciprocator Brand":
        return C if not opponent_history else opponent_history[-1]
    if strategy == "Forgiving Brand":
        if not opponent_history or opponent_history[-1] == C:
            return C
        return C if rng.random() < forgiveness_probability else D
    if strategy == "Vindictive Brand":
        return D if D in opponent_history else C
    if strategy == "Pragmatic Brand":
        if not my_history:
            return C
        return my_history[-1] if my_payoffs[-1] >= REWARD else flip(my_history[-1])
    if strategy == "Patient Brand":
        if len(opponent_history) < 2:
            return C
        return D if opponent_history[-1] == D and opponent_history[-2] == D else C
    if strategy == "Erratic Brand":
        return C if rng.random() < 0.5 else D
    raise ValueError(f"Unknown strategy: {strategy}")


def apply_noise(action: str, epsilon: float, rng: random.Random) -> str:
    """Implementation/perception noise: realised action flips with probability epsilon."""
    return flip(action) if rng.random() < epsilon else action


def play_match(
    strategy_a: str,
    strategy_b: str,
    turns: int = TURNS,
    epsilon: float = 0.0,
    seed: int = BASE_SEED,
) -> Tuple[float, float]:
    """Play one noisy IPD match and return per-round payoffs."""
    rng = random.Random(seed)
    a_hist: List[str] = []
    b_hist: List[str] = []
    a_payoffs: List[int] = []
    b_payoffs: List[int] = []

    for _ in range(turns):
        intended_a = choose_action(strategy_a, a_hist, b_hist, a_payoffs, rng)
        intended_b = choose_action(strategy_b, b_hist, a_hist, b_payoffs, rng)
        realised_a = apply_noise(intended_a, epsilon, rng)
        realised_b = apply_noise(intended_b, epsilon, rng)
        payoff_a, payoff_b = PAYOFF[(realised_a, realised_b)]
        a_hist.append(realised_a)
        b_hist.append(realised_b)
        a_payoffs.append(payoff_a)
        b_payoffs.append(payoff_b)

    return sum(a_payoffs) / turns, sum(b_payoffs) / turns


def tournament(
    epsilon: float,
    repetitions: int = TOURNAMENT_REPS,
    turns: int = TURNS,
    include_self_play: bool = False,
) -> Tuple[Dict[str, List[float]], List[Dict[str, object]]]:
    """Round-robin tournament. By default, same-strategy self-play is excluded."""
    scores: Dict[str, List[float]] = {s: [] for s in STRATEGIES}

    for rep in range(repetitions):
        totals = {s: 0.0 for s in STRATEGIES}
        counts = {s: 0 for s in STRATEGIES}
        for i, s1 in enumerate(STRATEGIES):
            for j, s2 in enumerate(STRATEGIES):
                if j < i or (not include_self_play and i == j):
                    continue
                seed = stable_seed(BASE_SEED, "tournament", epsilon, rep, i, j)
                p1, p2 = play_match(s1, s2, turns, epsilon, seed)
                totals[s1] += p1
                counts[s1] += 1
                totals[s2] += p2
                counts[s2] += 1
        for s in STRATEGIES:
            scores[s].append(totals[s] / counts[s])

    rows = []
    for s in STRATEGIES:
        values = np.asarray(scores[s])
        rows.append(
            {
                "strategy": s,
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)),
                "n": repetitions,
                "se": float(values.std(ddof=1) / math.sqrt(repetitions)),
            }
        )
    rows.sort(key=lambda r: r["mean"], reverse=True)
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return scores, rows


def pairwise_matrix(epsilon: float, repetitions: int = 20, turns: int = TURNS) -> np.ndarray:
    """Expected payoff matrix A where A[i, j] is payoff of i against j."""
    n = len(STRATEGIES)
    matrix = np.zeros((n, n))
    for i, s1 in enumerate(STRATEGIES):
        for j, s2 in enumerate(STRATEGIES):
            vals = []
            for rep in range(repetitions):
                seed = stable_seed(BASE_SEED, "matrix", epsilon, rep, i, j)
                vals.append(play_match(s1, s2, turns, epsilon, seed)[0])
            matrix[i, j] = float(np.mean(vals))
    return matrix


def ecological_dynamics(
    epsilon: float = 0.05,
    generations: int = ECOLOGY_GENERATIONS,
    matrix_repetitions: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Replicator dynamics with proportional reproduction from an equal-share population."""
    matrix = pairwise_matrix(epsilon, repetitions=matrix_repetitions)
    x = np.ones(len(STRATEGIES)) / len(STRATEGIES)
    history = [x.copy()]
    for _ in range(generations):
        fitness = matrix @ x
        population_mean = float(x @ fitness)
        x = x * fitness / population_mean
        # Guard against numerical drift.
        x = np.maximum(x, 0)
        x = x / x.sum()
        history.append(x.copy())
    return np.asarray(history), matrix


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    phat = successes / n
    denom = 1 + z**2 / n
    centre = phat + z**2 / (2 * n)
    radius = z * math.sqrt((phat * (1 - phat) + z**2 / (4 * n)) / n)
    return (centre - radius) / denom, (centre + radius) / denom


def moran_fixation(
    invader: str,
    resident: str = "Reciprocator Brand",
    initial_invaders: int = 5,
    initial_residents: int = 5,
    trials: int = MORAN_TRIALS,
    epsilon: float = 0.05,
    selection_strength: float = 1.0,
) -> Dict[str, object]:
    """Finite-population Moran process with fitness-proportionate birth and random death.

    Fitness is computed from the current population composition using the expected pairwise
    payoff matrix. This reduces single-match noise in the birth-death process and makes the
    invasion test interpretable as a finite-population analogue of the ecological analysis.
    """
    strategies = STRATEGIES
    matrix = pairwise_matrix(epsilon, repetitions=20)
    index = {s: i for i, s in enumerate(strategies)}
    n_agents = initial_invaders + initial_residents
    successes = 0
    steps_to_absorption: List[int] = []

    for trial in range(trials):
        rng = random.Random(stable_seed(BASE_SEED, "moran", invader, trial))
        population = [invader] * initial_invaders + [resident] * initial_residents
        steps = 0
        while len(set(population)) > 1 and steps < 10000:
            steps += 1
            fitnesses = []
            for i, s in enumerate(population):
                payoff = sum(matrix[index[s], index[population[j]]] for j in range(n_agents) if j != i) / (n_agents - 1)
                fitness = max(1e-9, 1 - selection_strength + selection_strength * payoff)
                fitnesses.append(float(fitness))
            total_fitness = sum(fitnesses)
            threshold = rng.random() * total_fitness
            cumulative = 0.0
            reproducer = 0
            for i, fitness in enumerate(fitnesses):
                cumulative += fitness
                if cumulative >= threshold:
                    reproducer = i
                    break
            death = rng.randrange(n_agents)
            population[death] = population[reproducer]
        steps_to_absorption.append(steps)
        if all(agent == invader for agent in population):
            successes += 1

    low, high = wilson_interval(successes, trials)
    return {
        "invader": invader,
        "resident": resident,
        "successes": successes,
        "trials": trials,
        "fixation_probability": successes / trials,
        "ci_low": low,
        "ci_high": high,
        "mean_absorption_steps": float(np.mean(steps_to_absorption)),
    }


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_figures(results_dir: Path, figure_dir: Path) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)

    # Boxplots: noise 0 and 0.05.
    for epsilon, filename in [(0.00, "fig1_boxplot_noise0.pdf"), (0.05, "fig2_boxplot_noise005.pdf")]:
        scores, rows = tournament(epsilon)
        order = [row["strategy"] for row in rows]
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        ax.boxplot([scores[s] for s in order], tick_labels=order, vert=True, showmeans=False)
        ax.set_ylabel("Mean payoff per round")
        ax.set_title(f"Strategy payoff distributions (noise = {epsilon:.2f})")
        ax.tick_params(axis="x", labelrotation=35)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(figure_dir / filename)
        plt.close(fig)

    # Noise sweep.
    sweep_rows = []
    sweep_values: Dict[str, List[float]] = {s: [] for s in STRATEGIES}
    for epsilon in NOISE_GRID:
        _, rows = tournament(epsilon, repetitions=SWEEP_REPS)
        row_by_strategy = {r["strategy"]: r for r in rows}
        for s in STRATEGIES:
            mean = float(row_by_strategy[s]["mean"])
            sweep_values[s].append(mean)
            sweep_rows.append({"epsilon": epsilon, "strategy": s, "mean": mean, "sd": row_by_strategy[s]["sd"], "n": SWEEP_REPS})
    write_csv(results_dir / "noise_sweep.csv", sweep_rows)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for s in STRATEGIES:
        ax.plot(NOISE_GRID, sweep_values[s], marker="o", label=s)
    ax.set_xlabel("Communication noise $\\epsilon$")
    ax.set_ylabel("Mean payoff per round")
    ax.set_title("Robustness of marketing strategies to communication noise")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(figure_dir / "fig3_noise_sweep.pdf")
    plt.close(fig)

    # Ecology.
    history, matrix = ecological_dynamics(epsilon=0.05)
    ecology_rows = []
    for generation, shares in enumerate(history):
        for strategy, share in zip(STRATEGIES, shares):
            ecology_rows.append({"generation": generation, "strategy": strategy, "population_share": float(share)})
    write_csv(results_dir / "ecology.csv", ecology_rows)
    write_csv(
        results_dir / "pairwise_matrix_noise005.csv",
        [
            {"strategy": STRATEGIES[i], **{STRATEGIES[j]: matrix[i, j] for j in range(len(STRATEGIES))}}
            for i in range(len(STRATEGIES))
        ],
    )
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.stackplot(range(history.shape[0]), history.T, labels=STRATEGIES)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Population share")
    ax.set_title("Ecological dynamics in a noisy market (noise = 0.05)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(figure_dir / "fig4_ecology.pdf")
    plt.close(fig)

    # Moran process.
    moran_rows = []
    for invader in [s for s in STRATEGIES if s != "Reciprocator Brand"]:
        moran_rows.append(moran_fixation(invader))
    moran_rows.sort(key=lambda r: r["fixation_probability"], reverse=True)
    write_csv(results_dir / "moran.csv", moran_rows)
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    xs = np.arange(len(moran_rows))
    probs = np.asarray([r["fixation_probability"] for r in moran_rows])
    yerr = np.vstack([
        probs - np.asarray([r["ci_low"] for r in moran_rows]),
        np.asarray([r["ci_high"] for r in moran_rows]) - probs,
    ])
    ax.bar(xs, probs, yerr=yerr, capsize=4)
    ax.axhline(0.5, linestyle="--", linewidth=1, label="Neutral drift (0.50)")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["invader"] for r in moran_rows], rotation=35, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fixation probability vs. Reciprocator")
    ax.set_title("Moran-process invasion test (5 vs. 5, noise = 0.05)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "fig5_moran.pdf")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    figure_dir = root / "figures"
    data_dir.mkdir(exist_ok=True)
    figure_dir.mkdir(exist_ok=True)

    # Main tournament tables.
    for epsilon, name in [(0.00, "tournament_noise0.csv"), (0.05, "tournament_noise005.csv")]:
        _, rows = tournament(epsilon)
        write_csv(data_dir / name, rows)

    save_figures(data_dir, figure_dir)
    print(f"Wrote tables to {data_dir}")
    print(f"Wrote figures to {figure_dir}")


if __name__ == "__main__":
    main()
