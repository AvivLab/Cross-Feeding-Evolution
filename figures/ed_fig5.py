"""Extended Data Fig. 4: population size over time in the null and energy-graded models.

    python figures/ed_fig5.py       # writes ed_fig5.pdf and ed_fig5.npz; prints the mean sizes

Repeats the first 1000 simulations of the main set in each condition: the null model started at 1000 organisms (the
null-model baseline of Fig. 3a, b) and the energy-graded model at three Y.
The sizes are kept in output/ed_fig5.npz; delete that file to simulate again (several minutes).
"""
# AI-WRITTEN (Claude Code, 2026-12), new.
import os
from concurrent.futures import ProcessPoolExecutor

from common import GREEN, NULL_N0, OUT, PURPLE, sizes_after_steps
import matplotlib.pyplot as plt
import numpy as np

from experiments import BLOCK, draw_params, run_seed
from model import simulate

PANELS = [  # (variant, Y, N0, title, colour)
    ("a", 1.0, NULL_N0, "Null model, started with 1000", GREEN),
    ("e", 1e-4, 100, "Energy-graded model, $Y = 10^{-4}$", PURPLE),
    ("e", 1.0, 100, "Energy-graded model, $Y = 1$", PURPLE),
    ("e", 10.0, 100, "Energy-graded model, $Y = 10$", PURPLE),
]
EXAMPLES = 50  # individual simulations drawn: the first 50, not selected
INK = "#191919"


def key(variant, Y, N0):
    """Name of a condition's array in ed_fig5.npz, e.g. 'e_10' or 'a_1_N1000'."""
    return f"{variant}_{Y:g}" + ("" if N0 == 100 else f"_N{N0}")


def sizes(job):
    """Population size at the start and after every time step of block-0 run r; 0 once extinct."""
    r, p = job
    N = np.zeros(p.steps + 1, dtype=int)
    N[0] = p.N0
    result = simulate(p, run_seed(0, r))
    after = sizes_after_steps(p, result)
    N[1:len(after) + 1] = after
    assert N[-1] == len(result.A)
    return N


def load():
    """{key: sizes of the condition's 1000 runs (runs x steps + 1)}, from OUT/ed_fig5.npz; missing ones simulated."""
    cache = os.path.join(OUT, "ed_fig5.npz")
    data = dict(np.load(cache)) if os.path.exists(cache) else {}
    missing = [(v, Y, N0) for v, Y, N0, _, _ in PANELS if key(v, Y, N0) not in data]
    if missing:
        with ProcessPoolExecutor() as pool:
            for v, Y, N0 in missing:
                params = draw_params(v, Y, BLOCK, N0=N0)
                data[key(v, Y, N0)] = np.array(list(pool.map(sizes, enumerate(params), chunksize=4)))
        np.savez_compressed(cache, **data)
    return data


def time_average(n):
    """Mean size over the start and every time step, up to extinction (the printed mean sizes)."""
    end = int(np.argmax(n == 0)) if (n == 0).any() else len(n) - 1
    return n[:end + 1].mean()


def main():
    data = load()
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True, sharey=True)
    for ax, letter, (variant, Y, N0, title, color) in zip(axes.flat, "abcd", PANELS):
        N = data[key(variant, Y, N0)]
        steps, survived = np.arange(N.shape[1]), N[:, -1] > 0
        for n in N[:EXAMPLES]:
            ax.plot(steps, np.where(n > 0, n, np.nan), color=color, lw=0.5, alpha=0.4)
        ax.plot(steps, N[survived].mean(axis=0), color=INK, lw=1.8, label="Mean, surviving populations")
        ax.plot(steps, N.mean(axis=0), color=INK, lw=1.8, ls=(0, (3, 1.5)), label="Mean, all simulations")
        ax.set_title(title, fontsize=9, color=INK, pad=4)
        ax.text(-0.1, 1.03, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
        ax.grid(True, alpha=0.25, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        averages = np.array([time_average(n) for n in N])
        print(f"{title}: {100 * np.mean(~survived):.1f}% extinct; mean size at the last step "
              f"{N[survived, -1].mean():.0f} (survivors), {N[:, -1].mean():.0f} (all); "
              f"averaged over time steps up to extinction {averages[survived].mean():.0f} (survivors), "
              f"{averages.mean():.0f} (all)")
    axes[0, 0].set(yscale="log", xlim=(0, 1000), ylim=(1, None))   # shared by all four panels
    for ax in axes[1]:
        ax.set_xlabel("Time step")
    for ax in axes[:, 0]:
        ax.set_ylabel("Population size $N$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="0.5", lw=0.8))
    labels.append(f"First {EXAMPLES} simulations")
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.5, w_pad=1.5)
    fig.savefig(os.path.join(OUT, "ed_fig5.pdf"))


if __name__ == "__main__":
    main()
