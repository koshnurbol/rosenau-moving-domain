"""Generate the domain and physical-energy figures used by the article."""

from __future__ import annotations

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import experiments as X


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.5,
        "axes.linewidth": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 8,
    }
)
GRID = {"color": "0.88", "lw": 0.4}
T = 1.0


def make_domains() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.35), sharey=True)
    times = np.linspace(0.0, T, 400)
    cases = (
        ("H1", "(H1) contracting"),
        ("H2", "(H2) expanding"),
        ("H3", "(H3) mixed"),
    )
    for axis, (kind, label) in zip(axes, cases):
        problem = X.geometry(kind, T)
        alpha = problem["alpha"](times) * np.ones_like(times)
        beta = problem["beta"](times) * np.ones_like(times)
        axis.fill_betweenx(times, alpha, beta, color="0.90", lw=0, zorder=1)
        axis.plot(alpha, times, "k-", lw=1.1, zorder=3)
        axis.plot(beta, times, "k-", lw=1.1, zorder=3)
        middle = len(times) // 2
        axis.annotate(
            r"$\alpha(t)$",
            xy=(alpha[middle], times[middle]),
            xytext=(-15, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8,
        )
        axis.annotate(
            r"$\beta(t)$",
            xy=(beta[middle], times[middle]),
            xytext=(15, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8,
        )
        axis.set(
            xlim=(-0.42, 1.42),
            ylim=(0.0, T),
            xticks=(0.0, 0.5, 1.0),
            xlabel=r"$x$",
            title=label,
        )
        axis.xaxis.labelpad = 1.5
        axis.title.set_fontsize(9)
        axis.grid(zorder=0, **GRID)
        axis.set_axisbelow(True)
    axes[0].set_ylabel(r"$t$", labelpad=1.5)
    axes[0].set_yticks((0.0, 0.25, 0.5, 0.75, 1.0))
    fig.subplots_adjust(wspace=0.18)
    fig.savefig("fig_domains.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def make_energy() -> None:
    fig, axis = plt.subplots(figsize=(3.8, 2.65))
    cases = (
        ("H1", "-", "(H1) contracting"),
        ("H2", "--", "(H2) expanding"),
        ("H3", ":", "(H3) mixed"),
    )
    for kind, line_style, label in cases:
        history = X.energy_history(kind)
        axis.plot(
            history[:, 0],
            history[:, 1],
            line_style,
            color="k",
            lw=1.1,
            label=label,
        )
    axis.axvline(0.5, color="0.7", lw=0.6, zorder=0)
    axis.set_xlabel(r"$t$", labelpad=2)
    axis.set_ylabel(r"$\gamma(t)\,\|v_h(t)\|^2_{E(t)}$", labelpad=3)
    axis.set_xlim(0.0, 1.0)
    axis.grid(**GRID)
    axis.set_axisbelow(True)
    axis.legend(
        loc="upper left",
        handlelength=2.2,
        borderpad=0.3,
        labelspacing=0.3,
    )
    fig.savefig("fig_energy.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    make_domains()
    make_energy()
    print("fig_domains.pdf")
    print("fig_energy.pdf")
