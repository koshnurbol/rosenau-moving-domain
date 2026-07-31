"""Generate the finite-element solution surfaces over the moving domains."""

from __future__ import annotations

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import experiments as X


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 9,
        "legend.frameon": False,
    }
)
T = 1.0


def evolve_surface(
    kind: str,
    N: int = 40,
    nsteps: int = 400,
    nsnapshots: int = 61,
    nplot: int = 121,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    levels = np.unique(np.linspace(0, nsteps, nsnapshots).astype(int))
    result = X.evolve(
        kind,
        N,
        nsteps,
        T,
        manufactured_source=False,
        snapshot_steps=set(levels.tolist()),
    )
    problem = result["problem"]
    reference_points = np.linspace(0.0, 1.0, nplot)
    plot_basis = X.evaluate_basis(N, reference_points)

    times, physical_points, values = [], [], []
    for level in levels:
        time = level * T / nsteps
        coefficients = result["snapshots"][int(level)]
        gamma = float(problem["gam"](time))
        alpha = float(problem["alpha"](time))
        times.append(np.full(nplot, time))
        physical_points.append(alpha + gamma * reference_points)
        finite_element_values = coefficients @ plot_basis
        finite_element_values[[0, -1]] = 0.0
        values.append(finite_element_values)
    return np.asarray(physical_points), np.asarray(times), np.asarray(values)


def make_solution_surface() -> None:
    data = {kind: evolve_surface(kind) for kind in ("H1", "H2", "H3")}
    minimum = min(item[2].min() for item in data.values())
    maximum = max(item[2].max() for item in data.values())
    padding = 0.06 * (maximum - minimum)
    lower, upper = minimum - padding, maximum + padding

    figure = plt.figure(figsize=(7.2, 3.25))
    cases = (
        ("H1", "(H1) contracting"),
        ("H2", "(H2) expanding"),
        ("H3", "(H3) mixed"),
    )
    for index, (kind, title) in enumerate(cases):
        physical_points, times, values = data[kind]
        axis = figure.add_subplot(1, 3, index + 1, projection="3d")
        axis.plot_surface(
            physical_points,
            times,
            values,
            color="0.87",
            edgecolor="0.25",
            linewidth=0.2,
            rstride=2,
            cstride=5,
            antialiased=True,
            shade=True,
        )
        axis.plot(physical_points[:, 0], times[:, 0], lower, "k-", lw=1.0)
        axis.plot(physical_points[:, -1], times[:, -1], lower, "k-", lw=1.0)
        axis.set(
            xlim=(-0.15, 1.15),
            ylim=(0.0, T),
            zlim=(lower, upper),
            xticks=(0.0, 0.5, 1.0),
            yticks=(0.0, 0.5, 1.0),
            zticks=(-0.12, -0.06, 0.0),
            xlabel=r"$x$",
            ylabel=r"$t$",
            title=title,
        )
        axis.xaxis.labelpad = -2
        axis.yaxis.labelpad = -2
        axis.title.set_fontsize(9)
        axis.tick_params(axis="x", labelsize=6.5, pad=-2)
        axis.tick_params(axis="y", labelsize=6.5, pad=-2)
        axis.tick_params(axis="z", labelsize=6.5, pad=0)
        if index == 2:
            axis.set_zlabel(r"$u_h$", labelpad=1, rotation=90)
        else:
            axis.set_zticklabels([])
        axis.view_init(elev=25, azim=-60)
        axis.set_box_aspect((1.0, 1.05, 0.60))
        for coordinate_axis in (axis.xaxis, axis.yaxis, axis.zaxis):
            coordinate_axis.pane.set_facecolor("white")
            coordinate_axis.pane.set_edgecolor("0.85")
            coordinate_axis._axinfo["grid"].update(color="0.88", linewidth=0.4)

    figure.subplots_adjust(
        left=0.015,
        right=0.965,
        top=0.97,
        bottom=0.08,
        wspace=0.10,
    )
    figure.savefig("fig_solution3d.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(figure)


if __name__ == "__main__":
    make_solution_surface()
    print("fig_solution3d.pdf")
