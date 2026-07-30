from dataclasses import asdict
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np

from .evaluation import BUDGETS, PRIMARY, Configuration


INK = "#172e39"
MUTED = "#4b626c"
GRIDLINE = "#d4dfe0"
TEAL = "#077a73"
ORANGE = "#b74825"
BLUE = "#315c9f"
PURPLE = "#644983"


def grid_entries(dataset_results, metric, strategy, k):
    configuration = asdict(Configuration(metric, strategy, k))
    return [
        next(row for row in split["grid"] if row["configuration"] == configuration)
        for split in dataset_results["splits"]
    ]


def primary_entries(dataset_results):
    return grid_entries(dataset_results, PRIMARY.metric, PRIMARY.strategy, PRIMARY.k)


def mean_sd(entries, key):
    values = [row[key] for row in entries if row[key] is not None]
    return (
        mean(values) if values else float("nan"),
        stdev(values) if len(values) > 1 else 0,
    )


def style_axes(ax):
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(GRIDLINE)
    ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=5)
    ax.grid(axis="y", color=GRIDLINE, linewidth=0.7)


def plot_f1(ax, dataset_results):
    lines = (
        ("precision", "shared", "Precision / shared", TEAL, "o", "-"),
        ("precision", "per_class", "Precision / per class", BLUE, "D", "--"),
        ("custom", "shared", "Custom / shared", ORANGE, "s", "-"),
        ("custom", "per_class", "Custom / per class", PURPLE, "^", "--"),
        ("random", "shared", "Random / shared", MUTED, "x", ":"),
        ("random", "per_class", "Random / per class", "#9c752c", "+", ":"),
    )
    for metric, strategy, label, color, marker, linestyle in lines:
        values = [mean_sd(grid_entries(dataset_results, metric, strategy, k), "f1")
                  for k in BUDGETS]
        means, deviations = np.asarray(values).T
        ax.errorbar(
            BUDGETS, means, yerr=deviations, marker=marker, linestyle=linestyle,
            linewidth=1.6, markersize=4, capsize=2, elinewidth=0.75, color=color, label=label,
        )
    style_axes(ax)
    ax.set_xticks(BUDGETS)
    ax.set(xlim=(0.65, 10.35), ylim=(0.18, 1.04))
    ax.set_xlabel("Total retained budget k", fontsize=10, color=INK)
    ax.set_ylabel("Positive-class F1", fontsize=10, color=INK)


def plot_distribution(ax, dataset, feature, *, legend=False):
    edges = np.histogram_bin_edges(dataset.X[:, feature], bins=15)
    for label, color in ((0, TEAL), (1, ORANGE)):
        ax.hist(
            dataset.X[dataset.y == label, feature], bins=edges, density=True,
            histtype="step", linewidth=1.45, color=color, label=dataset.labels[label],
        )
    style_axes(ax)
    ax.set_yticks([])
    ax.set_title(dataset.features[feature], loc="left", fontsize=10, color=INK, pad=4)
    if legend:
        ax.legend(loc="upper right", frameon=False, fontsize=8, labelcolor=INK)
