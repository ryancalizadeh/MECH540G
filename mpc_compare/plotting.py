"""Shared figure style.

Colors are the first four slots of a validated categorical palette, assigned in fixed
order: interior point methods get the cool hues, SQP methods the warm ones.  Identity is
never color-only: off-the-shelf solvers are dashed and handmade ones solid, and every
solver has its own marker.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BOUND = "#9c9c9c"

SOLVER_STYLE = {
    "IPOPT":          dict(color="#257de0", ls="--", marker="o"),
    "OpenSQP":        dict(color="#f47230", ls="--", marker="s"),
    "IPM (handmade)": dict(color="#00b894", ls="-",  marker="^"),
    "SQP (handmade)": dict(color="#f2a600", ls="-",  marker="D"),
}
SOLVER_ORDER = ["IPOPT", "IPM (handmade)", "OpenSQP", "SQP (handmade)"]


def style(name):
    return SOLVER_STYLE.get(name, dict(color=TEXT_2, ls="-", marker="o"))


def setup():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 220,
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
        "axes.edgecolor": BOUND,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "text.color": TEXT,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.bbox": "tight",
    })


def save(fig, path_stem):
    """Save as PNG (for viewing) and PDF (for the LaTeX paper)."""
    fig.savefig(f"{path_stem}.png")
    fig.savefig(f"{path_stem}.pdf")
    plt.close(fig)
