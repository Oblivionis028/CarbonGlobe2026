"""Generate the public-report figures from aggregate results and archived model metadata."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
from matplotlib.path import Path as PlotPath
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np

from analyze import AGES, SCALES


ROOT = Path(__file__).resolve().parents[1]
INK = "#243742"
TEAL = "#1e7069"
BLUE = "#4a728c"
SAND = "#ad7051"
PLUM = "#756182"
MUTED = "#526570"
GRID = "#d6dfe1"
LAND = "#edf1ef"
TARGET_TITLES = ("Canopy height", "Aboveground biomass")
UNITS = ("m", "kg C m$^{-2}$")

matplotlib.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "axes.titlesize": 10,
    "axes.labelsize": 10, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "axes.linewidth": .7, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .7, "ytick.major.width": .7,
    "xtick.major.size": 3, "ytick.major.size": 3, "text.color": INK,
    "legend.fontsize": 9, "savefig.facecolor": "white", "svg.fonttype": "none",
})


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def panel(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", fontsize=11, fontweight="bold", pad=11)


def export(fig, directory, stem):
    fig.savefig(directory / f"{stem}.png", dpi=220)
    fig.savefig(directory / f"{stem}.svg")
    for artist in fig.findobj(match=Text):
        artist.set_visible(False)
    fig.savefig(directory / f"{stem}_unlabeled.svg")
    plt.close(fig)


def legend(fig, items, *, columns, y=.037):
    fig.legend(handles=items, loc="lower center", bbox_to_anchor=(.5, y),
               frameon=False, ncol=columns, handletextpad=.55, columnspacing=1.5)


def line(label, color, *, linestyle="-", marker=None):
    return Line2D([], [], color=color, linewidth=1.5, label=label,
                  linestyle=linestyle, marker=marker, markersize=4.2)


def origin_ticks(ax):
    idx = [0, 2, 4, 6, 8, 10, 12, 14]
    ax.set_xticks(idx, [AGES[i] for i in idx])
    ax.set_xlim(-.55, 14.55)
    ax.set_xlabel("Initial stand age (years)")


def score_and_blend(database, out):
    records = database["records"]
    scores = np.array([row["score"] for row in records])
    x = np.arange(len(records))
    fig = plt.figure(figsize=(9.8, 4.32))
    ax = fig.add_axes([.08, .19, .555, .665])
    graph = fig.add_axes([.695, .17, .285, .68])
    panel(ax, "a", "Public submission record")
    panel(graph, "b", "Final forecast")
    ax.set_yscale("log")
    ax.set_xlim(-.6, len(scores)-.35)
    ax.set_ylim(.046, .341)
    ticks = [.05, .075, .10, .15, .20, .30]
    ax.set_yticks(ticks, [f"{n:.3f}" for n in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_ylabel("Public MSE (log scale)")
    ax.plot(x, scores, color=BLUE, linewidth=1.4, zorder=2)
    ax.scatter(x, scores, s=20, c="white", edgecolors=BLUE, lw=.95, zorder=3)
    for i, label, dx, dy, align in [
        (0, "First LightGBM", 8, 4, "left"), (6, "Initial-state transform", 6, 13, "center"),
        (9, "Age-profile fusion", -4, -14, "right"), (14, "LB3", -8, -11, "right"),
        (19, "Final", -4, 13, "right"),
    ]:
        ax.scatter(i, scores[i], s=38, c=TEAL, edgecolors="white", lw=.75, zorder=4)
        ax.annotate(f"{label}  {scores[i]:.3f}", (i, scores[i]), xytext=(dx, dy),
                    textcoords="offset points", ha=align, va="center", fontsize=8.4,
                    weight="bold" if i == 19 else "normal")
    ax.set_xticks([0, 4, 9, 14, 19], ["Oct 25", "Oct 27", "Oct 28", "Nov 1", "Nov 15"])
    ax.set_xlabel("Submission order (2026)")

    graph.set_axis_off()
    graph.set(xlim=(0, 1), ylim=(0, 1))
    for cy, name, desc, color in [(0.765, "P8", "Calibrated ensemble", BLUE),
                                  (.431, "Age reference", "Same-site initial states", SAND)]:
        graph.add_patch(Rectangle((.0, cy-.106), .50, .213, fc="#f7f9f8", ec=GRID, lw=.7))
        graph.add_patch(Rectangle((0, cy-.106), .012, .213, fc=color, ec="none"))
        graph.text(.041, cy+.023, name, fontsize=9.4, weight="bold", va="center")
        graph.text(.041, cy-.047, desc, fontsize=7.8, va="center", color=MUTED)
        graph.add_patch(FancyArrowPatch((.5, cy), (.672, .597), color=color,
                                       arrowstyle="-|>", mutation_scale=8, lw=1.15))
    graph.text(.526, .787, "85%", fontsize=8.1, color=BLUE)
    graph.text(.526, .385, "15%", fontsize=8.1, color=SAND)
    graph.add_patch(Rectangle((.678, .49), .316, .214, fc="#e8f0ee", ec=TEAL, lw=.85))
    graph.text(.836, .633, f"{scores[-1]:.3f}", fontsize=16, color=TEAL, weight="bold", ha="center", va="center")
    graph.text(.836, .55, "Public MSE", fontsize=8.0, ha="center", va="center")
    graph.text(.0, .18, "Year-40 height and AGB", fontsize=9.2, weight="bold")
    graph.text(.0, .091, "Two scenarios · 185,130 forecast rows", color=MUTED, fontsize=8.1)
    export(fig, out, "01_score_and_blend")


def architecture_operator(ax, bounds, title, detail, *, fill, edge):
    x, y, width, height = bounds
    ax.add_patch(Rectangle((x, y), width, height, facecolor=fill, edgecolor=edge,
                           linewidth=.65, zorder=3))
    ax.text(x + width / 2, y + height * .66, title, ha="center", va="center",
            fontsize=8.0, fontweight="bold", zorder=4)
    ax.text(x + width / 2, y + height * .29, detail, ha="center", va="center",
            fontsize=6.8, color=MUTED, linespacing=1.05, zorder=4)


def architecture_arrow(ax, *points, color, dashed=False):
    ax.add_patch(FancyArrowPatch(
        path=PlotPath(points), color=color, arrowstyle="-|>", linewidth=.84,
        mutation_scale=7, linestyle=(0, (3, 2)) if dashed else "-",
        capstyle="round", joinstyle="round", zorder=2,
    ))


def architecture_sum(ax, x, y):
    ax.add_patch(Circle((x, y), 1.72, facecolor="white", edgecolor=TEAL,
                        linewidth=.75, zorder=3))
    ax.text(x, y, "+", color=TEAL, ha="center", va="center", fontsize=8.3, zorder=4)


def profile_gru_architecture(ax, gru):
    monthly = gru["monthly_gru_width"]
    hidden = gru["annual_gru_width"]
    years = gru["years"]
    local = gru["local_state_values"]
    profile = gru["age_profile_values"]
    context = local + profile
    time_codes = gru["annual_time_codes"]
    zeros = gru["annual_zero_slots"]
    annual = monthly + context + time_codes + zeros

    ax.text(4, 86.1, "(a)  ProfileGRU branch", va="center", fontsize=11, fontweight="bold")
    ax.text(156, 86.1, "One site, scenario and starting age", va="center", ha="right",
            fontsize=7.2, color=MUTED)
    ax.hlines(81.8, 4, 156, color=GRID, linewidth=.7)

    ax.text(5, 78.0, r"Monthly drivers $\mathbf{X}_t$", va="center", fontsize=7.8, fontweight="bold")
    ax.add_patch(Rectangle((5.3, 66.7), 13.3, 7.3, facecolor="#e6eff7", edgecolor=BLUE,
                           linewidth=.65))
    ax.vlines(np.linspace(5.3, 18.6, 8)[1:-1], 66.7, 74.0, color="#a9bfd1", linewidth=.36)
    ax.hlines(np.linspace(66.7, 74.0, 5)[1:-1], 5.3, 18.6, color="#a9bfd1", linewidth=.36)
    ax.text(11.95, 63.8, f"{gru['months_per_year']} × {gru['forcing_features_per_month']}",
            ha="center", va="center", fontsize=7.4, color=BLUE)
    architecture_arrow(ax, (18.8, 70.4), (22.8, 70.4), color=BLUE)
    architecture_operator(ax, (23, 65.9, 20, 9), "Monthly GRU", f"{monthly} hidden units",
                          fill="#edf4f9", edge=BLUE)
    architecture_arrow(ax, (43.2, 70.4), (55.8, 70.4), (55.8, 62.35), color=BLUE)
    ax.text(54.2, 75.2, r"Last-month state $\mathbf{z}_t$", ha="center", va="center",
            fontsize=7.1, color=BLUE)

    ax.text(5, 60.2, r"Initial context $\mathbf{c}$", va="center", fontsize=7.8, fontweight="bold")
    local_width = 16 * local / context
    ax.add_patch(Rectangle((5.3, 51.65), local_width, 4.3, facecolor="#eac8ae",
                           edgecolor=SAND, linewidth=.65))
    ax.add_patch(Rectangle((5.3 + local_width, 51.65), 16 - local_width, 4.3,
                           facecolor="#f8ece2", edgecolor=SAND, linewidth=.65))
    ax.text(5.3, 49.3, f"{local} local values\n{profile} age-profile values", va="top",
            fontsize=6.8, color=MUTED, linespacing=1.08)

    architecture_arrow(ax, (21.5, 53.8), (41, 53.8), (41, 57.7), (44.6, 57.7), color=SAND)
    ax.add_patch(Circle((26.9, 53.8), .34, facecolor=SAND, edgecolor="none", zorder=3))
    architecture_arrow(ax, (26.9, 53.8), (26.9, 44.5), (30.8, 44.5), color=SAND)
    architecture_operator(ax, (31, 39.05, 24.4, 10.9), "Initial projection",
                          f"Add normalized log-age\n{context + gru['initial_age_code']} → {hidden} · "
                          f"{gru['initial_projection_activation']}", fill="#fbf2e9", edge=SAND)

    ax.add_patch(Rectangle((44.8, 53.3), 22.1, 8.85, facecolor="#f3eff7",
                           edgecolor=PLUM, linewidth=.65, zorder=3))
    ax.text(55.85, 58.6, rf"$\mathbf{{u}}_t=[\mathbf{{z}}_t,\mathbf{{c}},\tau_t,\mathbf{{0}}_{zeros}]$",
            ha="center", va="center", fontsize=7.9, zorder=4)
    ax.text(55.85, 55.38, f"{annual} features", ha="center", va="center", fontsize=6.8,
            color=MUTED, zorder=4)
    ax.text(55.85, 51.0, rf"$\tau_t$: {time_codes} time codes", ha="center", va="center",
            fontsize=6.7, color=MUTED)

    ax.text(92, 73.25, r"$\mathbf{h}_t=\mathrm{GRUCell}(\mathbf{u}_t,\mathbf{h}_{t-1})$",
            ha="center", va="center", fontsize=9.6)
    ax.text(92, 68.3, f"{hidden} hidden units · shared weights · $T={years}$ steps",
            ha="center", va="center", fontsize=7.2, color=MUTED)
    ax.text(137, 73.25, r"$\hat{\mathbf{y}}_T=\mathbf{s}_0+\Delta_T$",
            ha="center", va="center", fontsize=9.6, color=TEAL)
    ax.text(137, 68.3, "Scaled height and AGB", ha="center", va="center",
            fontsize=7.2, color=MUTED)
    steps = [(68, "Year 1", r"$\mathbf{u}_1$"), (86, "Year $t$", r"$\mathbf{u}_t$"),
             (104, f"Year {years}", r"$\mathbf{u}_T$")]
    ax.hlines(57.7, 66.9, 110, color=PLUM, linewidth=.84, zorder=2)
    ax.text(81.5, 60.35, r"Per-year inputs $\mathbf{u}_{1:T}$", ha="center", va="center",
            fontsize=7.1, color=PLUM)
    for left, step, feature in steps:
        center = left + 6
        ax.add_patch(Rectangle((left, 40.35), 12, 8.3, facecolor="#eee8f4", edgecolor=PLUM,
                               linewidth=.65, zorder=3))
        ax.text(center, 44.5, "GRUCell", ha="center", va="center", fontsize=8.05,
                fontweight="bold", zorder=4)
        architecture_arrow(ax, (center, 57.7), (center, 48.85), color=PLUM)
        ax.text(center + 1.4, 52.8, feature, ha="left", va="center", fontsize=7.5, color=PLUM)
        ax.text(center, 37.9, step, ha="center", va="center", fontsize=7.1, color=MUTED)

    architecture_arrow(ax, (55.6, 44.5), (67.8, 44.5), color=PLUM)
    ax.text(61.6, 47.15, r"$\mathbf{h}_0$", ha="center", va="center", fontsize=7.6, color=PLUM)
    for start, end in ((80, 86), (98, 104)):
        architecture_arrow(ax, (start + .17, 44.5), (end - .17, 44.5), color=PLUM)
        ax.text((start + end) / 2, 47.15, r"$\cdots$", ha="center", va="center", fontsize=7.7, color=PLUM)

    architecture_operator(ax, (119.7, 40.05, 16.1, 8.9), "MLP head",
                          f"{hidden} → {gru['head_hidden']} → {gru['head_output']}\n"
                          f"{gru['head_activation']}", fill="#e7f2eb", edge=TEAL)
    architecture_arrow(ax, (116.18, 44.5), (119.52, 44.5), color=PLUM)
    ax.text(117.85, 47.2, r"$\mathbf{h}_T$", ha="center", va="center", fontsize=7.3, color=PLUM)
    architecture_arrow(ax, (135.98, 44.5), (138.85, 44.5), color=TEAL)
    ax.text(137.45, 47.45, r"$\Delta_T$", ha="center", va="center", fontsize=7.4, color=TEAL)
    architecture_sum(ax, 140.75, 44.5)
    architecture_arrow(ax, (142.67, 44.5), (146.55, 44.5), color=TEAL)
    ax.add_patch(Rectangle((146.75, 42.75), 4.2, 3.5, facecolor="#b5dbca", edgecolor=TEAL,
                           linewidth=.65, zorder=3))
    ax.add_patch(Rectangle((150.95, 42.75), 4.2, 3.5, facecolor="#e3f0e8", edgecolor=TEAL,
                           linewidth=.65, zorder=3))
    ax.text(151, 49.0, r"$\hat{\mathbf{y}}_T$", ha="center", va="center",
            fontsize=8.8, color=TEAL)
    architecture_arrow(ax, (5.3, 31.7), (140.75, 31.7), (140.75, 42.55), color=SAND, dashed=True)
    ax.text(5.3, 34.55, r"$\mathbf{s}_0$  Scaled initial height and AGB", va="center",
            fontsize=7.4, color="#875137")


def competition_architecture(ax, metadata):
    final, lb3, p1, p8 = (metadata[key] for key in ("final", "lb3", "p1", "p8"))
    ax.hlines(28.4, 4, 156, color=GRID, linewidth=.7)
    ax.text(4, 24.8, "(b)  Final ensemble and age reference", va="center", fontsize=10.3,
            fontweight="bold")

    ax.text(5, 18.7, "Archived forecasts", va="center", fontsize=7.8, fontweight="bold")
    ax.text(5, 15.4, "LightGBM · GRU · Transformer", va="center", fontsize=7.05, color=MUTED)
    stages = [
        (41, 19, "LB3", f"Signed blend · {lb3['archived_candidates_in_signed_blend']}"),
        (63.8, 18.7, "P1", f"Height × {p1['height_multiplier']:.5f}"),
        (86.2, 21, "P8 calibration", f"{p8['per_scenario_target_amplitude_directions']} scale · "
                                       f"{p8['target_shape_directions']} shape"),
    ]
    for left, width, title, detail in stages:
        architecture_operator(ax, (left, 13.9, width, 7.0), title, detail,
                              fill="#edf4f9", edge=BLUE)
    for start, end in ((37.1, 41), (60, 63.8), (82.5, 86.2)):
        architecture_arrow(ax, (start + .17, 17.4), (end - .17, 17.4), color=BLUE)

    ax.text(5, 8.85, "Same-site initial states", va="center", fontsize=7.8, fontweight="bold")
    ax.text(5, 5.55, "Across starting ages", va="center", fontsize=7.05, color=MUTED)
    architecture_arrow(ax, (37.27, 7.6), (40.82, 7.6), color=SAND)
    ax.add_patch(Rectangle((41, 4.6), 66.2, 6, facecolor="#fbf2e9", edgecolor=SAND, linewidth=.65))
    ax.text(74.1, 7.6, f"Log-age interpolation at starting age + {final['year']}",
            ha="center", va="center", fontsize=7.55)

    architecture_arrow(ax, (107.38, 17.4), (122.4, 17.4), (122.4, 12.5), (126.18, 12.5), color=BLUE)
    architecture_arrow(ax, (107.38, 7.6), (128.1, 7.6), (128.1, 10.6), color=SAND)
    ax.text(114.75, 20, f"{final['weight_p8']:.0%}", ha="center", va="center",
            fontsize=7.75, fontweight="bold", color=BLUE)
    ax.text(114.75, 10.12, f"{final['weight_age_reference']:.0%}", ha="center", va="center",
            fontsize=7.75, fontweight="bold", color="#875137")
    architecture_sum(ax, 128.1, 12.5)
    architecture_arrow(ax, (130.0, 12.5), (134.45, 12.5), color=TEAL)
    ax.text(135, 14.4, f"Year-{final['year']} forecast", va="center", fontsize=8.2,
            fontweight="bold", color=TEAL)
    ax.text(135, 10.5, f"Public MSE {final['public_mse']:.3f}", va="center",
            fontsize=7.1, color=MUTED)


def model_architecture(metadata, out):
    with matplotlib.rc_context({"mathtext.fontset": "stix"}):
        fig = plt.figure(figsize=(7.4, 4.16))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(0, 160), ylim=(0, 90))
        ax.set_axis_off()
        profile_gru_architecture(ax, metadata["profile_gru"])
        competition_architecture(ax, metadata)
        export(fig, out, "01s_network_architecture")



def scenario_age(result, out):
    gaps = np.array(result["paired_gap_abs_median_by_age"])
    q = np.array(result["paired_gap_quantiles_by_age"])
    x = np.arange(len(AGES))
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.45), sharex="col")
    fig.subplots_adjust(left=.10, right=.985, top=.902, bottom=.16, wspace=.27, hspace=.25)
    for target, label in enumerate(TARGET_TITLES):
        ax = axes[0, target]
        panel(ax, "ab"[target], label)
        ax.fill_between(x, gaps[0, :, target], gaps[2, :, target], color="#d9ebe6", zorder=0)
        ax.plot(x, gaps[0, :, target], color=BLUE, ls="--", lw=1.45)
        ax.plot(x, gaps[2, :, target], color=TEAL, marker="o", ms=3.3, lw=1.5)
        ax.plot(x, gaps[1, :, target], color=SAND, marker="^", ms=3.0, lw=1.06)
        ax.set_ylim(bottom=-.003)
        if target == 0:
            ax.set_ylabel("Median absolute\nscenario contrast")
        ax = axes[1, target]
        ax.axhline(0, color=MUTED, lw=.68, ls=(0,(2,2)))
        ax.fill_between(x, q[0,2,:,target], q[4,2,:,target], fc="#dcece7", lw=0)
        ax.fill_between(x, q[1,2,:,target], q[3,2,:,target], fc="#b5d7cb", lw=0)
        ax.plot(x, q[2, 2, :, target], color=TEAL, marker="o", ms=3.2, lw=1.3)
        if target == 0:
            ax.set_ylabel("Signed contrast\n(final blend)")
        origin_ticks(ax)
    legend(fig, [line("P8", BLUE, linestyle="--"), line("Final blend", TEAL, marker="o"),
                 line("Age reference", SAND, marker="^"),
                 Rectangle((0,0),1,1,fc="#dcece7",label="Final 10th–90th percentile"),
                 Rectangle((0,0),1,1,fc="#b5d7cb",label="Final 25th–75th percentile")], columns=5, y=.029)
    export(fig, out, "02_scenario_by_age")


def scenario_density(result, out):
    density = result["p8_gap_vs_reference_contribution_density"]
    levels = LogNorm(vmin=2, vmax=max(np.max(d["counts"]) for d in density))
    palette = LinearSegmentedColormap.from_list("density", ["#eef4f2", "#86b3ac", "#2b6768", "#1b3944"])
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.68))
    fig.subplots_adjust(left=.117, right=.964, top=.84, bottom=.29, wspace=.37)
    for target, (ax, data) in enumerate(zip(axes, density, strict=True)):
        panel(ax, "ab"[target], TARGET_TITLES[target])
        counts = np.asarray(data["counts"]).T
        colors = ax.pcolormesh(data["x_edges"], data["y_edges"], np.ma.masked_less(counts, 2),
                              shading="flat", cmap=palette, norm=levels, edgecolors="face", linewidth=.01)
        ax.axhline(0, color=SAND, lw=.88, ls=(0, (4, 2)))
        ax.axvline(0, color=MUTED, lw=.6, ls=(0, (2, 3)))
        ax.set_xlabel("P8 scenario contrast")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3f}".replace("-", "−")))
    axes[0].set_ylabel("Weighted age-reference contribution")
    ticks = [v for v in [2, 10, 100, 1000, 10000] if v <= levels.vmax]
    cb = fig.colorbar(colors, cax=fig.add_axes([.315, .113, .39, .027]), orientation="horizontal", ticks=ticks)
    cb.set_ticklabels([f"{v:,}" for v in ticks])
    cb.set_label("Site–age pairs per bin (log scale)", labelpad=2)
    cb.outline.set_linewidth(.5)
    cb.solids.set_rasterized(False)
    export(fig, out, "03_scenario_contribution_density")


def trend_relationship(history, out):
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.42))
    fig.subplots_adjust(left=.102, right=.979, top=.843, bottom=.25, wspace=.32)
    groups = [("1–30 years", TEAL, "o"), ("50–150 years", BLUE, "s"), ("200–500 years", SAND, "^")]
    for k, ax in enumerate(axes):
        panel(ax, "ab"[k], TARGET_TITLES[k])
        bands = [np.array(rows) for rows in history["conditional_change"][k]]
        compact = np.concatenate(bands)
        lo = min(0, compact[:, :4].min())
        hi = compact[:, :4].max()
        ext = .06*(hi-lo)
        ax.set(xlim=(lo-ext, hi+ext), ylim=(lo-ext, hi+ext))
        ax.plot([lo-ext, hi+ext], [lo-ext, hi+ext], ls=(0, (4,3)), lw=.85, c=MUTED, zorder=1)
        ax.axvline(0, color=GRID, linewidth=.7)
        ax.axhline(0, color=GRID, linewidth=.7)
        for d, (name, color, glyph) in zip(bands, groups, strict=True):
            ax.fill_between(d[:,0], d[:,1], d[:,3], color=color, alpha=.115, lw=0)
            ax.plot(d[:,0], d[:,2], c=color, lw=1.35, marker=glyph, ms=3.5, label=name)
        ax.set_xlabel(f"Extrapolated 20-year change ({UNITS[k]})")
        ax.set_ylabel(f"ED-simulated 20-year change ({UNITS[k]})")
    legend(fig, [line(name,c,marker=glyph) for name,c,glyph in groups] +
           [line("1:1 line", MUTED, linestyle="--")], columns=4, y=.045)
    export(fig, out, "04_historical_growth_ribbons")


def forest_matrix(history, out):
    fig, axes = plt.subplots(1, 4, figsize=(9.8, 6.32), sharey=True)
    fig.subplots_adjust(left=.095, right=.988, top=.82, bottom=.163, wspace=.175)
    n = len(AGES)
    y = np.arange(n)
    colors = [("10-year forecast", BLUE, "o"), ("20-year forecast", SAND, "D")]
    for model in range(2):
        for target in range(2):
            ax = axes[2*model+target]
            panel(ax, "abcd"[2*model+target], "Height" if target == 0 else "AGB")
            ax.set_xscale("log", base=2)
            for i in range(0,n,2):
                ax.axhspan(i-.5, i+.5, fc="#f4f6f5", ec="none", zorder=0)
            ax.axvline(1, c=MUTED, ls=(0,(3,2)), lw=.75)
            for j, (horizon, (name, color, marker)) in enumerate(zip(("10","20"), colors, strict=True)):
                part = history["horizons"][horizon]
                ratio = 1-np.array(part["age_relative_gain"])[model, :, target]
                lo, hi = 1-np.array(part["age_gain_ci95"])[[1,0], model, :, target]
                ax.errorbar(ratio, y+(.15 if j else -.15),
                            xerr=[np.maximum(0,ratio-lo),np.maximum(0,hi-ratio)], color=color, fmt=marker,
                            markersize=3.45, elinewidth=.78, capsize=0, mfc="white" if j == 0 else color,
                            markeredgewidth=.75, zorder=3)
            ax.xaxis.set_major_locator(FixedLocator([.125,.25,.5,1,2,4]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3g}"))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xlim(.046, 4.95)
            ax.tick_params(axis="x", labelsize=8)
            if model or target:
                ax.tick_params(axis="y", left=False, labelleft=False)
                ax.spines["left"].set_visible(False)
    axes[0].set_yticks(y, AGES)
    axes[0].set_ylim(n-.55, -.55)
    axes[0].set_ylabel("Initial stand age (years)")
    fig.text(.302, .939, "Linear trend extrapolation", weight="bold", ha="center", fontsize=11.5)
    fig.text(.774, .939, "Age-specific trend fit", weight="bold", ha="center", fontsize=11.5)
    fig.text(.542, .103, "MSE ratio relative to persistence",
             ha="center", fontsize=10)
    handles = [line(name, color, marker=marker) for name,color,marker in colors]
    handles[0].set_markerfacecolor("white")
    legend(fig, handles, columns=2, y=.024)
    export(fig, out, "05_age_horizon_forest")


def land_rings(path):
    for feature in read(path)["features"]:
        land = feature["geometry"]
        polygons = [land["coordinates"]] if land["type"] == "Polygon" else land["coordinates"]
        for geometry in polygons:
            coords = np.asarray(geometry[0])
            if coords[:,1].max() > -60:
                yield coords


def geography(history, land_file, out):
    data = [row for row in history["spatial"] if row["sites"] >= 30]
    baseline = (np.array([r["persistence_rmse"] for r in data])/SCALES) ** 2
    gain = np.array([r["relative_gain"] for r in data])
    ratio = 1 - (gain*baseline[:,None,:]).sum(axis=2)/baseline.sum(axis=1, keepdims=True)
    if not np.isfinite(ratio).all() or (ratio < 0).any():
        raise ValueError("Block error ratios must be finite and nonnegative")
    bands = [("Below 0.5×", "#78a99d", "///"), ("0.5–<0.8×", "#a4c3bb", ""),
             ("0.8–<1×", "#d5e3e0", ""), ("1–<1.25×", "#eadfd1", ""),
             ("1.25–<2×", "#d8b6a3", ""), ("2× or higher", "#bb8f79", "..")]
    band_ids = np.digitize(ratio, [.5,.8,1,1.25,2])
    rings = list(land_rings(land_file))
    size = history["block_degrees"]
    fig = plt.figure(figsize=(9.8, 10.20))
    for i, title in enumerate(["Linear trend extrapolation", "Age-specific trend fit"]):
        ax = fig.add_axes([.076, (.602,.222)[i], .895, .336])
        panel(ax, "ab"[i], title)
        ax.set(xlim=(-180,180), ylim=(-60,80), aspect="equal")
        ax.set_xticks([-150,-100,-50,0,50,100,150], ["150°W","100°W","50°W","0°","50°E","100°E","150°E"])
        ax.set_yticks([-50,0,50], ["50°S","0°","50°N"])
        ax.tick_params(axis="both", labelsize=8.7)
        if i == 0:
            ax.tick_params(axis="x", bottom=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#a4b2b7")
        for ring in rings:
            ax.add_patch(Polygon(ring, fc=LAND, ec="#d4dbd9", lw=.37, zorder=1))
        for j, cell in enumerate(data):
            _, color, hatch = bands[band_ids[j,i]]
            ax.add_patch(Rectangle((cell["lon"]-size/2, cell["lat"]-size/2), size, size,
                                   fc=color, ec="#94a3a6", lw=.40, hatch=hatch, alpha=.86, zorder=2))
        ax.text(1,1.033, f"Lower MSE in {(ratio[:,i] < 1).sum()} of {len(data)} blocks",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=9.1, color=MUTED)
    legend_items = [Rectangle((0,0),1,1,fc=color,ec="#94a3a6",lw=.55,hatch=hatch,label=label)
                    for label,color,hatch in bands]
    fig.legend(handles=legend_items, loc="lower center", bbox_to_anchor=(.522,.158), ncol=6,
               title="20-year MSE ratio relative to persistence", frameon=False, fontsize=8.9,
               title_fontsize=9.2, handlelength=1.65, columnspacing=1.25)

    previous, origin, near, far = history["read_years"]
    timing = fig.add_axes([.237,.055,.718,.086])
    timing.barh([2,1,0], [origin-previous,near-origin,far-origin], left=[previous,origin,origin],
                height=.48, color=["#a4afb2","#9ab8c5",BLUE])
    timing.axvline(origin,lw=.75,c="#8d9ba0",ls=(0,(3,2)),zorder=1)
    timing.set(xlim=(previous,far), ylim=(-.45,2.55), xlabel="Years since simulation start")
    timing.set_xticks([previous,origin,near,far])
    timing.set_yticks([2,1,0], ["Prior change","10-year horizon","20-year horizon"])
    timing.tick_params(axis="y", length=0, pad=9, labelsize=9.2)
    timing.spines["left"].set_visible(False)
    fig.text(.076,.148, "c   Historical forecast windows", weight="bold", size=11)
    export(fig, out, "06_geographic_error_atlas")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    parser.add_argument("--section", choices=["all", "milestones", "scenarios", "history"], default="all")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.section in ("all", "milestones"):
        score_and_blend(read(args.results / "milestones.json"), args.out)
        model_architecture(read(args.results / "model_architecture.json"), args.out)
    if args.section in ("all", "scenarios"):
        future = read(args.results / "future_predictions.json")
        scenario_age(future, args.out)
        scenario_density(future, args.out)
    if args.section in ("all", "history"):
        history = read(args.results / "historical_trend.json")
        trend_relationship(history, args.out)
        forest_matrix(history, args.out)
        geography(history, ROOT / "assets/natural-earth-110m-land.geojson", args.out)


if __name__ == "__main__":
    main()
