"""Figures for the blog post: graph schema, message-passing GIF, temporal splits, pipeline, the
seed-aware ablations and the curator-link result. Also copies the result figures the post uses.
Run from the repository root after 04_analysis:

    python blog/make_figures.py
"""
import io
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "blog" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Same node colors as the case-study figure in 04_analysis.
EXH, CUR, ART = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, FAINT = "#2b2b2b", "#6f6e69", "#d9d8d3", "#ecebe7"
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "figure.facecolor": "white",
                     "savefig.facecolor": "white"})

# A toy history: past exhibitions with their curators and artists, and one new exhibition.
POS = {
    "C1": (0.0, 3.0), "C2": (0.0, 1.0),
    "E1": (2.2, 4.0), "E2": (2.2, 2.6), "E3": (2.2, 1.2), "NEW": (2.2, -0.4),
    "A1": (4.6, 4.4), "A2": (4.6, 3.4), "A3": (4.6, 2.4), "A4": (4.6, 1.4), "A5": (4.6, 0.4),
}
LABEL = {"C1": "curator 1", "C2": "curator 2", "E1": "show, 1951", "E2": "show, 1954",
         "E3": "show, 1956", "NEW": "new show, 1960", "A1": "artist A", "A2": "artist B",
         "A3": "artist C", "A4": "artist D", "A5": "artist E"}
KIND = {n: CUR if n[0] == "C" else ART if n[0] == "A" else EXH for n in POS}
CURATES = [("C1", "E1"), ("C1", "E2"), ("C2", "E3"), ("C1", "NEW")]
PARTICIPATES = [("A1", "E1"), ("A2", "E1"), ("A2", "E2"), ("A3", "E2"), ("A4", "E3"),
                ("A5", "E3")]
QUESTION = ["A1", "A2", "A3", "A4", "A5"]


def draw_graph(ax, lit=(), lit_edges=(), show_question=True, scores=None):
    """Draw the toy graph. Nodes and edges in `lit` / `lit_edges` are emphasized; the rest fade
    when anything is lit."""
    fade = bool(lit)
    for edges, color, width in [(PARTICIPATES, "#a9a8a2", 1.6), (CURATES, CUR, 1.8)]:
        for u, v in edges:
            on = (u, v) in lit_edges or (v, u) in lit_edges
            (x0, y0), (x1, y1) = POS[u], POS[v]
            ax.plot([x0, x1], [y0, y1], color=color if on or not fade else FAINT,
                    lw=width + (1.4 if on else 0), zorder=1, solid_capstyle="round")
    if show_question:
        for a in QUESTION:
            (x0, y0), (x1, y1) = POS["NEW"], POS[a]
            ax.plot([x0, x1], [y0, y1], color=GRID, lw=1.2, ls=(0, (3, 3)), zorder=0)
    for n, (x, y) in POS.items():
        on = n in lit or not fade
        ax.scatter(x, y, s=520 if n == "NEW" else 380, color=KIND[n] if on else FAINT,
                   edgecolor="white", linewidth=2, zorder=3)
        if n == "NEW":
            ax.scatter(x, y, s=900, facecolor="none", edgecolor=EXH if on else FAINT,
                       linewidth=1.6, linestyle=(0, (2, 2)), zorder=2)
        ha, dx = ("right", -0.3) if n[0] == "C" else ("left", 0.3) if n[0] == "A" else ("center", 0)
        dy = -0.48 if n[0] == "E" or n == "NEW" else 0
        ax.text(x + dx, y + dy, LABEL[n], ha=ha, va="center", fontsize=10.5,
                color=INK if on else "#b9b8b3", fontweight="bold" if n == "NEW" else "normal")
    if scores:
        for a, s in scores.items():
            x, y = POS[a]
            ax.text(x + 1.55, y, s, ha="left", va="center", fontsize=10.5, color=INK,
                    fontweight="bold")
    ax.set_xlim(-2.0, 7.4)
    ax.set_ylim(-1.3, 5.0)
    ax.axis("off")


def schema():
    fig, ax = plt.subplots(figsize=(9, 5.4))
    draw_graph(ax)
    for x, text in [(0.0, "curators"), (2.2, "exhibitions"), (4.6, "artists")]:
        ax.text(x, 4.85, text, ha="center", fontsize=12, fontweight="bold", color=MUTED)
    handles = [plt.Line2D([], [], color=CUR, lw=2.2, label="curates"),
               plt.Line2D([], [], color="#a9a8a2", lw=2, label="participates (known history)"),
               plt.Line2D([], [], color="#a9a8a2", lw=1.4, ls=(0, (3, 3)),
                          label="participates? (to predict)")]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=10.5,
              bbox_to_anchor=(1.0, -0.02))
    fig.tight_layout()
    fig.savefig(OUT / "fig_schema.png", dpi=170)
    plt.close(fig)


def message_passing_gif():
    frames = [
        ("Before message passing: the new show only knows its own features",
         {"NEW"}, set(), None),
        ("Layer 1: it hears from its curator",
         {"NEW", "C1"}, {("C1", "NEW")}, None),
        ("Layer 2: …who brings what the curator's earlier shows looked like",
         {"NEW", "C1", "E1", "E2"}, {("C1", "NEW"), ("C1", "E1"), ("C1", "E2")}, None),
        ("Layer 3: …and the artists in those shows",
         {"NEW", "C1", "E1", "E2", "A1", "A2", "A3"},
         {("C1", "NEW"), ("C1", "E1"), ("C1", "E2"), ("A1", "E1"), ("A2", "E1"), ("A2", "E2"),
          ("A3", "E2")}, None),
        ("Decoder: artists the curator worked with now score higher",
         {"NEW", "A1", "A2", "A3"}, set(),
         {"A2": "#1", "A1": "#2", "A3": "#3", "A4": "#4", "A5": "#5"}),
    ]
    images = []
    for title, lit, edges, scores in frames:
        fig, ax = plt.subplots(figsize=(9, 5.4))
        draw_graph(ax, lit, edges, scores=scores)
        ax.set_title(title, fontsize=13, loc="left", color=INK, pad=6)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, dpi=110, format="png")
        plt.close(fig)
        images.append(Image.open(buf).convert("RGB"))
    images[0].save(OUT / "fig_message_passing.gif", save_all=True, append_images=images[1:],
                   duration=[1800, 1800, 2200, 2200, 3200], loop=0)


def splits():
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 5.6), height_ratios=[3, 1.6])
    train_c, val_c, test_c = "#c9d9ef", "#7fa8dc", "#2a5ea8"
    for row, T in enumerate([1980, 1970, 1960, 1950]):
        for start, end, color in [(1932, T - 5, train_c), (T - 5, T, val_c), (T, T + 10, test_c)]:
            ax.barh(row, end - start, left=start, height=0.56, color=color,
                    edgecolor="white", linewidth=2)
        ax.text(1928.4, row, f"cutoff T = {T}", ha="right", va="center", fontsize=11, color=INK)
    ax.set_yticks([])
    ax.set_xlim(1929, 1991)
    ax.set_xticks(range(1930, 1991, 10))
    ax.tick_params(colors=MUTED)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in [train_c, val_c, test_c]]
    ax.legend(handles, ["training (rolling 5-year targets)", "validation [T−5, T)",
                        "test [T, T+10)"], ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.16), frameon=False, fontsize=10.5)

    # Anatomy of one snapshot.
    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 1.6)
    ax2.add_patch(FancyBboxPatch((0.1, 0.35), 5.6, 0.8, boxstyle="round,pad=0.02,rounding_size=0.08",
                                 color=FAINT))
    ax2.add_patch(FancyBboxPatch((5.9, 0.35), 4.0, 0.8, boxstyle="round,pad=0.02,rounding_size=0.08",
                                 color="#dce7f5"))
    ax2.text(2.9, 0.92, "history: everything before the cutoff", ha="center", fontsize=11,
             color=INK, fontweight="bold")
    ax2.text(2.9, 0.56, "all artist, curator and exhibition edges are visible", ha="center",
             fontsize=10.5, color=MUTED)
    ax2.text(7.9, 0.92, "target exhibitions", ha="center", fontsize=11, color=INK,
             fontweight="bold")
    ax2.text(7.9, 0.56, "features + curators visible; artists hidden", ha="center",
             fontsize=10.5, color=MUTED)
    ax2.text(0.1, 1.42, "Every snapshot (training, validation or test) has the same shape:",
             fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig_splits.png", dpi=170)
    plt.close(fig)


def pipeline():
    steps = [("MoMA records", "1,787 shows\n1929–1989", FAINT),
             ("Snapshot", "history < T,\ntarget shows", FAINT),
             ("HeteroData", "artists, shows,\ncurators", "#dce7f5"),
             ("R-GCN encoder", "3 layers,\n4 relations", "#dce7f5"),
             ("Decoder", "two towers:\nscore(show, artist)", "#dce7f5"),
             ("Ranking", "MAP@20 over\nreturning artists", FAINT)]
    fig, ax = plt.subplots(figsize=(12, 2.3))
    ax.axis("off")
    w, gap = 1.7, 0.42
    for i, (title, sub, color) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.15), w, 1.1, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    color=color))
        ax.text(x + w / 2, 0.93, title, ha="center", va="center", fontsize=11,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, 0.5, sub, ha="center", va="center", fontsize=9.8, color=MUTED)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.04, 0.7), (x + w + gap - 0.04, 0.7),
                                         arrowstyle="-|>", mutation_scale=14, color=MUTED, lw=1.4))
    ax.set_xlim(-0.05, len(steps) * (w + gap) - gap + 0.05)
    ax.set_ylim(0, 1.4)
    fig.tight_layout()
    fig.savefig(OUT / "fig_pipeline.png", dpi=170)
    plt.close(fig)


def curator_link():
    """Curator effect where a curator-artist link exists vs where it cannot, with seed-aware CIs."""
    path = ROOT / "results" / "analysis" / "ablations_by_curator_link.csv"
    if not path.exists():
        print("run 04_analysis first for", path.name)
        return
    t = pd.read_csv(path)
    labels = {"R-GCN: curators vs none": "R-GCN: curators vs none",
              "R-GCN: real vs shuffled curators": "R-GCN: real vs shuffled curators",
              "Heuristic: curator collaboration vs popularity":
                  "Heuristic: curator collaboration\nvs popularity"}
    t = t[t["comparison"].isin(labels)]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    colors = {"curator-artist link": EXH, "no link": "#9a9994"}
    names = list(labels)
    for j, (stratum, color) in enumerate(colors.items()):
        for i, comp in enumerate(names):
            r = t[(t["comparison"] == comp) & (t["stratum"] == stratum)].iloc[0]
            y = len(names) - 1 - i + (0.16 if j == 0 else -0.16)
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=color, lw=2.2,
                    solid_capstyle="round")
            ax.scatter(r["mean_diff"], y, s=60, color=color, edgecolor="white", linewidth=1.5,
                       zorder=3, label=f"{stratum} ({int(r['n'])} shows)" if i == 0 else None)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([labels[n] for n in reversed(names)])
    ax.set_xlabel("difference in MAP@20 (95% CI, resampling shows and seeds)")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=FAINT)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    fig.suptitle("Curators help only where they have worked with the show's artists before",
                 x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig_curator_link.png", dpi=170)
    plt.close(fig)


def seed_aware_ablations():
    """Pooled differences with CIs that resample both test exhibitions and training seeds."""
    path = ROOT / "results" / "analysis" / "ablations_seed_aware.csv"
    if not path.exists():
        print("run 04_analysis first for", path.name)
        return
    t = pd.read_csv(path).iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for y, r in t.iterrows():
        primary = "primary" in r["comparison"]
        color = EXH if r["ci_low"] > 0 else "#9a9994"
        ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=color, lw=2.2, solid_capstyle="round")
        ax.scatter(r["mean_diff"], y, s=70 if primary else 55, color=color, edgecolor="white",
                   linewidth=1.5, zorder=3)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t["comparison"])
    ax.set_xlabel("difference in MAP@20, A − B (95% CI, resampling shows and seeds)")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=FAINT)
    ax.set_axisbelow(True)
    fig.suptitle("Blue: the CI excludes zero. Gray: it does not.", x=0.02, ha="left",
                 fontsize=11, color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "fig_ablations_seed_aware.png", dpi=170)
    plt.close(fig)


def copy_result_figures():
    import shutil
    for name in ["eda/eda_overview", "analysis/main_map20", "analysis/subgroups",
                 "analysis/case_studies_T1960"]:
        src = ROOT / "results" / f"{name}.png"
        if src.exists():
            shutil.copy(src, OUT / src.name)


if __name__ == "__main__":
    copy_result_figures()
    seed_aware_ablations()
    schema()
    message_passing_gif()
    splits()
    pipeline()
    curator_link()
    print("figures in", OUT)
