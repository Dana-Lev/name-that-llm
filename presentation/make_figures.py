"""Draw the charts of the midpoint slides into presentation/figures/ (PNG).

    .venv/bin/python presentation/make_figures.py

Every figure is drawn from files that already exist: data/train.csv,
experiments.csv and the saved out-of-fold predictions in oof/. Run it again
after experiments.csv changes, then rebuild the deck (build_deck.py) or replace
the picture in Google Slides.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from oof_blend import LABELS, ROOT, ladder, load, member, recall_per_model  # noqa: E402
from src.data import LABS  # noqa: E402

FIGURES = ROOT / "presentation" / "figures"
# The deck's colours (build_deck.py): violet for our result, grey for the comparison.
BLUE, ORANGE, GREY, INK, MUTED = "#6d28d9", "#e0531f", "#bdbac9", "#17152b", "#6b6a7b"

plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 11, "text.color": INK,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.grid": True, "grid.color": "#e8e6f0", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.transparent": True,
    "axes.facecolor": "none", "xtick.labelsize": 10, "ytick.labelsize": 10,
})  # fmt: skip

# The submissions that brought a new idea, by their name in experiments.csv.
MILESTONES = {
    "tfidf_logreg": "TF-IDF\nbaseline",
    "full_blend": "+ DeBERTa,\nQwen features",
    "pool_blend": "open pool",
    "pool_two_deberta_blend": "readers trained\non the pool",
    "pool_glm_blend": "GLM step",
    "pool_glm_prefix_large_blend": "large DeBERTa,\n2 GLM prefixes",
    "pool_glm_prefix_qwen8b_tuned_centred_strong_blend": "prompt\ncentring",
    "centred_blend_qwen8b_group": "group\nreader",
}
# How strongly each centred submission centres; 0 is the same blend without centring.
ALPHAS = {
    "pool_glm_prefix_qwen8b_tuned_blend": 0.0,
    "pool_glm_prefix_qwen8b_tuned_centred_blend": 0.25,
    "pool_glm_prefix_qwen8b_tuned_centred_strong_blend": 0.5,
    "pool_glm_prefix_qwen8b_tuned_centred_075_blend": 0.75,
    "pool_glm_prefix_qwen8b_tuned_centred_09_blend": 0.9,
}


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"wrote figures/{name}.png")


def experiments():
    return pd.read_csv(ROOT / "experiments.csv", parse_dates=["date"])


def lengths():
    df, _, _ = load()
    words = df["text"].str.split().str.len()
    fig, ax = plt.subplots(figsize=(5.9, 3.0))
    ax.hist(words, bins=np.arange(30, 285, 10), color=BLUE, edgecolor="white", linewidth=1)
    for value, name, dx, align in ((words.median(), "median", -4, "right"), (words.mean(), "mean", 4, "left")):
        ax.axvline(value, color=INK, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(value + dx, ax.get_ylim()[1] * 0.97, f"{name} {value:.0f}", ha=align, va="top", fontsize=10)
    ax.set_xlabel("words per passage")
    ax.set_ylabel("passages")
    ax.grid(axis="x", visible=False)
    save(fig, "lengths")


def progress():
    log = experiments()
    sub = log[log["public_lb"].notna()].sort_values(["date", "public_lb"]).reset_index(drop=True)
    best = sub["public_lb"].cummax()
    is_best = sub["public_lb"] >= best

    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    ax.step(sub["date"], best, where="post", color=BLUE, linewidth=2, zorder=2)
    ax.scatter(sub["date"][~is_best], sub["public_lb"][~is_best], s=28, color=GREY, zorder=3,
               label="submission that did not beat our best")  # fmt: skip
    ax.scatter(sub["date"][is_best], sub["public_lb"][is_best], s=42, color=BLUE, edgecolor="white",
               linewidth=1.5, zorder=4, label="new best on the public leaderboard")  # fmt: skip

    marked = sub[sub["name"].isin(MILESTONES)].drop_duplicates("name")
    for i, (_, row) in enumerate(marked.iterrows()):
        below = row["name"] in ("pool_blend", "pool_glm_blend", "pool_glm_prefix_qwen8b_tuned_centred_strong_blend")
        ax.annotate(
            f"{MILESTONES[row['name']]}\n{row['public_lb']:.3f}", (row["date"], row["public_lb"]),
            xytext=(10, -12) if below else (-8, 10), textcoords="offset points",
            ha="left" if below else "right", va="top" if below else "bottom", fontsize=10, linespacing=1.15,
        )  # fmt: skip
    ax.set_ylabel("public leaderboard (balanced accuracy)")
    ax.set_ylim(0.30, 0.74)
    ax.set_xlim(sub["date"].min() - pd.Timedelta(days=6), sub["date"].max() + pd.Timedelta(days=4))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.TH))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", fontsize=10, handletextpad=0.3)
    save(fig, "progress")


def alpha():
    log = experiments().drop_duplicates("name", keep="last").set_index("name")
    rows = log.loc[list(ALPHAS)]
    x = np.array(list(ALPHAS.values()))
    local = rows["cv_mean"].to_numpy() - rows["cv_mean"].iloc[0]
    public = rows["public_lb"].to_numpy() - rows["public_lb"].iloc[0]

    fig, ax = plt.subplots(figsize=(5.7, 3.1))
    ax.plot(x, local, color=GREY, linewidth=2, marker="o", markersize=7, markeredgecolor="white",
            label="train.csv, 5 folds")  # fmt: skip
    ax.plot(x, public, color=BLUE, linewidth=2, marker="o", markersize=7, markeredgecolor="white",
            label="public leaderboard")  # fmt: skip
    ax.legend(loc="upper left", fontsize=10)
    for xi, value in zip(x[1:], public[1:]):
        left = xi == 0.75  # the line falls away to the right of this point, so its label sits to the left
        ax.annotate(f"+{value:.3f}", (xi, value), xytext=(-6 if left else 0, -15), textcoords="offset points",
                    ha="right" if left else "center", fontsize=10)
    ax.set_xticks(x)
    ax.set_xlim(-0.05, 0.97)
    ax.set_ylim(-0.005, 0.040)
    ax.set_xlabel("centring strength (alpha)")
    ax.set_ylabel("gain over no centring")
    ax.grid(axis="x", visible=False)
    save(fig, "alpha")


def recall():
    rows, final, _, y, _ = ladder()
    before = recall_per_model(y, member("tfidf_logreg").argmax(axis=1))
    after = recall_per_model(y, final.argmax(axis=1))

    fig, ax = plt.subplots(figsize=(7.1, 2.5))
    position, ticks, x = 0.0, [], []
    for lab, models in LABS.items():
        start = position
        for _ in models:
            x.append(position)
            position += 1
        ax.text((start + position - 1) / 2, 1.04, lab.replace("Moonshot AI", "Moonshot\nAI"), ha="center", va="bottom", fontsize=10, color=MUTED, fontweight="bold")
        ticks.append((start - 0.6, position - 0.4))
        position += 0.7
    x = np.array(x)
    ax.bar(x - 0.2, before, width=0.36, color=GREY, label=f"TF-IDF baseline (mean {rows[0][1].mean():.3f})")
    ax.bar(x + 0.2, after, width=0.36, color=BLUE, label=f"our blend (mean {rows[-1][1].mean():.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels([name.replace("-preview", "") for name in LABELS], rotation=40, ha="right", rotation_mode="anchor", fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_xlim(x[0] - 0.7, x[-1] + 0.7)
    ax.set_ylabel("recall on train.csv")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.36), ncol=2, fontsize=10)
    save(fig, "recall")


if __name__ == "__main__":
    lengths()
    progress()
    alpha()
    recall()
