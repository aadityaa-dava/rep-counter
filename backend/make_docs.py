"""Build the README visuals from the real results: demo GIFs, angle plots, pipeline diagram,
and the results table (inserted into README.md between the RESULTS markers).
Run from the repo root:  python3 backend/make_docs.py"""
import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

OUT, DOCS = "results", "docs"
os.makedirs(DOCS, exist_ok=True)
VIOLET, CORAL, TEAL, SUN, BLUE, INK = "#6C47FF", "#FF6B57", "#12B8A6", "#FFB020", "#2F7DE1", "#1B1740"

# the clip used for each exercise in the README (first one that exists is used)
DEMO = {"pushup": ["pushup1"], "squat": ["squat2", "squat1"], "curl": ["bicepcurl1", "bicepcurl2"]}
COLOR = {"pushup": VIOLET, "squat": CORAL, "curl": TEAL}
THRESH = {"pushup": (130, 150), "squat": (150, 160), "curl": (120, 135)}   # start, end (see rep_counter.py)


def first_existing(names):
    """Return the first clip name that has results, else None."""
    for n in names:
        if os.path.exists(f"{OUT}/{n}_reps.csv") and os.path.exists(f"{OUT}/{n}_annotated.mp4"):
            return n
    return None


def make_gif(name, dst):
    """Annotated video -> small looping GIF (400 px wide, 8 fps, first 6 seconds)."""
    vf = "fps=8,scale=400:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-t", "6", "-i", f"{OUT}/{name}_annotated.mp4",
                    "-vf", vf, "-loop", "0", dst], check=True)


def make_plot(name, kind, dst):
    """Angle over time with the two thresholds and each counted rep shaded."""
    ang = pd.read_csv(f"{OUT}/{name}_angles.csv")
    reps = pd.read_csv(f"{OUT}/{name}_reps.csv")
    start, end = THRESH[kind]
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=130)
    ax.plot(ang["time_s"], ang["angle"], lw=2.2, color=COLOR[kind])
    ax.axhline(start, color=CORAL, ls="--", lw=1, label=f"rep starts below {start}°")
    ax.axhline(end, color=BLUE, ls="--", lw=1, label=f"rep ends above {end}°")
    for _, r in reps.iterrows():
        full = r["quality"] == "full"
        ax.axvspan(r["start_s"], r["end_s"], color=COLOR[kind] if full else SUN, alpha=0.16 if full else 0.3, lw=0)
        ax.text((r["start_s"] + r["end_s"]) / 2, 183, str(int(r["rep"])), ha="center", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 195)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("joint angle (degrees)")
    ax.set_title(f"{name}: {len(reps)} reps counted", fontsize=11, color=INK)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(dst)
    plt.close(fig)


def make_pipeline(dst):
    """Simple block diagram of the processing pipeline."""
    steps = [("Video file\nor webcam", "#ECE7FF"), ("YOLOv8n-pose\nTensorRT FP16", "#E1D9FF"),
             ("ByteTrack\n(largest person)", "#FFE9E5"), ("Joint angle\n(elbow or knee)", "#FFD9D2"),
             ("State machine\n2 thresholds", "#D9F5F1"), ("Reps, CSV,\nannotated video", "#BDEFE8")]
    fig, ax = plt.subplots(figsize=(12, 2.2), dpi=130)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 2.2)
    ax.axis("off")
    for i, (txt, col) in enumerate(steps):
        x = 0.1 + i * 1.98
        ax.add_patch(FancyBboxPatch((x, 0.5), 1.6, 1.2, boxstyle="round,pad=0.03,rounding_size=0.15",
                                    fc=col, ec=INK, lw=1.2))
        ax.text(x + 0.8, 1.1, txt, ha="center", va="center", fontsize=9, color=INK, fontweight="bold")
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 1.95, 1.1), xytext=(x + 1.64, 1.1),
                        arrowprops=dict(arrowstyle="->", color=VIOLET, lw=2))
    fig.savefig(dst, bbox_inches="tight")
    plt.close(fig)


def results_markdown():
    """Evaluation table (from results/evaluation.csv) as markdown."""
    if not os.path.exists(f"{OUT}/evaluation.csv"):
        return "_Run `python3 backend/evaluate.py` to create the evaluation table._"
    df = pd.read_csv(f"{OUT}/evaluation.csv")
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    rows = "\n".join("| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in r) + " |"
                     for r in df.itertuples(index=False))
    return head + rows


def fill_readme(table):
    """Put the table between the RESULTS markers in README.md."""
    if not os.path.exists("README.md"):
        return
    txt = open("README.md").read()
    a, b = "<!-- RESULTS_START -->", "<!-- RESULTS_END -->"
    if a in txt and b in txt:
        pre, rest = txt.split(a, 1)
        post = rest.split(b, 1)[1]
        open("README.md", "w").write(f"{pre}{a}\n\n{table}\n\n{b}{post}")


if __name__ == "__main__":
    make_pipeline(f"{DOCS}/pipeline.png")
    print("pipeline diagram done")
    for kind, names in DEMO.items():
        n = first_existing(names)
        if n is None:
            print(f"skip {kind}: no results found")
            continue
        make_gif(n, f"{DOCS}/demo_{kind}.gif")
        make_plot(n, kind, f"{DOCS}/angles_{kind}.png")
        print(f"{kind}: used {n}")
    fill_readme(results_markdown())
    print("docs written to", DOCS)
