"""Overlay the generated values on the dot plots of the article PDF.

For each figure that has reproduced dots (Figs 2, 3, 5, S2, S3, S9, S11): left, the figure as
published; right, the same crop with
  - a red ring around every dot that replay.py reproduces (|published - generated| <= 0.0005 pt),
  - a black + at the generated value: the dot's own x position, and the y position that the
    generated value has on the panel's axis (y_pt + (generated - published) / unit_per_pt),
  - a grey ring around every dot read from the figure that is not reproduced,
  - a label on each reproduced column with its stream positions and constants.

Writes overlays/figure_<N>_overlay.png and a few close-ups overlays/figure_<N>_zoom_<group>.png.
Needs PyMuPDF, NumPy and matplotlib, the article PDF in sources/ (README, Run), and compare.csv
(written by replay.py) and PMC11142168-figure-dots.csv (written by extract_pdf_dots.py).
"""
import csv
import re
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1101--2024.05.23.595581.pdf"
DOTS = HERE / "PMC11142168-figure-dots.csv"
COMPARE = HERE / "compare.csv"
OUT = HERE / "overlays"
ZOOM = 6          # render scale (pixels per pt)
TOL_PT = 5e-4     # replay.py's tolerance on the page
RED, GREY = "#d62728", "0.5"
EXTRA = 1.2        # inches below the crops for the legend and the note
MAX_BYTES = 950_000

# crop of the whole figure on the page: (x0, y0, x1, y1) in pt
CROPS = {
    "2": (58, 30, 575, 493),
    "3": (372, 60, 520, 224),
    "5": (62, 285, 540, 431),
    "S2": (358, 290, 520, 428),
    "S3": (92, 280, 520, 432),
    "S9": (85, 170, 505, 466),
    "S11": (22, 170, 585, 466),
}
# where the label of a reproduced column goes: "above" its dots, at a value of the panel's y axis
# ("value", v), at a fixed page y ("abs", y_pt), or beside its dots ("left", "right"); chosen so
# that labels cover no dot
MODE = {"2": "above", "3": "above", "5": ("abs", 414), "S2": "above", "S3": ("value", -28),
        "S9": ("value", 45), "S11": ("value", 52)}
MODE_OVERRIDE = {
    ("Fig 2F", "State 1"): "right", ("Fig 3C", "PPC"): "left",
    ("Fig S3B", "Trial t"): ("vright", -33), ("Fig S3B", "Trial t+1"): ("value", -24),
    ("Fig S11A PPC", "State 1"): ("vright", 40), ("Fig S3C", "Trial t+1"): "left",
    ("Fig S9A AC", "State 1"): ("vright", 45), ("Fig S9A AC", "All State"): ("value", 8),
    ("Fig S11A AC", "State 1"): ("vright", 52), ("Fig S11A AC", "All State"): ("value", 10),
}
UNITS = {"2": "%", "3": "%", "5": "model performance", "S2": "%", "S3": "%", "S9": "total abs(beta weight)",
         "S11": "total abs(beta weight)"}
# close-ups: (figure, panel, column, group slug), to show the crosses sit on the dots
ZOOMS = [("S3", "Fig S3A", "Trial t", "s3a_trial_t"), ("S9", "Fig S9C PPC", "State 1", "s9c_ppc_state_1"),
         ("S11", "Fig S11D AC", "State 1", "s11d_ac_state_1")]

# constants of generate.py: (mean, sem); the sd of the draws is sem * sqrt(n), except in Fig S2C
# where the second number is the sd.
CONST = {
    ("Fig 2C", "State 1"): (88.0, 1.2), ("Fig 2C", "State 2"): (58.0, 3.2), ("Fig 2C", "State 3"): (56.0, 2.8),
    ("Fig 2F", "State 1"): (57.0, 9.5), ("Fig 2F", "State 2"): (21.0, 4.0), ("Fig 2F", "State 3"): (22.0, 3.0),
    ("Fig 3C", "PPC"): (74.1609, 3.9),
    ("Fig 5B", "Behavior only"): (0.093, 0.009), ("Fig 5B", "Behavior + coupling"): (0.095, 0.011),
    ("Fig 5C", "Behavior only"): (0.091, 0.004), ("Fig 5C", "Behavior + coupling"): (0.087, 0.006),
    ("Fig 5D", "Behavior only"): (0.089, 0.007), ("Fig 5D", "Behavior + coupling"): (0.122, 0.004),
    ("Fig 5E", "Behavior only"): (0.112, 0.007), ("Fig 5E", "Behavior + coupling"): (0.118, 0.003),
    ("Fig S3A", "Trial t"): (-1.1, 0.3), ("Fig S3A", "Trial t+1"): (-0.2, 0.8),
    ("Fig S3B", "Trial t"): (-18.6, 3.7), ("Fig S3B", "Trial t+1"): (-1.2, 1.1),
    ("Fig S3C", "Trial t"): (0.1, 0.5), ("Fig S3C", "Trial t+1"): (-9.8, 3.9),
}
CONST_SD = {("Fig S2C", "No Opto"): (71.6, 9.3), ("Fig S2C", "Opto"): (73.3291, 8.2)}
_S9 = [(36.4, 7.2), (8.3, 1.8), (6.9, 1.6), (34.2, 6.8), (8.1, 2.2), (7.2, 2.3),
       (14.3, 1.4), (11.6, 0.8), (9.9, 0.6), (24.2, 1.8), (12.6, 1.4), (13.6, 1.9)]
_S11 = [(34.4, 4.2), (6.8, 1.4), (7.3, 1.4), (6.8, 0.9), (35.2, 3.8), (8.2, 2.0), (7.9, 1.6), (7.6, 1.3),
        (11.8, 1.1), (13.6, 1.1), (10.4, 0.4), (18.4, 2.1), (19.7, 1.4), (14.3, 1.8), (13.6, 1.9), (9.2, 1.3)]
for _name, _letters, _params in (("S9", "ABC", _S9), ("S11", "ABCD", _S11)):
    _k = 0
    for _area in ("AC", "PPC"):
        for _state in ("State 1", "All State"):
            for _letter in _letters:
                CONST[(f"Fig {_name}{_letter} {_area}", _state)] = _params[_k]
                _k += 1


def figure_id(panel):
    return re.match(r"Fig (S?\d+)", panel).group(1)


def generator_text(rows):
    """e.g. 'NumPy np.random.seed(46); normal()' from the generator and seeds in compare.csv."""
    gens = {r["generator"] for r in rows}
    seeds = sorted({int(r["seed"]) for r in rows})
    assert len(gens) == 1, gens
    if gens == {"pcg64"}:
        return "NumPy default_rng(%s).normal()" % ", ".join(map(str, seeds))
    return "NumPy np.random.seed(%s); normal()" % ", ".join(map(str, seeds))


def label_text(panel, column, rows, with_seed):
    pos = [int(r["stream_position"]) for r in rows]
    n_draw = max(pos) - min(pos) + 1
    text = f"draws {min(pos)}-{max(pos)}"
    if with_seed:
        text = f"seed {rows[0]['seed']}, " + text
    key = (panel, column)
    if key in CONST_SD:
        mean, sd = CONST_SD[key]
    else:
        mean, sem = CONST[key]
        n = 6 if panel == "Fig 2F" else n_draw     # Fig 2F draws six values and shows five
        sd = sem * np.sqrt(n)
    return f"{text}\n{mean:g} + {sd:.4g} z"


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def load():
    gen = {}
    for r in csv.DictReader(open(COMPARE)):
        gen[(r["figure"], r["column"], r["dot"])] = r
    pts = []
    for r in csv.DictReader(open(DOTS)):
        g = gen.get((r["figure"], r["column"], r["dot"]))
        d = {"panel": r["figure"], "column": r["column"], "dot": r["dot"], "page": int(r["page"]),
             "x": float(r["x_pt"]), "y": float(r["y_pt"]), "value": float(r["y_value"]),
             "per_pt": float(r["unit_per_pt"]), "cmp": g, "ok": False}
        if g is not None:
            d["generated"] = float(g["generated"])
            d["diff"] = float(g["published"]) - d["generated"]
            d["ok"] = abs(d["diff"]) <= TOL_PT * abs(d["per_pt"])        # replay.py's rule
            # the generated value on the page: value is linear in y_pt within the panel
            d["y_gen"] = d["y"] + (d["generated"] - d["value"]) / d["per_pt"]
        pts.append(d)
    return pts


def draw_markers(ax, rep, other, k, ring=6.0, cross=4.0):
    """k: font points per page point of this axes (marker sizes are in points)."""
    if other:
        ax.scatter([r["x"] for r in other], [r["y"] for r in other], s=(ring * k) ** 2, facecolors="none",
                   edgecolors=GREY, linewidths=0.8, zorder=3)
    ax.scatter([r["x"] for r in rep], [r["y"] for r in rep], s=(ring * k) ** 2, facecolors="none",
               edgecolors=RED, linewidths=1.1, zorder=4)
    sc = ax.scatter([r["x"] for r in rep], [r["y_gen"] for r in rep], s=(cross * k) ** 2, marker="+",
                    color="black", linewidths=0.8, zorder=5)
    sc.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white")])


def legend_handles():
    return [
        Line2D([], [], ls="", marker="o", mfc="none", mec=RED, mew=1.0, ms=8, label="published dot, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", mew=1.0, ms=8, label="generated value"),
        Line2D([], [], ls="", marker="o", mfc="none", mec=GREY, mew=1.0, ms=8, label="published dot, not reproduced"),
    ]


def save(fig, path, dpi):
    while True:
        fig.savefig(path, dpi=dpi)
        if path.stat().st_size <= MAX_BYTES or dpi <= 60:
            return
        dpi = int(dpi * 0.85)


def overlay(doc, fid, pts):
    f = [p for p in pts if figure_id(p["panel"]) == fid]
    rep = [p for p in f if p["ok"]]
    other = [p for p in f if not p["ok"]]
    page = doc[f[0]["page"] - 1]
    x0, y0, x1, y1 = CROPS[fid]
    clip = fitz.Rect(x0, y0, min(x1, page.rect.width), min(y1, page.rect.height))
    img = render(page, clip)

    w_in = float(np.clip(clip.width / 60, 4.0, 7.5))
    h_in = w_in * clip.height / clip.width
    k = w_in * 72 / clip.width
    fig, axes = plt.subplots(1, 2, figsize=(2 * w_in + 0.3, h_in + EXTRA))
    for ax in axes:
        ax.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    name = "Figure " + fid
    gen_txt = generator_text([p["cmp"] for p in rep])
    axes[0].set_title(f"{name} as published", fontsize=10)
    title = f"{name}: {len(rep)} of {len(f)} dots reproduced by {gen_txt}"
    axes[1].set_title("\n".join(re.findall(r".{1,%d}(?:\s|$)" % int(w_in * 11), title)).strip(), fontsize=9)

    ax = axes[1]
    draw_markers(ax, rep, other, k, ring=7.0 if fid in ("2", "3", "5", "S2") else 6.0)

    # one label per reproduced column
    seeds = {p["cmp"]["seed"] for p in rep}
    cols = {}
    for p in rep:
        cols.setdefault((p["panel"], p["column"]), []).append(p)
    fs = float(np.clip(4.2 * k * 1.1, 4.0, 7.0))
    for (panel, column), col in cols.items():
        text = label_text(panel, column, [p["cmp"] for p in col], with_seed=len(seeds) > 1 and fid == "5")
        cx = float(np.mean([p["x"] for p in col]))
        mode = MODE_OVERRIDE.get((panel, column), MODE[fid])
        kw = dict(ha="center", va="bottom")
        if mode == "above":
            pos = (cx, min(p["y"] for p in col) - 5)
        elif mode in ("left", "right"):
            cy = float(np.mean([p["y"] for p in col]))
            pos = (min(p["x"] for p in col) - 7, cy) if mode == "left" else (max(p["x"] for p in col) + 7, cy)
            kw = dict(ha="right" if mode == "left" else "left", va="center")
        elif mode[0] in ("value", "vright"):
            p0 = col[0]
            yv = p0["y"] + (mode[1] - p0["value"]) / p0["per_pt"]
            if mode[0] == "value":
                pos, kw = (cx, yv), dict(ha="center", va="center")
            else:
                pos, kw = (max(p["x"] for p in col) + 7, yv), dict(ha="left", va="center")
        else:
            pos = (cx, mode[1])
            kw = dict(ha="center", va="top")
        ax.annotate(text, pos, fontsize=fs, color=RED, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=RED, lw=0.4, alpha=0.9), **kw)

    H = h_in + EXTRA
    fig.legend(handles=legend_handles(), loc="lower center", bbox_to_anchor=(0.5, 0.03 / H), ncol=3, fontsize=8,
               frameon=False)
    mu = max(abs(p["diff"]) for p in rep)
    mpt = max(abs(p["diff"]) / abs(p["per_pt"]) for p in rep)
    fig.text(0.5, 0.52 / H, f"largest |published - generated| in this figure: {mu:.2g} ({UNITS[fid]} units), "
             f"{mpt:.1g} pt on the page", ha="center", fontsize=7.5, color="0.3")
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.55 / H, bottom=0.85 / H, wspace=0.03)
    path = OUT / f"figure_{fid}_overlay.png"
    save(fig, path, 200)
    plt.close(fig)
    return len(rep), len(f)


def zoom(doc, fid, panel, column, slug, pts):
    col = [p for p in pts if p["panel"] == panel and p["column"] == column]
    rep = [p for p in col if p["ok"]]
    page = doc[col[0]["page"] - 1]
    ys = [p["y"] for p in col] + [p["y_gen"] for p in rep]
    xs = [p["x"] for p in col]
    pad = 6
    clip = fitz.Rect(min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
    if clip.width < 30:                         # keep a readable aspect for narrow columns
        c = (clip.x0 + clip.x1) / 2
        clip.x0, clip.x1 = c - 15, c + 15
    if clip.height < 30:
        c = (clip.y0 + clip.y1) / 2
        clip.y0, clip.y1 = c - 15, c + 15
    img = render(page, clip)
    w_in = 4.0
    k = w_in * 72 / clip.width
    fig, ax = plt.subplots(figsize=(w_in, w_in * clip.height / clip.width + 0.9))
    ax.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
    ax.set_xlim(clip.x0, clip.x1)
    ax.set_ylim(clip.y1, clip.y0)
    ax.axis("off")
    draw_markers(ax, rep, [p for p in col if not p["ok"]], k, ring=3.2, cross=2.2)
    cmp = [p["cmp"] for p in rep]
    pos = [int(r["stream_position"]) for r in cmp]
    ax.set_title(f"Figure {fid}, {panel[4:]}, {column} (close-up)\n{generator_text(cmp)}, "
                 f"draws {min(pos)}-{max(pos)}", fontsize=7)
    fig.legend(handles=legend_handles()[:2], loc="lower center", ncol=2, fontsize=7, frameon=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.1)
    path = OUT / f"figure_{fid}_zoom_{slug}.png"
    save(fig, path, 200)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    pts = load()
    doc = fitz.open(PDF)
    fids = list(dict.fromkeys(figure_id(p["panel"]) for p in pts if p["ok"]))
    for fid in fids:
        n, m = overlay(doc, fid, pts)
        print(f"Figure {fid}: {n} of {m} dots reproduced")
    for z in ZOOMS:
        zoom(doc, *z, pts)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
