"""Read the plotted dots of the paper's dot-plot figures straight out of its PDF.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF in sources/ (see README, "Run").
Writes `PMC11142168-figure-dots.csv`: one row per plotted dot, with its centre in PDF points as
drawn on the page and its value in the units of the figure's y axis.

No random-number generator is involved here; `replay.py` and `checks.py` read the CSV.

How a dot is found. Every closed filled or stroked shape of 0.3-30 pt that is roughly square is
a marker. Markers of the same shape inside the same plot panel (the clip rectangle the plotting
library sets for each axes) form a family; dots drawn twice at the same places (a fill and an
outline) are kept once. Within a panel the dots are split into columns wherever there is a gap
of more than 15 pt sideways (the dots of one column are jittered by a few points). Rows are in
the order the PDF draws the dots.

The y value comes from the panel's tick marks (short horizontal lines left of the y axis). The
tick labels are drawn as outlines in this PDF, so the value of the top tick and the step to the
next one are entered below by hand (TICKS) from the printed axis labels.
"""

import csv
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1101--2024.05.23.595581.pdf"
OUT = HERE / "PMC11142168-figure-dots.csv"

MIN_MARKER, MAX_MARKER = 0.3, 30.0
MIN_PANEL_FRACTION = 0.004
MIN_FAMILY = 5
COLUMN_GAP_PT = 15.0

# (page, panel rectangle x0,y0 as printed by the extractor) -> figure label, column labels
PANELS = {
    (20, "409.0,71.3"): ("Fig 2C", ["State 1", "State 2", "State 3"]),
    (20, "92.0,417.3"): ("Fig 2F", ["State 1", "State 2", "State 3"]),
    (20, "250.1,417.3"): ("Fig 2G", ["State 1", "State 2", "State 3"]),
    (20, "417.2,417.3"): ("Fig 2H", ["State 1", "State 2", "State 3"]),
    (21, "414.2,92.1"): ("Fig 3C", ["AC", "PPC"]),
    (23, "88.8,307.4"): ("Fig 5B", ["Behavior only", "Behavior + coupling"]),
    (23, "198.9,307.4"): ("Fig 5C", ["Behavior only", "Behavior + coupling"]),
    (23, "336.8,308.3"): ("Fig 5D", ["Behavior only", "Behavior + coupling"]),
    (23, "445.4,308.3"): ("Fig 5E", ["Behavior only", "Behavior + coupling"]),
    (25, "405.1,298.1"): ("Fig S2C", ["No Opto", "Opto"]),
    (26, "125.9,327.4"): ("Fig S3A", ["Trial t", "Trial t+1"]),
    (26, "266.0,327.4"): ("Fig S3B", ["Trial t", "Trial t+1"]),
    (26, "406.1,327.4"): ("Fig S3C", ["Trial t", "Trial t+1"]),
}
for _pg, _rows, _xs, _name, _cols in (
        (32, ("194.8", "326.3"), ("113.0", "253.2", "393.5"), "S9", ["State 1", "All State"]),
        (34, ("196.3", "327.7"), ("42.9", "184.1", "325.3", "466.5"), "S11", ["State 1", "All State"])):
    for _r, _area in zip(_rows, ("AC", "PPC")):
        for _x, _letter in zip(_xs, "ABCD"):
            PANELS[(_pg, f"{_x},{_r}")] = (f"Fig {_name}{_letter} {_area}", _cols)

# value of the top tick and the signed step to the next one, by number of ticks on the panel's
# y axis, read from the printed axis labels
TICKS = {
    20: {6: (100.0, -20.0), 5: (80.0, -20.0), 3: (20.0, -20.0)},   # 2C accuracy %; 2F/2G occupancy %; 2H change
    21: {7: (90.0, -10.0)},                                       # decoding accuracy (%): 90 ... 30
    23: {3: (0.2, -0.1)},                                         # avg. model perf.: 0.2, 0.1, 0.0
    25: {7: (100.0, -10.0)},                                      # accuracy (%): 100 ... 40
    26: {4: (20.0, -20.0)},                                       # change in accuracy (%): 20, 0, -20, -40
    32: {8: (70.0, -10.0)},                                       # total abs(beta weight): 70 ... 0
    34: {8: (70.0, -10.0)},
}


def panel_of(stack, level, page_area):
    best = None
    for k, r in stack.items():
        if k < level and MIN_PANEL_FRACTION * page_area <= r.get_area() < 0.95 * page_area:
            if best is None or k > best[0]:
                best = (k, r)
    if best is None:
        return None
    r = best[1]
    return (round(r.x0, 1), round(r.y0, 1), round(r.x1, 1), round(r.y1, 1))


def signature(d):
    r = d["rect"]
    w, h = r.width, r.height
    if w < MIN_MARKER or h < MIN_MARKER or w > MAX_MARKER or h > MAX_MARKER:
        return None
    if not (0.5 <= w / h <= 2.0):
        return None
    ops = tuple(it[0] for it in d["items"])
    if not ops or set(ops) == {"l"} and len(ops) < 3:
        return None
    if d.get("type") == "s" and ops.count("c") < 4:
        return None
    return d.get("type"), ops, round(w, 1), round(h, 1)


def families(page):
    """[(panel, [(x, y), ...])] with the markers in drawing order."""
    area = page.rect.get_area()
    groups, stack = {}, {}
    for d in page.get_drawings(extended=True):
        lvl = d.get("level", 0)
        if d.get("type") == "clip":
            for k in [k for k in stack if k >= lvl]:
                del stack[k]
            if d.get("scissor") is not None:
                stack[lvl] = fitz.Rect(d["scissor"])
            continue
        if d.get("type") == "group":
            continue
        for k in [k for k in stack if k >= lvl]:
            del stack[k]
        shape = signature(d)
        if shape is None:
            continue
        r = d["rect"]
        groups.setdefault((panel_of(stack, lvl, area), shape), []).append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
    return [(panel, mk) for (panel, _), mk in groups.items() if len(mk) >= MIN_FAMILY]


def y_ticks(page, panel):
    """y positions (points) of the tick marks left of the panel's y axis, top to bottom."""
    x0, y0, x1, y1 = panel
    ys = set()
    for d in page.get_drawings():
        if d["type"] not in ("s", "fs") or len(d["items"]) != 1 or d["items"][0][0] != "l":
            continue
        r = d["rect"]
        if r.height < 0.01 and 1.5 < r.width < 6 and x0 - 8 <= r.x1 <= x0 + 3 and y0 - 6 <= r.y0 <= y1 + 6:
            ys.add(round(r.y0, 4))
    return sorted(ys)


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF.relative_to(HERE)}: put the article PDF there (README, Run)")
    doc = fitz.open(str(PDF))
    rows = []
    for pno in sorted({p for p, _ in PANELS}):
        page = doc[pno - 1]
        seen, found = [], {}
        for panel, mk in families(page):
            if panel is None:
                continue
            key = (pno, "%.1f,%.1f" % panel[:2])
            if key not in PANELS:
                continue
            pos = [tuple(m) for m in mk]
            if pos in seen:
                continue                                   # the same dots drawn twice
            seen.append(pos)
            found.setdefault(key, (panel, []))[1].extend(mk)
        for key, (panel, mk) in sorted(found.items()):
            label, col_names = PANELS[key]
            ticks = np.array(y_ticks(page, panel))
            top, step = TICKS[pno][len(ticks)]
            slope, icpt = np.polyfit(ticks, top + step * np.arange(len(ticks)), 1)   # value = icpt + slope * y_pt
            xs = np.array([m[0] for m in mk])
            order = np.argsort(xs)
            col_of, c = np.zeros(len(mk), dtype=int), 0
            for a, b in zip(order[:-1], order[1:]):
                if xs[b] - xs[a] > COLUMN_GAP_PT:
                    c += 1
                col_of[b] = c
            assert c + 1 == len(col_names), (key, c + 1)
            count = {}
            for i, (x, y) in enumerate(mk):
                col = int(col_of[i])
                dot = count.get(col, 0)
                count[col] = dot + 1
                rows.append({
                    "figure": label, "column": col_names[col], "dot": dot, "page": pno,
                    "x_pt": repr(float(x)), "y_pt": repr(float(y)),
                    "y_value": repr(float(icpt + slope * y)), "unit_per_pt": repr(float(slope)),
                })
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} dots in {len({r['figure'] for r in rows})} panels written to {OUT.name}")


if __name__ == "__main__":
    main()
