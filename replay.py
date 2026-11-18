"""Regenerate the plotted dots with NumPy and compare each one with its position in the PDF.

`generate.py` holds the generating program (seeds, means, SEMs). `PMC11142168-figure-dots.csv`
holds the dots read from the paper's PDF by `extract_pdf_dots.py`: `y_value` is the dot's value in
the units of the figure's y axis, taken from the panel's tick marks.

A generated value counts as reproduced when it lies within TOL_PT points (on the page) of the
drawn dot: 0.0005 pt is about 0.0002 mm, far below anything visible, and above the rounding of
the coordinates stored in the PDF (about 0.00003 pt) plus the offset between a marker's outline
box and its centre. The sizes of the differences are printed per figure.

Writes compare.csv and exits non-zero unless every compared dot is reproduced.
"""

import csv
import sys
from pathlib import Path

import numpy as np

from generate import values

HERE = Path(__file__).resolve().parent
TOL_PT = 5e-4

dots = {}
with open(HERE / "PMC11142168-figure-dots.csv", newline="") as fh:
    for r in csv.DictReader(fh):
        dots.setdefault((r["figure"], r["column"]), []).append(r)

# where each column starts in its stream: key -> (generator, seed, first stream position of the dots)
streams = {}
for k, pos in enumerate((0, 6, 12)):
    streams[("Fig 2C", f"State {k + 1}")] = ("legacy", 46, pos)
for k, pos in enumerate((0, 7, 12)):             # six values per state; one of them is not drawn as a dot
    streams[("Fig 2F", f"State {k + 1}")] = ("legacy", 46, pos)
streams[("Fig 3C", "PPC")] = ("legacy", 46, 0)
for figure, seeds in (("Fig 5B", (42, 47)), ("Fig 5C", (43, 48)), ("Fig 5D", (52, 57)), ("Fig 5E", (53, 58))):
    for label, seed in zip(("Behavior only", "Behavior + coupling"), seeds):
        streams[(figure, label)] = ("legacy", seed, 0)
streams[("Fig S2C", "No Opto")] = ("legacy", 42, 0)
streams[("Fig S2C", "Opto")] = ("legacy", 42, 15)
for k, (figure, label) in enumerate([(f, c) for f in ("Fig S3A", "Fig S3B", "Fig S3C") for c in ("Trial t", "Trial t+1")]):
    streams[(figure, label)] = ("legacy", 42, 12 * k)
for name, letters in (("S9", "ABC"), ("S11", "ABCD")):
    pos = 0
    for area, n in (("AC", 7), ("PPC", 8)):
        for state in ("State 1", "All State"):
            for letter in letters:
                streams[(f"Fig {name}{letter} {area}", state)] = ("pcg64", 42, pos)
                pos += n

def main():
    rows = []
    for key, gen in values.items():
        figure, column = key
        published = dots[key]
        assert len(published) == len(gen), (key, len(published), len(gen))
        generator, seed, first = streams[key]
        for i, (r, g) in enumerate(zip(published, gen)):
            pub = float(r["y_value"])
            tol = TOL_PT * abs(float(r["unit_per_pt"]))
            d = pub - float(g)
            rows.append({"figure": figure, "column": column, "dot": r["dot"], "generator": generator, "seed": seed,
                         "stream_position": first + i, "published": repr(pub), "generated": repr(float(g)),
                         "diff": "0" if d == 0 else f"{d:.2e}", "_ok": abs(d) <= tol,
                         "_pt": abs(d) / abs(float(r["unit_per_pt"]))})

    # the stream positions are an independent claim: values must be an affine image of the standard
    # normal draws at those positions, whichever (mean, sd) were used
    bad_position = 0
    for key, gen in values.items():
        generator, seed, first = streams[key]
        z = (np.random.RandomState(seed) if generator == "legacy" else np.random.default_rng(seed)).standard_normal(first + len(gen) + 1)
        zz = z[first:first + len(gen)]
        b, a = np.polyfit(zz, np.asarray(gen, dtype=float), 1)
        if np.abs(np.asarray(gen) - (a + b * zz)).max() > 1e-9:
            bad_position += 1
            print("stream position check failed for", key)

    fields = ["figure", "column", "dot", "generator", "seed", "stream_position", "published", "generated", "diff"]
    with open(HERE / "compare.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    for figure in dict.fromkeys(r["figure"] for r in rows):
        sub = [r for r in rows if r["figure"] == figure]
        print(f"{figure:14s} {sum(r['_ok'] for r in sub):3d} of {len(sub):3d} dots within {TOL_PT} pt "
              f"(largest difference {max(r['_pt'] for r in sub):.1e} pt)")
    n_ok = sum(r["_ok"] for r in rows)
    print(f"{n_ok} of {len(rows)} plotted dots reproduced within {TOL_PT} pt "
          f"({len(values)} columns, {len({k[0] for k in values})} panels; largest difference "
          f"{max(r['_pt'] for r in rows):.1e} pt)")
    sys.exit(0 if n_ok == len(rows) and not bad_position else 1)


if __name__ == "__main__":
    main()
