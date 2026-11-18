"""Consistency checks on the dots read from the PDF and on the numbers the paper prints next to them.

None of the checks 1-6 needs a generator to decide what a value is; 2 and 7 do use the same
seeded streams as replay.py, and 7 is a search for streams that did not match.
Run: python checks.py        (needs numpy and scipy; check 8 also needs PyMuPDF and sources/)
"""

import csv
import math
from pathlib import Path

import numpy as np
from scipy import stats

from generate import values
from replay import streams

HERE = Path(__file__).resolve().parent


def read(name):
    with open(HERE / name, newline="") as fh:
        return list(csv.DictReader(fh))


dots = {}
for r in read("PMC11142168-figure-dots.csv"):
    dots.setdefault((r["figure"], r["column"]), []).append(r)
y = {k: np.array([float(r["y_value"]) for r in v]) for k, v in dots.items()}
printed = read("printed_summaries.csv")


def close(text, value):
    """True when value rounds to the printed text at the printed number of decimals."""
    decimals = len(text.split(".")[1]) if "." in text else 0
    return round(value, decimals) == round(float(text), decimals)


def stream(generator, seed, n):
    return (np.random.RandomState(seed) if generator == "legacy" else np.random.default_rng(seed)).standard_normal(n)


# --------------------------------------------------------------------------------------------
print("1. Number of dots per column against the n the paper states")
for fig, col in [("Fig 3C", "AC"), ("Fig 3C", "PPC"), ("Fig S2C", "No Opto"), ("Fig S3A", "Trial t"), ("Fig 2C", "State 1"),
                 ("Fig 2F", "State 1"), ("Fig 5B", "Behavior only"), ("Fig 5D", "Behavior only"), ("Fig S9A AC", "State 1"),
                 ("Fig S9A PPC", "State 1"), ("Fig S11A AC", "State 1"), ("Fig S11A PPC", "State 1")]:
    print(f"   {fig:12s} {col:14s} {len(y[(fig, col)]):3d} dots")
print("   stated: Fig 3C n=7 AC and 8 PPC; S2C 15 sessions; S3 'n=2 mice (10 total sessions)'; Fig 2 'n=5 mice';")
print("           Fig 5, S9, S11 7 AC and 8 PPC datasets")

# --------------------------------------------------------------------------------------------
print("\n2. Constants of each column: value = mean + sd * z, fitted to the dots by least squares")
print("   (mean and sem = sd / sqrt(n) as used in generate.py are in the last two columns)")
print(f"   {'panel':13s} {'column':20s} {'n':>2s} {'fit mean':>9s} {'fit sem':>8s} {'fit sd':>8s} {'used mean':>9s} {'used sem':>8s}")
max_da = max_db = 0.0     # in points on the page
round_at = {}             # decimals at which the fitted mean and sem are round, per column (None: not round at 3 or fewer)


def decimals_needed(value, tol, figure):
    """Decimals (1 for the percent and weight panels, 3 for Fig 5, where values are about 0.1) at which
    value is within tol of a rounded number, else None. More decimals would match too easily."""
    d = 3 if figure == "Fig 5" or figure.startswith("Fig 5") else 1
    return d if abs(value - round(value, d)) <= tol else None


for key, gen in values.items():
    generator, seed, first = streams[key]
    n = len(gen)
    z = stream(generator, seed, first + n)[first:first + n]
    b, a = np.polyfit(z, y[key], 1)
    bg, ag = np.polyfit(z, gen, 1)
    nn = {"Fig 2C": 6, "Fig 2F": 6}.get(key[0], n)          # Fig 2F draws six values per column; five are dots
    upp = abs(float(dots[key][0]["unit_per_pt"]))
    max_da = max(max_da, abs(a - ag) / upp)
    max_db = max(max_db, abs(abs(b) - abs(bg)) / upp)
    tol = 5e-4 * upp
    round_at[key] = (decimals_needed(a, tol, key[0]), decimals_needed(abs(b) / (1 if key[0] == "Fig S2C" else math.sqrt(nn)), tol, key[0]))
    print(f"   {key[0]:13s} {key[1]:20s} {n:2d} {a:9.4f} {abs(b) / math.sqrt(nn):8.4f} {abs(b):8.4f} {ag:9.4f} {abs(bg) / math.sqrt(nn):8.4f}")
print(f"   largest difference between fitted and used constants, in points on the page: mean {max_da:.1e}, sd {max_db:.1e}")
both = [k for k, (m, s) in round_at.items() if m and s]
print(f"   mean and SEM (SD in Fig S2C) both round (1 decimal; 3 in Fig 5) within 0.0005 pt: {len(both)} of {len(round_at)} columns; "
      f"at 1 decimal: {sum(1 for k in both if max(round_at[k]) == 1)}, at 3 decimals: {sum(1 for k in both if max(round_at[k]) == 3)}")
print("   not round:", ", ".join(f"{k[0]} {k[1]}" + (" (mean)" if not round_at[k][0] else "") + (" (sem)" if not round_at[k][1] else "")
                               for k in round_at if k not in both))

# --------------------------------------------------------------------------------------------
print("\n3. Numbers printed next to the dots against (a) the constants used in generate.py and (b) the mean and SEM of the dots")
print(f"   {'panel':13s} {'column':20s} {'printed':>16s} {'used mean/sem':>16s} {'dots mean/sem':>16s}  source")
n_used = n_dots = n_total = 0
for r in printed:
    key = (r["figure"], r["column"])
    if key not in y:
        continue
    pm, ps = float(r["printed_mean"]), float(r["printed_spread"])
    v = y[key]
    dm, ds = v.mean(), v.std(ddof=1) / math.sqrt(len(v))
    if key in values:
        g = values[key]
        generator, seed, first = streams[key]
        z = stream(generator, seed, first + len(g))[first:first + len(g)]
        bg, ag = np.polyfit(z, g, 1)
        nn = 6 if key[0] in ("Fig 2C", "Fig 2F") else len(g)
        um, us = ag, abs(bg) / math.sqrt(nn)
        if key[0] == "Fig S2C":
            us = abs(bg)
    else:
        um = us = float("nan")
    ok_used = key in values and close(r["printed_mean"], um) and close(r["printed_spread"], us)
    ok_dots = close(r["printed_mean"], dm) and close(r["printed_spread"], ds)
    n_total += 1
    n_used += ok_used
    n_dots += ok_dots
    tag = "USED" if ok_used else ("DOTS" if ok_dots else "")
    print(f"   {key[0]:13s} {key[1]:20s} {pm:8.3f}/{ps:7.3f} {um:8.3f}/{us:7.3f} {dm:8.3f}/{ds:7.3f}  {tag:4s} {r['source']}")
print(f"   {n_total} printed pairs for columns with dots: {n_used} equal the constants used to draw the dots, "
      f"{n_dots} equal the sample mean and SEM of the dots (USED / DOTS in the right-hand column)")

# --------------------------------------------------------------------------------------------
print("\n4. Printed p-values against tests run on the dots")
n_wil = n_mwu = 0
rows = read("printed_p_values.csv")
for r in rows:
    fig, printed_p = r["figure"], float(r["printed_p"])
    if r["comparison"].startswith("Behavior") or r["comparison"] == "State 1 vs All State":
        cols = [c for (f, c) in y if f == fig]
        a, b = y[(fig, cols[0])], y[(fig, cols[1])]
        w, m = stats.wilcoxon(a, b).pvalue, stats.mannwhitneyu(a, b).pvalue
        n_wil += round(w, 3) == round(printed_p, 3)
        n_mwu += round(m, 3) == round(printed_p, 3)
        print(f"   {fig:13s} printed {printed_p:5.3f}  paired Wilcoxon {w:6.3f}  Mann-Whitney U {m:6.3f}")
n_cmp = sum(1 for r in rows if r["comparison"].startswith("Behavior") or r["comparison"] == "State 1 vs All State")
print(f"   {n_wil} of {n_cmp} printed p-values equal the paired Wilcoxon signed-rank p-value of the two columns of dots "
      f"(rounded to 3 decimals); {n_mwu} equal the Mann-Whitney U p-value (the test the captions name)")
a, b = y[("Fig S2C", "No Opto")], y[("Fig S2C", "Opto")]
print(f"   Fig S2C       printed 0.48   paired Wilcoxon {stats.wilcoxon(a, b).pvalue:.4f}  (Mann-Whitney U {stats.mannwhitneyu(a, b).pvalue:.3f})")
for r in rows:
    if r["figure"].startswith("Fig S3"):
        col = r["comparison"].split(" vs ")[0]
        v = y[(r["figure"], col)]
        print(f"   {r['figure']:13s} {col:9s} printed {float(r['printed_p']):5.3f}  Wilcoxon against 0 on the 12 dots {stats.wilcoxon(v).pvalue:6.3f}")
ppc = y[("Fig 3C", "PPC")]
print(f"   Fig 3C PPC    printed 4.1e-05 (N=8 datasets, one-sample Wilcoxon): smallest two-sided exact p for n=8 is "
      f"{2 / 2 ** 8:.4f}; Wilcoxon of the 8 dots against 50: {stats.wilcoxon(ppc - 50).pvalue:.4f}; one-sample t-test {stats.ttest_1samp(ppc, 50).pvalue:.1e}")
ac = y[("Fig 3C", "AC")]
print(f"   Fig 3C AC     printed 0.67; Wilcoxon of the 7 dots against 50: {stats.wilcoxon(ac - 50).pvalue:.3f}")

# --------------------------------------------------------------------------------------------
print("\n5. Sideways positions (plot jitter) of the dots that match a stream")
for key, (generator, seed, first, search) in {("Fig S2C", "No Opto"): ("legacy", 42, 0, 300), ("Fig S2C", "Opto"): ("legacy", 42, 0, 300),
                                              ("Fig S3A", "Trial t"): ("legacy", 42, 0, 300), ("Fig S3A", "Trial t+1"): ("legacy", 42, 0, 300),
                                              ("Fig S3B", "Trial t"): ("legacy", 42, 0, 300), ("Fig S3B", "Trial t+1"): ("legacy", 42, 0, 300),
                                              ("Fig S3C", "Trial t"): ("legacy", 42, 0, 300), ("Fig S3C", "Trial t+1"): ("legacy", 42, 0, 300),
                                              ("Fig 3C", "PPC"): ("legacy", 46, 0, 300)}.items():
    x = np.array([float(r["x_pt"]) for r in dots[key]])
    z = stream(generator, seed, search)
    best = max(range(search - len(x)), key=lambda o: abs(np.corrcoef(x, z[o:o + len(x)])[0, 1]))
    print(f"   {key[0]:8s} {key[1]:9s} x vs seed {seed} stream: best window starts at position {best}, "
          f"r = {np.corrcoef(x, z[best:best + len(x)])[0, 1]:.9f}")

# --------------------------------------------------------------------------------------------
print("\n6. Per-panel offset between the dots and the tick-mark calibration (replay.py, in points)")
import generate  # noqa: E402,F401
offs = {}
for key, gen in values.items():
    d = (y[key] - np.asarray(gen)) / np.array([float(r["unit_per_pt"]) for r in dots[key]])
    offs.setdefault(key[0], []).extend(d)
allm = [np.mean(v) for v in offs.values()]
alls = [np.std(v) for v in offs.values()]
print(f"   {len(offs)} panels: per-panel mean offset between -{max(abs(m) for m in allm):.1e} and +{max(abs(m) for m in allm):.1e} pt at most; "
      f"scatter within a panel at most {max(alls):.1e} pt")

# --------------------------------------------------------------------------------------------
print("\n7. Columns of dots that do not match: search of seeded normal streams")
cols = {k: y[k] for k in [("Fig 3C", "AC"), ("Fig 2G", "State 1"), ("Fig 2G", "State 2"), ("Fig 2G", "State 3"),
                          ("Fig 2H", "State 1"), ("Fig 2H", "State 2"), ("Fig 2H", "State 3")]}
best = {k: (0.0, None) for k in cols}
L = 300
for seed in range(0, 1001):
    for generator in ("legacy", "pcg64"):
        z = stream(generator, seed, L)
        for k, v in cols.items():
            n = len(v)
            w = np.lib.stride_tricks.sliding_window_view(z, n)
            wc = w - w.mean(1, keepdims=True)
            vc = v - v.mean()
            r = np.abs(wc @ vc) / np.sqrt((wc ** 2).sum(1) * (vc ** 2).sum())
            i = int(r.argmax())
            if r[i] > best[k][0]:
                best[k] = (float(r[i]), (generator, seed, i))
for k, (r, where) in best.items():
    print(f"   {k[0]} {k[1]:8s} n={len(cols[k])}: best |r| = {r:.5f} ({where[0]} seed {where[1]}, position {where[2]}); "
          f"a match would have |r| > 0.999999")
print("   (2 generators x 1,001 seeds x every start position in the first 300 draws)")

# --------------------------------------------------------------------------------------------
print("\n8. Earlier version (PMC11142168.1, posted May 2024), if sources/PMC11142168.1.pdf is present")
v1 = HERE / "sources" / "PMC11142168.1.pdf"
try:
    import fitz
    import extract_pdf_dots as ex
    if v1.exists():
        doc = fitz.open(str(v1))
        txt = " ".join(p.get_text() for p in doc)
        print(f"   {len(doc)} pages; text contains 'Control No-opto': {'Control No-opto' in txt}; "
              f"'functional coupling': {'functional coupling' in txt}; 'Figure 5': {'Figure 5' in txt}")
        columns = []
        for page in doc:
            for panel, mk in ex.families(page):
                xs = np.array([m[0] for m in mk])
                ys = np.array([m[1] for m in mk])
                order = np.argsort(xs)
                col = np.zeros(len(mk), dtype=int)
                for a_, b_ in zip(order[:-1], order[1:]):
                    col[b_] = col[a_] + (xs[b_] - xs[a_] > ex.COLUMN_GAP_PT)
                columns += [ys[col == k] for k in range(col.max() + 1) if (col == k).sum() >= 5 and np.ptp(ys[col == k]) > 0]
        hits = 0
        for seed in range(0, 501):
            for generator in ("legacy", "pcg64"):
                z = stream(generator, seed, 300)
                for v in columns:
                    w = np.lib.stride_tricks.sliding_window_view(z, len(v))
                    wc = w - w.mean(1, keepdims=True)
                    vc = v - v.mean()
                    hits += int((np.abs(wc @ vc) / np.sqrt((wc ** 2).sum(1) * (vc ** 2).sum()) > 1 - 1e-6).any())
        print(f"   {len(columns)} columns of 5 or more vector dots; streams matching to |r| > 0.999999 "
              f"(2 generators x 501 seeds x 300 positions): {hits}")
    else:
        print("   skipped: file not present")
except ImportError:
    print("   skipped: PyMuPDF not installed")
