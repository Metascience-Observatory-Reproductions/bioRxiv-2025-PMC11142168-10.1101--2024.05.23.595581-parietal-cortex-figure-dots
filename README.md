# Reproducing data in "Parietal cortex is causally required for state-dependent decisions" with a random number generator

**Summary**

- 413 dots in 25 dot-plot panels (Figs 2C, 2F, 3C, 5B-E, S2C, S3A-C, S9A-C, S11A-D) equal seeded NumPy normal draws: 51 columns, each `np.random.normal(mean, sem * sqrt(n), n)`, to within 0.0005 pt on the page.
- Seeds 42, 43, 46, 47, 48, 52, 53, 57, 58 (`np.random.seed`) and `default_rng(42)`. In 49 of 51 columns the mean and SEM are round numbers; several equal numbers printed in the paper.
- The paper presents the dots as per-session or per-dataset results ("n=7 recording sessions for AC and 8 for PPC") and does not say they were simulated.
- The 18 p-values printed in Figs 5, S9 and S11 equal the paired Wilcoxon p-value of the dots.

## Paper

Akhil C. Bandi, John P. McCann, Rachel M. Carpenter, Mason J. Lower, Jordyn N. Long, Caroline A. Runyan. "Parietal cortex is causally required for state-dependent decisions". bioRxiv preprint, 2025 (version 2). DOI: [10.1101/2024.05.23.595581](https://doi.org/10.1101/2024.05.23.595581). Europe PMC: [PMC11142168](https://europepmc.org/article/PMC/PMC11142168).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

One dot per recording session, dataset or mouse. `extract_pdf_dots.py` reads the dots' centres from the PDF into `PMC11142168-figure-dots.csv` (points, and the y-axis value from the tick marks). The paper says:

- Fig 3 caption (C): "n=7 recording sessions for AC and 8 for PPC; AC mean = 53.48 ± 4.73, p= 0.67; PPC-mean = 76.14 ± 9.13".
- Results (Figure S2): "Control No-opto mean = 71.6±9.3%; Control Opto mean = 73.2±8.1%; p = 0.48, Wilcoxon signed-rank test; N=3 mice, 15 total sessions".
- Data and code availability: "Analysis code is deposited and publicly available at: https://github.com/acbandi213/Bandi---Runyan-2024.git".
- No simulated or generated values are mentioned in the Methods, captions or availability statement; the one random step described is "This train and test procedure was repeated ten times, with random subsamples of the data included in train and test segments."

## Finding

The complete program (also `generate.py`):

```python
import numpy as np

# values[(panel, column)]: the values of one column of dots, in drawing order.
# Every column is normal(mean, sem * sqrt(n), n); the seed is set once per figure.
values = {}


def legacy(seed, panel, columns, n, shown=None):
    np.random.seed(seed)
    for k, (label, mean, sem) in enumerate(columns):
        x = np.random.normal(mean, sem * np.sqrt(n), n)
        values[(panel, label)] = x if shown is None else x[shown[k]]


# Fig 2C and 2F: six values per state (2F draws dots 0-4, 1-5 and 0-4 of them)
states = ["State 1", "State 2", "State 3"]
legacy(46, "Fig 2C", zip(states, [88.0, 58.0, 56.0], [1.2, 3.2, 2.8]), 6)
legacy(46, "Fig 2F", zip(states, [57.0, 21.0, 22.0], [9.5, 4.0, 3.0]), 6, [slice(0, 5), slice(1, 6), slice(0, 5)])

# Fig 3C, PPC column (the mean 74.1609 is a fitted value)
legacy(46, "Fig 3C", [("PPC", 74.1609, 3.9)], 8)

# Fig 5B-E: one seed per column (7 datasets for AC, 8 for PPC)
for panel, n, seeds, means, sems in (("Fig 5B", 7, (42, 47), (0.093, 0.095), (0.009, 0.011)),
                                     ("Fig 5C", 7, (43, 48), (0.091, 0.087), (0.004, 0.006)),
                                     ("Fig 5D", 8, (52, 57), (0.089, 0.122), (0.007, 0.004)),
                                     ("Fig 5E", 8, (53, 58), (0.112, 0.118), (0.007, 0.003))):
    for label, seed, mean, sem in zip(("Behavior only", "Behavior + coupling"), seeds, means, sems):
        legacy(seed, panel, [(label, mean, sem)], n)

# Fig S2C: 15 sessions; the second argument is the SD (the Opto mean 73.3291 is a fitted value)
np.random.seed(42)
values[("Fig S2C", "No Opto")] = np.random.normal(71.6, 9.3, 15)
values[("Fig S2C", "Opto")] = np.random.normal(73.3291, 8.2, 15)

# Fig S3A-C: twelve values per column, six columns in panel order
np.random.seed(42)
for panel, label, mean, sem in (("Fig S3A", "Trial t", -1.1, 0.3), ("Fig S3A", "Trial t+1", -0.2, 0.8),
                                ("Fig S3B", "Trial t", -18.6, 3.7), ("Fig S3B", "Trial t+1", -1.2, 1.1),
                                ("Fig S3C", "Trial t", 0.1, 0.5), ("Fig S3C", "Trial t+1", -9.8, 3.9)):
    values[(panel, label)] = np.random.normal(mean, sem * np.sqrt(12), 12)

# Fig S9 and S11: default_rng(42), AC then PPC, "State 1" for every panel, then "All State".
# (mean, sem) in that order; 7 datasets for AC, 8 for PPC
S9 = [(36.4, 7.2), (8.3, 1.8), (6.9, 1.6), (34.2, 6.8), (8.1, 2.2), (7.2, 2.3),
      (14.3, 1.4), (11.6, 0.8), (9.9, 0.6), (24.2, 1.8), (12.6, 1.4), (13.6, 1.9)]
S11 = [(34.4, 4.2), (6.8, 1.4), (7.3, 1.4), (6.8, 0.9), (35.2, 3.8), (8.2, 2.0), (7.9, 1.6), (7.6, 1.3),
       (11.8, 1.1), (13.6, 1.1), (10.4, 0.4), (18.4, 2.1), (19.7, 1.4), (14.3, 1.8), (13.6, 1.9), (9.2, 1.3)]
for name, letters, params in (("S9", "ABC", S9), ("S11", "ABCD", S11)):
    rng = np.random.default_rng(42)
    k = 0
    for area, n in (("AC", 7), ("PPC", 8)):
        for state in ("State 1", "All State"):
            for letter in letters:
                mean, sem = params[k]
                values[(f"Fig {name}{letter} {area}", state)] = rng.normal(mean, sem * np.sqrt(n), n)
                k += 1
```

- **Distribution.** Each column is `mean + sem * sqrt(n) * z` with n the values drawn; in Fig S2C the second argument is the SD.
- **Streams.** One seed per figure, columns drawn one after another (positions in `compare.csv`): S2C 0-29, S3 0-71, S9 0-89 and S11 0-119 (`default_rng(42)`), 2C/2F and 3C seed 46, Fig 5 one seed per column.
- **Constants.** Fig 3C PPC mean 74.1609 and Fig S2C Opto mean 73.3291 are fitted, not round; the others are as shown. No derived columns. The paper does not say these values were simulated.

`python replay.py` prints `413 of 413 plotted dots reproduced within 0.0005 pt (51 columns, 25 panels; largest difference 3.3e-04 pt)`.

## Published vs generated values

First dot of the first two columns of 15 of the 25 panels, in y-axis units; the last digit can differ by the small per-panel offset (check 6). All 413 dots are in `compare.csv`.

<table>
<tr><th rowspan="2">Panel</th><th rowspan="2">Generator, seed</th><th rowspan="2">Stream positions</th><th colspan="2">1st column, 1st dot</th><th colspan="2">2nd column, 1st dot</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>Fig 2C</td><td>seed 46</td><td>0-5 / 6-11 / 12-17</td><td>89.72</td><td>89.72</td><td>57.43</td><td>57.43</td></tr>
<tr><td>Fig 2F</td><td>seed 46</td><td>0-4 / 7-11 / 12-16</td><td>70.61</td><td>70.61</td><td>15.46</td><td>15.46</td></tr>
<tr><td>Fig 3C (PPC)</td><td>seed 46</td><td>0-7</td><td>80.61</td><td>80.61</td><td></td><td></td></tr>
<tr><td>Fig 5B (Behavior only / Behavior + coupling)</td><td>seed 42, 47</td><td>0-6 / 0-6</td><td>0.1048</td><td>0.1048</td><td>0.07032</td><td>0.07032</td></tr>
<tr><td>Fig 5C (Behavior only / Behavior + coupling)</td><td>seed 43, 48</td><td>0-6 / 0-6</td><td>0.09372</td><td>0.09372</td><td>0.07123</td><td>0.07123</td></tr>
<tr><td>Fig 5D (Behavior only / Behavior + coupling)</td><td>seed 52, 57</td><td>0-7 / 0-7</td><td>0.09929</td><td>0.09929</td><td>0.1205</td><td>0.1205</td></tr>
<tr><td>Fig 5E (Behavior only / Behavior + coupling)</td><td>seed 53, 58</td><td>0-7 / 0-7</td><td>0.1161</td><td>0.1161</td><td>0.1116</td><td>0.1115</td></tr>
<tr><td>Fig S2C (No Opto / Opto)</td><td>seed 42</td><td>0-14 / 15-29</td><td>76.22</td><td>76.22</td><td>68.72</td><td>68.72</td></tr>
<tr><td>Fig S3A (Trial t / Trial t+1)</td><td>seed 42</td><td>0-11 / 12-23</td><td>-0.5836</td><td>-0.5838</td><td>0.4707</td><td>0.4705</td></tr>
<tr><td>Fig S3B (Trial t / Trial t+1)</td><td>seed 42</td><td>24-35 / 36-47</td><td>-25.58</td><td>-25.58</td><td>-0.4039</td><td>-0.4041</td></tr>
<tr><td>Fig S3C (Trial t / Trial t+1)</td><td>seed 42</td><td>48-59 / 60-71</td><td>0.6954</td><td>0.6952</td><td>-16.27</td><td>-16.27</td></tr>
<tr><td>Fig S9A AC (State 1 / All State)</td><td>default_rng 42</td><td>0-6 / 21-27</td><td>42.2</td><td>42.2</td><td>21.95</td><td>21.95</td></tr>
<tr><td>Fig S9A PPC (State 1 / All State)</td><td>default_rng 42</td><td>42-49 / 66-73</td><td>11.66</td><td>11.66</td><td>22.42</td><td>22.42</td></tr>
<tr><td>Fig S11A AC (State 1 / All State)</td><td>default_rng 42</td><td>0-6 / 28-34</td><td>37.79</td><td>37.79</td><td>39.35</td><td>39.35</td></tr>
<tr><td>Fig S11A PPC (State 1 / All State)</td><td>default_rng 42</td><td>56-63 / 88-95</td><td>10.94</td><td>10.94</td><td>21.6</td><td>21.6</td></tr>
</table>

## Figure overlays

Red ring: a published dot that the generator reproduces. Black `+`: the generated value, at the dot's own sideways position. Grey ring: a dot read from the figure that is not reproduced (`python make_overlays.py`).

![Figure 2: 33 of 63 points reproduced](overlays/figure_2_overlay.png)
Figure 2 of Bandi et al. 2025 (CC BY-NC-ND 4.0), with markers added.

![Figure 3: 8 of 15 points reproduced](overlays/figure_3_overlay.png)
Figure 3 of Bandi et al. 2025 (CC BY-NC-ND 4.0), with markers added.

![Figure 5: 60 of 60 points reproduced](overlays/figure_5_overlay.png)
Figure 5 of Bandi et al. 2025 (CC BY-NC-ND 4.0), with markers added.

![Figure S2: 30 of 30 points reproduced](overlays/figure_S2_overlay.png)
Figure S2 of Bandi et al. 2025 (CC BY-NC-ND 4.0), with markers added.

![Figure S3: 72 of 72 points reproduced](overlays/figure_S3_overlay.png)
Figure S3 of Bandi et al. 2025 (CC BY-NC-ND 4.0), with markers added.

![Figure S9: 90 of 90 points reproduced](overlays/figure_S9_overlay.png)
Figure S9 of Bandi et al. 2025 (CC BY-NC-ND 4.0), with markers added.

![Figure S11: 120 of 120 points reproduced](overlays/figure_S11_overlay.png)
Figure S11 of Bandi et al. 2025 (CC BY-NC-ND 4.0), with markers added.

![Figure S3, panel A, trial t, close-up](overlays/figure_S3_zoom_s3a_trial_t.png)
Close-up of Figure S3 of Bandi et al. 2025 (CC BY-NC-ND 4.0), with markers added.

![Figure S9, panel C, PPC, state 1, close-up](overlays/figure_S9_zoom_s9c_ppc_state_1.png)
Close-up of Figure S9 of Bandi et al. 2025 (CC BY-NC-ND 4.0), with markers added.

![Figure S11, panel D, AC, state 1, close-up](overlays/figure_S11_zoom_s11d_ac_state_1.png)
Close-up of Figure S11 of Bandi et al. 2025 (CC BY-NC-ND 4.0), with markers added.

## Supporting observations

From `python checks.py`:

1. **Round constants.** 49 of 51 columns have a round mean and SEM (41 at 1 decimal, 8 at 3 decimals; check 2), e.g. Fig S9A AC state 1: 36.4, 7.2.
2. **Printed numbers equal the constants:** all 8 Fig 5 columns (e.g. 0.089 ± 0.007), 4 of 6 Fig S3 columns, Fig 2C state 1 (88.0 ± 1.2), Fig S2C No Opto (71.6 ± 9.3). The dots' own means differ (Fig 5B: 0.1054 against 0.093) (check 3).
3. **Printed p-values.** The 18 in Figs 5, S9 and S11 equal the paired Wilcoxon signed-rank p-value of the two columns; none equals the Mann-Whitney U value the captions name. Fig S2C: 0.4887 against printed 0.48 (check 4).
4. **S9 and S11 labels** (read from the figures): the 28 printed means ± SEM are the dots' own, not the constants (30.50 ± 8.03 against 36.4 and 7.2) (check 3).
5. **Fig 3C PPC.** The dots' mean, 76.141, rounds to the printed 76.14; the printed "± 9.13" is neither their SEM (2.73) nor SD (7.73). A Wilcoxon p = 4.1 × 10 −5 is impossible for 8 values (smallest 0.0078) (check 4).
6. **Sideways positions** of the dots in Figs S2C, S3 and 3C are draws from the same seeds at later positions (S2C 81-95, S3 72-143, 3C 37-44; check 5).
7. **Number of dots.** Fig S3 has 12 per column, its caption "n=2 mice (10 total sessions)"; Fig 2C has 6 per state, its caption n=5 mice (check 1).
8. **Earlier version** (v1, May 2024): no Figure 5 or control-inactivation text; none of its 40 columns of vector dots matches a stream (check 8).

## Not explained

- Fig 3C AC (7 dots), Fig 2G and 2H (15 each): no stream matched (check 7: 2 generators, 1,001 seeds, 300 positions); 2H may be derived.
- Fig 2F: one of six draws per state is not drawn (5, 6, 17).
- Non-round intercepts (Fig 3C PPC, S2C Opto); printed Fig 3C "± 9.13".
- Printed numbers unlike the constants: Fig 2C states 2-3 SEM (6.2, 2.2; constants 3.2, 2.8), Fig 2F, Fig S3A trial t SEM, S3C trial t mean, Fig S2C Opto (73.2 ± 8.1 in the text).
- Fig S3 p-values (Wilcoxon against 0 on the dots: 0.001 to 0.470); the cause of the per-panel offsets (up to 0.00027 pt).

## Open checks

- Read the authors' deposited code for `np.random.seed`; ask for the per-session values.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure-marker screen, 2026-11-18); the screen flagged 17 blocks (141 dots), the rest follows the same streams.
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents as data or results exactly from a standard random-number generator with a well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used that language), so you do not need to trust any detection tool: run them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every cell it reports as reproduced equals the published value, and any published cell that does not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's output. It does not show how they got there. There can be innocent explanations, such as a placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed anonymisation. The sections above state what the paper says about the values and what is still unexplained.

## Technical notes

- Successive `np.random.normal` calls after one `np.random.seed(s)` continue one stream; position k is the k-th standard normal draw (from 0).
- The published value is the dot centre in the PDF (read as 32-bit values) converted with the tick marks; tick values are entered by hand in `extract_pdf_dots.py` because labels are outlines. The kit's "0 of 141" counts at a rounding step of about 1e-8 on page coordinates; the tolerance here is 0.0005 pt.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf [page 21], y 'p21-fam0' | `np.random.seed(46)`, then `121.55488172440617 + -20.48046353725413 * np.random.standard_normal(8)` | — | 0–7 | 0 of 7 |
| F2B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf [page 23], y 'p23-fam2' | `np.random.seed(52)`, then `354.0349677702362 + -8.163084049967342 * np.random.standard_normal(8)` | — | 0–7 | 0 of 7 |
| F3B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf [page 23], y 'p23-fam5' | `np.random.seed(53)`, then `344.5521333386624 + -8.163107379467595 * np.random.standard_normal(8)` | — | 0–7 | 0 of 6 |
| F4B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf [page 23], y 'p23-fam2' | `np.random.seed(57)`, then `340.42913646691323 + -4.664614828148639 * np.random.standard_normal(8)` | — | 0–7 | 0 of 6 |
| F5B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf [page 25], y 'p25-fam1' | `np.random.seed(42)`, then `351.6542598569372 + -14.907014742591992 * np.random.standard_normal(15)` | — | 0–14 | 0 of 14 |
| F5B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf [page 25], y 'p25-fam3' | `np.random.seed(42)`, then `348.88269206381085 + -13.143801810471178 * np.random.standard_normal(30)` | — | 15–29 | 0 of 13 |
| F6B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf [page 26], y 'p26-fam0' | `np.random.seed(42)`, then `364.2889481311636 + -3.3862343379123665 * np.random.standard_normal(24)` | — | 12–23 | 0 of 12 |
| F6B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf [page 26], y 'p26-fam3' | `np.random.seed(42)`, then `386.7720075589397 + -15.66137733070979 * np.random.standard_normal(36)` | — | 24–35 | 0 of 10 |
| F6B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf [page 26], y 'p26-fam3' | `np.random.seed(42)`, then `365.5108353039291 + -4.656076885979029 * np.random.standard_normal(48)` | — | 36–47 | 0 of 10 |
| F6B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf [page 26], y 'p26-fam5' | `np.random.seed(42)`, then `363.9223441172618 + -2.1164076389410704 * np.random.standard_normal(60)` | — | 48–59 | 0 of 11 |
| F6B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf [page 26], y 'p26-fam5' | `np.random.seed(42)`, then `376.0192283439605 + -16.507943128108554 * np.random.standard_normal(72)` | — | 60–71 | 0 of 11 |
| F7B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf [page 32], y 'p32-fam14' | `rng = np.random.default_rng(42)`, then `405.46912375643865 + -8.805508187576898 * rng.standard_normal(74)` | — | 66–73 | 0 of 7 |
| F7B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf [page 32], y 'p32-fam14' | `rng = np.random.default_rng(42)`, then `422.5917707869778 + -6.848708759921271 * rng.standard_normal(50)` | — | 42–49 | 0 of 7 |
| F8B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf [page 34], y 'p34-fam36' | `rng = np.random.default_rng(42)`, then `424.0757993638318 + -8.805483820626998 * rng.standard_normal(104)` | — | 96–103 | 0 of 6 |
| F8B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf [page 34], y 'p34-fam38' | `rng = np.random.default_rng(42)`, then `425.2865103334509 + -9.294702233223983 * rng.standard_normal(112)` | — | 104–111 | 0 of 7 |
| F8B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf [page 34], y 'p34-fam40' | `rng = np.random.default_rng(42)`, then `432.8965568999029 + -6.359486471254024 * rng.standard_normal(120)` | — | 112–119 | 0 of 7 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `generate.py`, `replay.py`, `checks.py` | the program, the comparison (writes `compare.csv`), the observations |
| `extract_pdf_dots.py` | reads the dots from the PDF |
| `make_overlays.py`, `overlays/` | the figure overlays above (PyMuPDF, matplotlib; reads `compare.csv`, `PMC11142168-figure-dots.csv` and `sources/10.1101--2024.05.23.595581.pdf`) |
| `PMC11142168-figure-dots.csv` | 450 dots read from the PDF (413 compared, 37 not matched) |
| `printed_summaries.csv`, `printed_p_values.csv` | numbers printed in captions, text and figures |
| `compare.csv` | published, generated, diff for each of the 413 dots |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
# optional: re-read the dots
mkdir -p sources && curl -o sources/10.1101--2024.05.23.595581.pdf https://pmc-oa-opendata.s3.amazonaws.com/PMC11142168.2/PMC11142168.2.pdf
pip install pymupdf && python extract_pdf_dots.py
python make_overlays.py   # optional: redraws overlays/ (needs the same PDF)
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Acknowledgements). "This work was supported by the NIH Predoctoral Training Grant in Basic Neuroscience T32NS126122–02, Pew Biomedical Scholars Program, the Searle Scholars Program, the Klingenstein-Simons Fellowship Award in Neuroscience, and NIH grants NIMH DP2MH122404 and NINDS R01NS121913."
