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
