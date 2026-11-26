"""Section 9.7: split the clean-air baseline change (calibration 2 - calibration 1)
into a part linear in 1000/T_set and a constant part, per pixel type.
Input: ar_fit.npz (from ar_fit.py). Output: TableS7_arrhenius.csv.
Caveats: set (not film) temperature; cyclic, non-steady heating; dataset log-conductance
units; qualitative use only (no activation energy is derived)."""
import sys, os, csv
import numpy as np
src = sys.argv[1] if len(sys.argv) > 1 else 'ar_fit.npz'
out = sys.argv[2] if len(sys.argv) > 2 else 'TableS7_arrhenius.csv'
d = np.load(src, allow_pickle=True)
B1, B2, names = d['B1'], d['B2'], d['names']
da = B2[:, :12, 0] - B1[:, :12, 0]          # intercept 'a', 12 low steps
T = 373.15 + 25 * np.arange(12); x = 1000 / T
pt = np.array([int(str(n)[-1]) for n in names])
rows = []
for p in range(4):
    m = np.median(da[pt == p], axis=0)
    s, c = np.polyfit(x, m, 1); r2 = np.corrcoef(x, m)[0, 1] ** 2
    per = np.array([np.polyfit(x, da[i], 1)[0] for i in np.where(pt == p)[0]])
    rows.append([p, round(c), round(s), round(r2, 2), round(per.min()), round(per.max()),
                 round(m.min()), round(m.max())])
with open(out, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['pixel', 'constant', 'slope_per_1000_over_K', 'R2_median_curve',
                'slope_min_device', 'slope_max_device', 'delta_min', 'delta_max'])
    w.writerows(rows)
for r in rows: print(r)
