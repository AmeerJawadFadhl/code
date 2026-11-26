import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Ellipse, FancyArrowPatch, Polygon

import os
OUT = os.path.dirname(os.path.abspath(__file__)) + os.sep
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.linewidth': 0.8,
                     'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})
k = 8.617333e-5
C_REV, C_REC, C_IRR, C_INS = '#3b7dd8', '#e39b2d', '#c8453b', '#7a7a7a'

def save(fig, name):
    fig.savefig(OUT + name + '.png'); fig.savefig(OUT + name + '.pdf'); plt.close(fig)

# ---------------- Figure 1: loci of drift ----------------
def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.set_xlim(-2, 102); ax.set_ylim(0, 66); ax.axis('off')
    ax.add_patch(Rectangle((5, 6), 90, 5, fc='#d9d9d9', ec='k', lw=0.6))          # heater layer
    for x in range(10, 92, 8):
        ax.add_patch(Rectangle((x, 7.2), 4, 2.6, fc='#b55', ec='none'))
    ax.text(50, 2.2, '(f) Back-side heater and film–substrate interface', ha='center', fontsize=8, color=C_INS)
    ax.add_patch(Rectangle((5, 11), 90, 9, fc='#efe9dc', ec='k', lw=0.6))         # substrate
    ax.text(93, 15.5, 'Al$_2$O$_3$ or MEMS membrane', ha='right', fontsize=8)
    for x in (14, 40, 66):                                                           # electrodes
        ax.add_patch(Rectangle((x, 20), 12, 2.2, fc='#d4af37', ec='k', lw=0.5))
    ax.text(20, 18.6, 'IDE (Au/Pt)', ha='center', fontsize=7)
    rng = np.random.default_rng(3)
    xs, ys = np.meshgrid(np.arange(9, 92, 6.2), np.arange(25.5, 42, 5.6))
    pts = [(x + rng.uniform(-0.8, 0.8) + (2.8 if j % 2 else 0), y) for j, row in enumerate(zip(xs, ys)) for x, y in zip(*row)]
    for (x, y) in pts:
        if x > 93: continue
        ax.add_patch(Circle((x, y), 2.9, fc='#fbe3c4', ec='#8a6d3b', lw=0.6))
        ax.add_patch(Circle((x, y), 1.7, fc='#f4b860', ec='none'))
    gx, gy = pts[3]
    ax.add_patch(Circle((gx, gy), 2.9, fc='none', ec='k', lw=1.4))
    # labels a-f
    lab = [
        ('a', (52.0, 31.1), (54, 57), 'Grain interior: bulk donors $N_D$', C_IRR, 'center'),
        ('b', (pts[10][0] + 2.2, pts[10][1] + 1.9), (99, 52), 'Depletion layer: $eV_s$, $w$', C_REV, 'right'),
        ('c', (pts[-4][0], pts[-4][1] + 2.9), (50, 47.5), 'Surface adsorbates: O$^-$, OH, carbonaceous', C_REC, 'left'),
        ('d', (pts[4][0] + 3.2, pts[4][1]), (2, 52), 'Neck / grain boundary', C_IRR, 'left'),
        ('e', (40.5, 22.2), (2, 57), 'Metal–oxide contact', C_IRR, 'left'),
    ]
    for letter, xy, xyt, txt, col, ha in lab:
        ax.annotate('', xy=xy, xytext=(xyt[0] + (6 if ha=='left' else (-6 if ha=='right' else 0)), xyt[1] - 0.3), arrowprops=dict(arrowstyle='-|>', lw=0.8, color=col, shrinkA=0, shrinkB=1))
        ax.text(xyt[0], xyt[1], f'({letter}) {txt}', ha=ha, va='bottom', fontsize=8, color=col)
    # legend
    for i, (c, t) in enumerate([(C_REV, 'Reversible'), (C_REC, 'Recoverable'), (C_IRR, 'Irreversible'), (C_INS, 'Instrumental / confounder')]):
        ax.add_patch(Rectangle((5 + 23 * i, 63), 2.4, 2.0, fc=c, ec='none'))
        ax.text(8.5 + 23 * i, 64, t, va='center', fontsize=8)
    ax.text(99, 44, 'porous SnO$_2$ film', ha='right', fontsize=7, style='italic')
    save(fig, 'Figure1_loci')

# ---------------- Figure 2: timescale-temperature map ----------------
def tau_A(T):  # anchored to tau_eq = 4e7 s at 673 K, E_D = 1.83 eV [10]
    return 4e7 * np.exp(1.83 / k * (1 / T - 1 / 673.0))
def tau_B(T, L):  # chemical diffusion, common fit of [36]: D = exp(-4) cm2/s exp(-1.1 eV/kT)
    return L ** 2 / (np.exp(-4.0) * 1e-4 * np.exp(-1.1 / (k * T)))
def tau_C(T, L):  # E_D = 2.7 eV, D0 = 0.0431 m2/s, as quoted in [72]
    return L ** 2 / (0.0431 * np.exp(-2.7 / (k * T)))

def fig2():
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    Tc = np.linspace(150, 600, 300); T = Tc + 273.15
    ax.set_xscale('log'); ax.set_xlim(1e-4, 1e10); ax.set_ylim(150, 600)
    ax.add_patch(Rectangle((1e1, 150), 1e3 - 1e1, 450, fc=C_REV, alpha=0.10, ec='none'))
    ax.text(1e2, 585, 'Adsorption\nequilibria', ha='center', va='top', fontsize=8, color=C_REV)
    ax.add_patch(Rectangle((1e3, 150), 1e5 - 1e3, 250, fc=C_REC, alpha=0.10, ec='none'))
    ax.text(1e4, 385, 'Persistent adsorbates\n(recovered at 400 °C [13])', ha='center', va='top', fontsize=7.5, color='#9a5f00')
    Dt = np.exp(-4.0) * 1e-4 * np.exp(-1.1 / (k * T))   # m2/s, chemical diffusion, common fit of [36]
    for r, ls, lab in ((25e-9, '-', 'r = 25 nm'), (0.5e-6, '--', 'r = 0.5 µm')):
        ax.plot(r ** 2 / (np.pi ** 2 * Dt), Tc, color=C_REV, lw=1.4, ls=ls,
                label=f'Diffusion-limited lower bound, D̃ of [36] (extrapolated), {lab}')
        ax.plot(r ** 2 / (np.pi ** 2 * 0.0431 * np.exp(-2.7 / (k * T))), Tc, color=C_IRR, lw=0.9, ls=ls, alpha=0.7,
                label=f'Tracer-type parameters quoted in [72], {lab} (comparison only)')
    ax.plot([4e7], [400], marker='*', ms=10, alpha=0.85, color='k', zorder=5, label='τ$_{eq}$ ≈ 4×10⁷ s at 673 K estimated in [10]')
    ax.plot([8.64e4], [400], marker='s', ms=6, color='#6a3d9a', zorder=5)
    ax.annotate('12→22 nm in 24 h,\n400 °C anneal [21]', xy=(8.64e4, 400), xytext=(1.5e3, 455), fontsize=7.5, color='#6a3d9a',
                arrowprops=dict(arrowstyle='-|>', lw=0.7, color='#6a3d9a'))
    obs = [(400, 350 * 86400, '[10] ~350 d', 'left'), (450, 51 * 86400, '[93] 51 d', 'left'), (350, 51 * 86400, '[93] 51 d', 'left'),
           (400, 90 * 86400, '[50] ~90 d', 'right'), (330, 8 * 365 * 86400, '[61] 2009–2017', 'left')]
    for Tobs, t, lab, ha in obs:
        ax.plot([t], [Tobs], marker='D', ms=5, mfc='white', mec='#333', zorder=6)
        ax.text(t * (1.6 if ha == 'left' else 0.6), Tobs + (10 if lab.startswith('[50]') else (-14 if lab.startswith('[10]') else 0)), lab, va='center', ha=ha, fontsize=7, color='#333')
    for s_, lab in ((1e-3, '1 ms'), (1, '1 s'), (3600, '1 h'), (86400, '1 d'), (3.156e7, '1 yr'), (3.156e9, '100 yr')):
        ax.axvline(s_, color='#bbb', lw=0.5, zorder=0); ax.text(s_, 602, lab, ha='center', va='bottom', fontsize=7, color='#666')
    ax.set_xlabel('Time (s)'); ax.set_ylabel('Operating temperature (°C)')
    ax.legend(loc='upper center', fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, -0.13), ncol=1)
    save(fig, 'Figure2_timescale_map')

# ---------------- Figure 3: diagnostic sequence ----------------
def fig3():
    fig, ax = plt.subplots(figsize=(7.0, 7.6))
    ax.set_xlim(0, 101); ax.set_ylim(0, 112); ax.axis('off')
    steps = [
        ('1  Exclude instrumental drift', 'Heater R and film T; two- vs four-probe R', 'Instrumental drift\n(heater, contact, T)', C_INS),
        ('2  Test recovery (anneal is not neutral)', 'Inert-gas and O$_2$ anneals above $T_{op}$; follow kinetics after', 'Recoverable: adsorbates or\nhydroxylation', C_REC),
        ('3  Test humidity dependence', 'Matched sensors, dry vs humid air', 'Cumulative hydroxylation', C_REC),
        ('4  T and pO$_2$ dependence of drift', '≥ 3 T on matched sensors; $R_0$–pO$_2$ exponent', 'Candidate process by $E_a$\nand regime (Fig. 5a)', C_IRR),
        ('5  Resolve the element', 'Impedance before, during, after aging', 'Bulk, grain boundary\nor electrode', C_IRR),
        ('6  Characterize post mortem', 'XRD/TEM/BET; XPS/Raman; Hall or EPR', 'Coarsening, surface species\nor $N_D$ change', C_IRR),
        ('7  Test history dependence', 'Different preparation T and cooling rate', 'Quenched-in donors\n(bulk equilibration)', C_IRR),
    ]
    y0, dy, bw, bh = 104, 14.5, 59, 10
    for i, (t, sub, out, col) in enumerate(steps):
        y = y0 - i * dy
        ax.add_patch(FancyBboxPatch((4, y - bh), bw, bh, boxstyle='round,pad=0.3,rounding_size=1.5', fc='white', ec='k', lw=0.9))
        ax.text(6, y - 3.2, t, fontsize=8.6, fontweight='bold', va='center')
        ax.text(6, y - 7.3, sub, fontsize=7.6, va='center', color='#333')
        ax.add_patch(FancyBboxPatch((73, y - bh + 1), 26, bh - 2, boxstyle='round,pad=0.3,rounding_size=1.5', fc=col, alpha=0.16, ec=col, lw=1.0))
        ax.text(86, y - bh / 2, out, fontsize=7.4, ha='center', va='center')
        ax.annotate('', xy=(72.6, y - bh / 2), xytext=(63.4, y - bh / 2), arrowprops=dict(arrowstyle='-|>', lw=0.9, color=col))
        ax.text(68, y - bh / 2 + 1.3, 'share', fontsize=7, ha='center', color='#555')
        if i < len(steps) - 1:
            ax.annotate('', xy=(30, y - dy + 0.4), xytext=(30, y - bh - 0.4), arrowprops=dict(arrowstyle='-|>', lw=0.9))
            ax.text(31.5, y - bh - 2.3, 'next test (in parallel where possible)', fontsize=6.8, color='#555')
    ax.text(50, 110.5, 'Tests ordered by cost; results are read together, not as strict exclusions', ha='center', fontsize=9.5, fontweight='bold')
    ax.text(4, 1.5, 'Drift often combines mechanisms: each test assigns a share, not a single cause. A mechanism is assigned only when\nthe activation energy, the resolved element, the post-mortem evidence and the history test agree.', fontsize=7.3, color='#333')
    save(fig, 'Figure3_diagnostic_sequence')

# ---------------- Figure 4: band diagrams ----------------
def band(ax, ND, Nt, col, ls, label):
    w = Nt / ND; Vs = Nt ** 2 / ND            # Schottky: w = Nt/ND, eVs ∝ Nt²/ND (arbitrary units)
    off = np.log(1.0 / ND) * 0.25             # E_C − E_F in the bulk rises as N_D falls (schematic)
    x = np.linspace(0, 4, 400)
    Ec = off + np.where(x < w, Vs * (1 - x / w) ** 2, 0) + 1.0
    ax.plot(x, Ec, color=col, ls=ls, lw=1.6, label=label)
    return w, Vs, off

def fig4():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
    for ax, title in zip(axs, ['(a) Bulk donor equilibration', '(b) Cumulative change of surface charge']):
        ax.axhline(0.85, color='k', lw=0.8, ls=':'); ax.text(3.95, 0.72, '$E_F$', ha='right', fontsize=8)
        ax.set_xlim(0, 4); ax.set_ylim(0.6, 3.6); ax.set_title(title, fontsize=9)
        ax.set_xlabel('Distance from grain surface (arb. units)'); ax.set_xticks([]); ax.set_yticks([])
        ax.axvline(0, color='k', lw=1.2)
    axs[0].set_ylabel('Electron energy (arb. units)')
    w1, V1, _ = band(axs[0], 1.0, 1.0, C_REV, '-', 'Before: $N_D$')
    w2, V2, _ = band(axs[0], 0.5, 1.0, C_IRR, '--', 'After: $N_D$/2, same trapped charge')
    axs[0].annotate('', xy=(w2, 1.25), xytext=(w1, 1.25), arrowprops=dict(arrowstyle='-|>', lw=0.8))
    axs[0].text((w1 + w2) / 2, 1.38, 'w widens', ha='center', fontsize=7.5)
    axs[0].text(0.08, 1.0 + V2 + 0.25, '$eV_s$ rises', fontsize=7.5, color=C_IRR)
    band(axs[1], 1.0, 1.0, C_REV, '-', 'Before')
    band(axs[1], 1.0, 1.25, C_REC, '--', 'After: more trapped charge, same $N_D$')
    band(axs[1], 1.0, 0.75, C_REC, ':', 'After: less trapped charge, same $N_D$')
    for ax in axs: ax.legend(fontsize=6.8, loc='upper right', frameon=False)
    fig.text(0.5, -0.06, 'Schottky approximation, schematic: w = $N_t/N_D$ and $eV_s$ ∝ $N_t^2/N_D$ for trapped surface charge $N_t$. '
             'Both routes can raise or lower the barrier,\nso the DC baseline alone cannot tell them apart.', ha='center', fontsize=7.3)
    save(fig, 'Figure4_band_diagrams')

# ---------------- Figure 5: original analysis ----------------
def fig5():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={'width_ratios': [1, 1.15]})
    ax = axs[0]
    Ea = np.linspace(0.1, 4.5, 200)
    f = lambda E, a, b: np.exp(E / k * (1 / (a + 273.15) - 1 / (b + 273.15)))
    ax.semilogy(Ea, f(Ea, 350, 450), color='k', lw=1.2)
    marks = [(0.29, 'Q, grain growth [20]'), (0.5, 'storage, binder [49]'), (0.9, 'chem. diffusion [12]'),
             (1.0, 'PtSi heater [60]'), (1.83, '$E_D$ [10]'), (2.2, 'Pt heater [60]'), (2.7, '$E_D$ [72]'), (4.3, 'Si:B heater [60]')]
    offs = {0.29: (0.3, 0.55), 0.5: (0.55, 0.85), 0.9: (-0.85, 3.0), 1.0: (0.65, 0.75), 1.83: (-1.55, 2.2), 2.2: (0.2, 0.45), 2.7: (-1.35, 2.6), 4.3: (-1.2, 0.35)}
    for E, lab in marks:
        v = f(E, 350, 450); dx, fy = offs[E]
        c = C_IRR if ('$E_D$' in lab or 'chem' in lab) else '#555'
        ax.plot(E, v, 'o', ms=4, color=c)
        ax.annotate(lab, xy=(E, v), xytext=(E + dx, v * fy), fontsize=6.6, color=c,
                    arrowprops=dict(arrowstyle='-', lw=0.5, color='#999'))
    ax.set_xlabel('Apparent activation energy $E_a$ (eV)'); ax.set_ylabel('Drift-rate ratio, 450 °C / 350 °C')
    ax.set_title('(a) Discriminating power of step 4', fontsize=9); ax.set_xlim(0, 4.8); ax.set_ylim(1, 3e5)
    ax = axs[1]
    rows = [('[51] Sb:SnO$_2$ + Ag, 397 °C', 0.0329, 0.0768, C_IRR), ('[50] Sb:SnO$_2$ films, 400 °C', 0.0088, 0.0210, C_IRR),
            ('[93] SnO$_2$ RGTO, 450 °C', 0.0186, 0.0199, C_IRR), ('[93] SnO$_2$ nanowires, 350 °C', 0.0111, 0.0141, C_IRR),
            ('[93] CuO nanowires, 350 °C', 0.0044, 0.0051, '#6a3d9a'), ('[34] Ta/Pt heater R, 500 °C', 0.00095, 0.00102, C_INS)]
    for i, (lab, lo, hi, c) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([lo * 100, hi * 100], [y, y], color=c, lw=5, solid_capstyle='butt', alpha=0.8)
        ax.plot([np.sqrt(lo * hi) * 100], [y], '|', color='k', ms=8)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=7)
    ax.set_xscale('log'); ax.set_xlim(0.05, 15)
    ax.set_xlabel('Mean log-rate of resistance change, ln(R$_{end}$/R$_0$)/Δt (% per day)')
    ax.set_title('(b) Reported baseline changes, normalized', fontsize=9)
    ax.grid(axis='x', color='#ddd', lw=0.5)
    fig.tight_layout()
    save(fig, 'Figure5_original_analysis')

for f in (fig1, fig2, fig3, fig4, fig5):
    f()
print('ok')
