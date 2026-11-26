"""Reproduce Section 9.6, Figure 6 and Tables S2-S5 from the Woerner et al. archive.
Usage:  python run_all.py <path to extracted dataset folder (contains 'Day 1', ...)> [output folder]
Requires Python 3 with pandas, NumPy, SciPy and Matplotlib. Default output: ./out next to this file."""
import sys, os, subprocess
HERE=os.path.dirname(os.path.abspath(__file__))
if len(sys.argv)<2: sys.exit(__doc__)
data=sys.argv[1]; out=sys.argv[2] if len(sys.argv)>2 else os.path.join(HERE,'out')
os.makedirs(out,exist_ok=True); base=os.path.join(out,'baselines.csv')
def run(script,*args):
    print('>>',script); subprocess.run([sys.executable,os.path.join(HERE,script),*args],check=True)
run('parse.py',data,base)
for s in ('fit.py','fit2.py','within.py','analyte.py','export.py','fig6.py'): run(s,base,out)
print('Done. Outputs in',out)
