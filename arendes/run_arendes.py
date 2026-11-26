"""Reproduce Section 9.7, Figure 7 and Table S6 from the Arendes et al. calibration files.
Usage: python run_arendes.py <Zenodo_First_Calibration.mat> <Zenodo_Second_Calibration.mat> [output folder]"""
import sys, os, subprocess
HERE=os.path.dirname(os.path.abspath(__file__))
if len(sys.argv)<3: sys.exit(__doc__)
out=sys.argv[3] if len(sys.argv)>3 else os.path.join(HERE,'out'); os.makedirs(out,exist_ok=True)
feat=os.path.join(out,'ar_feat.npz'); fit=os.path.join(out,'ar_fit.npz')
def run(s,*a): print('>>',s); subprocess.run([sys.executable,os.path.join(HERE,s),*a],check=True)
run('ar_features.py',sys.argv[1],sys.argv[2],feat); run('ar_fit.py',feat,out); run('ar_summary.py',feat,fit,out); run('ar_fig7.py',feat,fit,out); run('ar_arrhenius.py',fit,os.path.join(out,'TableS7_arrhenius.csv'))
