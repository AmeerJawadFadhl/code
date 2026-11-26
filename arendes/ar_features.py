"""Extract step features from the Arendes et al. calibration files.
Usage: python ar_features.py <first.mat> <second.mat> <out.npz>"""
import sys, scipy.io as sio, numpy as np
out={}
for tag,f in (('c1',sys.argv[1]),('c2',sys.argv[2])):
    m=sio.loadmat(f,squeeze_me=True,struct_as_record=False)
    S=m['sensor']; names=list(S._fieldnames)
    F=[]
    for n in names:
        X=getattr(S,n).astype(float)
        low=[X[:,50+i*120+50:50+i*120+70].mean(axis=1) for i in range(12)]   # last 2 s of each 7 s low step
        high=[X[:,i*120+30:i*120+50].mean(axis=1) for i in range(12)]        # last 2 s of each 5 s 400 C step
        F.append(np.stack(low+high,axis=1))
    out[tag+'_F']=np.stack(F,axis=0)            # pixel x cycle x 24
    t=m['target']; gases=list(t._fieldnames)
    out[tag+'_gases']=np.array(gases); out[tag+'_T']=np.stack([getattr(t,g) for g in gases],axis=1)
    out[tag+'_time']=m['time'].unixtime.astype(float)
    out['names']=np.array(names)
np.savez_compressed(sys.argv[3],**out)
print({k:v.shape for k,v in out.items()})
