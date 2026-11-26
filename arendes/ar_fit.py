import sys, os, numpy as np
d=np.load(sys.argv[1]); outdir=sys.argv[2] if len(sys.argv)>2 else '.'
names=d['names']; Tset=list(range(100,376,25))+['400']*12
def design(T,gases,t,ref):
    cols=[]; lab=[]
    for j,g in enumerate(gases):
        if g=='states': continue
        c=T[:,j]
        if g=='water': cols.append(c-50.0); lab.append('RH')
        else: cols.append(np.log1p(c)-np.log1p(ref.get(g,0.0))); lab.append(g)
    tt=(t-t.min())/86400.0; tt=tt-tt.mean()
    cols.append(tt); lab.append('t_day')
    return np.c_[np.ones(len(t)),np.array(cols).T], ['a']+lab
ref={'hydrogen':500.0,'carbonMonoxide':105.0}
R={}
for tag in ('c1','c2'):
    F=d[tag+'_F']; T=d[tag+'_T']; g=list(d[tag+'_gases']); t=d[tag+'_time']
    ok=~np.isnan(T).any(axis=1)
    X,lab=design(T[ok],g,t[ok],ref)
    B=np.zeros((28,24,len(lab))); R2=np.zeros((28,24)); SE=np.zeros((28,24,len(lab)))
    for p in range(28):
        for s in range(24):
            y=F[p,ok,s]; b,*_=np.linalg.lstsq(X,y,rcond=None); e=y-X@b
            B[p,s]=b; R2[p,s]=1-e.var()/y.var()
            sig2=e@e/(len(y)-len(b)); SE[p,s]=np.sqrt(np.diag(np.linalg.inv(X.T@X))*sig2)
    R[tag]=(B,SE,R2,lab,ok.sum(),(t[ok].max()-t[ok].min())/86400)
    print(tag,'n',ok.sum(),'days',R[tag][5],'labels',lab,'median R2',np.median(R2), 'min R2', R2.min())
B1,S1,_,l1,_,_=R['c1']; B2,S2,_,l2,_,_=R['c2']
da=B2[:,:,0]-B1[:,:,0]
i1={k:i for i,k in enumerate(l1)}; i2={k:i for i,k in enumerate(l2)}
print('\nBaseline change (ref air, 50%RH) by pixel type (median over 7 devices), low steps 100..375 then 400C mean:')
ptype=np.array([int(n[-1]) for n in names])
for k in range(4):
    sel=ptype==k
    print('pixel',k, np.round(np.median(da[sel,:12],axis=0)).astype(int), '| 400C', int(np.median(da[sel,12:])))
    print('   sign consistency (frac devices with same sign as median) per step:', np.round([np.mean(np.sign(da[sel,s])==np.sign(np.median(da[sel,s]))) for s in range(12)],2))
print('\nRH coefficient (per %RH) c1 vs c2, pixel-type median at 300C:')
s=8
for k in range(4):
    sel=ptype==k; print(k, np.round(np.median(B1[sel,s,i1['RH']]),1), np.round(np.median(B2[sel,s,i2['RH']]),1), ' baseline change in RH-equiv:', np.round(np.median(da[sel,s]/B1[sel,s,i1['RH']]),1))
print('\nEthanol coefficient (per ln ppb) c1 vs c2 at 300C:')
for k in range(4):
    sel=ptype==k; print(k, np.round(np.median(B1[sel,s,i1['ethanol']]),1), np.round(np.median(B2[sel,s,i2['ethanol']]),1))
print('\nwithin-calibration trend (units/day) at 300C, c1 and c2:')
for k in range(4):
    sel=ptype==k; print(k, np.round(np.median(B1[sel,s,i1['t_day']]),1), np.round(np.median(B2[sel,s,i2['t_day']]),1), ' between-cal change per day', np.round(np.median(da[sel,s])/390,2))
np.savez(os.path.join(outdir,'ar_fit.npz'),B1=B1,B2=B2,S1=S1,S2=S2,l1=l1,l2=l2,names=names)
