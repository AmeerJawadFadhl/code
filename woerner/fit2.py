import sys, os
HERE=os.path.dirname(os.path.abspath(__file__))
INP=sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,'out','baselines.csv')
OUT=sys.argv[2] if len(sys.argv)>2 else os.path.join(HERE,'out')
os.makedirs(OUT,exist_ok=True)
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
d=pd.read_csv(INP,parse_dates=['start']).copy()
d['t']=(d.start-d.start.min()).dt.total_seconds()/86400
R=[f'R{i}' for i in range(1,63)]
g=d.groupby('day'); day=pd.concat([g[['t','T','H']].mean(), g[R].median()],axis=1)
L=np.log(day[R]/day[R].iloc[0]); y=L.median(axis=1).values
def ols(X,y,lags=3):
    b,*_=np.linalg.lstsq(X,y,rcond=None); e=y-X@b; n=len(y)
    XtXi=np.linalg.inv(X.T@X); S=(X*e[:,None]).T@(X*e[:,None])
    for l in range(1,lags+1):
        w=1-l/(lags+1); G=(X[l:]*e[l:,None]).T@(X[:-l]*e[:-l,None]); S+=w*(G+G.T)
    V=XtXi@S@XtXi; return b,np.sqrt(np.diag(V)),e
Tc=(day['T']-day['T'].mean()).values; Hc=(day.H-day.H.mean()).values; t=day.t.values
X=np.c_[np.ones(len(y)),Tc,Hc,t]
b,se,e=ols(X,y); print('common mode T+RH+t: b',np.round(b,4),'NW se',np.round(se,4))
print('trend %/day',100*b[3],'+-',100*1.96*se[3])
# fixed within-day RH and T coefficients
for bH,bT in [(-0.014,0.014),(-0.04,0.0),(0,0)]:
    yc=y-bH*Hc-bT*Tc; X2=np.c_[np.ones(len(y)),t]; b2,se2,_=ols(X2,yc)
    print('fixed bH',bH,'bT',bT,'trend %/day',round(100*b2[1],3),'+-',round(100*1.96*se2[1],3))
# leave out after-gap block days>=32 and before
for lab,mask in [('days<=31',day.index<=31),('days 1-25',day.index<=25)]:
    Xm=X[mask]; b3,se3,_=ols(Xm,y[mask]); print(lab,'b',np.round(b3,4),'trend %/day',round(100*b3[3],3),'+-',round(196*se3[3],3))
# per sensor
P=[]
for r in R:
    yy=L[r].values; bb,ss,_=ols(X,yy); P.append(bb)
P=np.array(P); print('per-sensor quantiles [bT,bH,trend]')
print(pd.DataFrame(P[:,1:],columns=['bT','bH','trend']).quantile([0,.1,.5,.9,1]).round(4))
print('frac trend>0',(P[:,3]>0).mean(),'frac bH<0',(P[:,2]<0).mean())
# step at day 32
print('common-mode by block', pd.Series(y,index=day.index).groupby(pd.cut(day.index,[0,18,25,31,40])).mean().round(3))
print('resid by block', pd.Series(e,index=day.index).groupby(pd.cut(day.index,[0,18,25,31,40])).mean().round(3))
# gap lengths
print('gaps',np.diff(day.t.values).round(0))
# Gamma (mean log rate) over record, per sensor
G=np.log(day[R].iloc[-1]/day[R].iloc[0])/(day.t.iloc[-1]-day.t.iloc[0])*100
print('Gamma %/day quantiles',G.quantile([0,.5,1]).round(3).to_dict())
