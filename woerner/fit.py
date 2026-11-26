import sys, os
HERE=os.path.dirname(os.path.abspath(__file__))
INP=sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,'out','baselines.csv')
OUT=sys.argv[2] if len(sys.argv)>2 else os.path.join(HERE,'out')
os.makedirs(OUT,exist_ok=True)
import pandas as pd, numpy as np, warnings, json; warnings.filterwarnings('ignore')
from scipy.optimize import curve_fit
d=pd.read_csv(INP,parse_dates=['start']).copy()
d['t']=(d.start-d.start.min()).dt.total_seconds()/86400
R=[f'R{i}' for i in range(1,63)]
g=d.groupby('day')
day=pd.concat([g[['t','T','H']].mean(), g[R].median()],axis=1)
first=pd.concat([g[['t','T','H']].first(), g[R].first()],axis=1)
def models():
    return {
     'constant':(lambda t,a:a+0*t,[0.0]),
     'linear':(lambda t,a,b:a+b*t,[0,0]),
     'power law':(lambda t,a,m,t0:a+m*np.log1p(t/t0),[0,0.1,10]),
     'exponential':(lambda t,a,A,tau:a+A*(1-np.exp(-t/tau)),[0,0.2,50]),
     'stretched exp.':(lambda t,a,A,tau,b:a+A*(1-np.exp(-(t/tau)**b)),[0,0.2,50,0.7]),
    }
bounds={'power law':([-5,-5,1e-3],[5,5,1e4]),'exponential':([-5,-5,0.1],[5,5,1e5]),'stretched exp.':([-5,-5,0.1,0.05],[5,5,1e5,1.0])}
def fit_all(t,y,Xc=None):
    out={}
    n=len(y)
    for name,(f,p0) in models().items():
        k=len(p0)
        if Xc is None:
            ff=f; p=p0; b=bounds.get(name,(-np.inf,np.inf))
        else:
            nc=Xc.shape[1]
            ff=lambda tt,*q,f=f,k=k: f(tt,*q[:k])+Xc@np.array(q[k:])
            p=list(p0)+[0]*nc
            b0=bounds.get(name,([-np.inf]*k,[np.inf]*k))
            b=(list(b0[0])+[-np.inf]*nc,list(b0[1])+[np.inf]*nc) if name in bounds else (-np.inf,np.inf)
        best=None
        for s in ([1,1,1,1],[1,1,0.2,1],[1,1,5,1],[1,-1,1,0.5],[1,-1,10,0.3]):
            pp=[pi*(s[i] if i<4 else 1) for i,pi in enumerate(p)]
            try:
                q,_=curve_fit(ff,t,y,p0=pp,bounds=b,maxfev=20000)
            except Exception as e: continue
            rss=np.sum((y-ff(t,*q))**2)
            if best is None or rss<best[0]: best=(rss,q)
        if best is None: continue
        rss,q=best; K=len(q)+1
        aic=n*np.log(rss/n)+2*K; aicc=aic+2*K*(K+1)/(n-K-1)
        out[name]=dict(rss=rss,aicc=aicc,params=q.tolist(),r2=1-rss/np.sum((y-y.mean())**2))
    return out
res={}
S4=[]
for lab,D in [('session-median',day),('first-of-session',first)]:
    L=np.log(D[R]/D[R].iloc[0]); y=L.median(axis=1).values; t=D.t.values
    Hc=(D.H-D.H.mean()).values; Tc=(D['T']-D['T'].mean()).values
    for cov,Xc in [('none',None),('T',Tc[:,None]),('T+RH',np.c_[Tc,Hc])]:
        r=fit_all(t,y,Xc); res[(lab,cov)]=r
        m=min(v['aicc'] for v in r.values())
        print(f'\n== {lab} | covariates: {cov}')
        for k,v in sorted(r.items(),key=lambda kv:kv[1]['aicc']):
            p=v['params']; at=''
            if k=='stretched exp.' and (abs(p[3]-1.0)<1e-3 or abs(p[3]-0.05)<1e-3): at='beta at bound'
            if k in bounds and any(abs(abs(q)-5)<1e-3 for q in p[1:2]): at=(at+'; ' if at else '')+'amplitude at bound'
            print(f"{k:15s} dAICc={v['aicc']-m:6.2f} R2={v['r2']:.3f} p={np.round(p,4).tolist()} {at}")
            S4.append(dict(baseline_definition=lab,covariates=cov,time_model=k,delta_AICc=round(v['aicc']-m,2),R2=round(v['r2'],3),parameters=';'.join(f'{q:.4g}' for q in p),boundary_fit=at))
pd.DataFrame(S4).to_csv(os.path.join(OUT,'TableS4_woerner_model_comparison.csv'),index=False)
# environment-only regressions on common mode
D=day; L=np.log(D[R]/D[R].iloc[0]); y=L.median(axis=1).values
for cols in (['T'],['H'],['T','H'],['T','H','t']):
    X=np.c_[np.ones(len(y)),D[cols].values]; b,*_=np.linalg.lstsq(X,y,rcond=None); rss=np.sum((y-X@b)**2)
    print(cols, np.round(b,4), 'R2',round(1-rss/np.sum((y-y.mean())**2),3))
# lag-1 autocorrelation of residual after T+RH+linear
X=np.c_[np.ones(len(y)),D[['T','H','t']].values]; b,*_=np.linalg.lstsq(X,y,rcond=None); e=y-X@b
print('lag1 autocorr resid',np.corrcoef(e[:-1],e[1:])[0,1])
# VIF
from numpy.linalg import inv
Z=D[['T','H','t']].values; C=np.corrcoef(Z.T); print('VIF',np.round(np.diag(inv(C)),2))
