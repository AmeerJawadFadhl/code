import sys, os, pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
here=os.path.dirname(os.path.abspath(__file__))
inp=sys.argv[1] if len(sys.argv)>1 else os.path.join(here,'out','baselines.csv')
out=sys.argv[2] if len(sys.argv)>2 else os.path.join(here,'out')
d=pd.read_csv(inp,parse_dates=['start']).sort_values('start').reset_index(drop=True)
R=[f'R{i}' for i in range(1,63)]
L=np.log(d[R].values); d['cm']=np.median(L-L[0],axis=1)
d['k']=d.groupby('day').cumcount()+1
rows=[]
for day,g in d.groupby('day'):
    g=g.reset_index(drop=True)
    for i in range(len(g)-1):
        a=g.loc[i,'analyte']; 
        lab=a+(' (meas. 1-3)' if a=='EtOH' and g.loc[i,'k']<=3 else (' (meas. 10-12)' if a=='EtOH' else ''))
        rows.append(dict(day=day,k=int(g.loc[i,'k']),prev=lab,dy=g.loc[i+1,'cm']-g.loc[i,'cm'],dT=g.loc[i+1,'T']-g.loc[i,'T'],dH=g.loc[i+1,'H']-g.loc[i,'H']))
t=pd.DataFrame(rows)
cats=['EtOH (meas. 1-3)','Diacetyl_0.1ppm','Diacetyl_1ppm','EtOH (meas. 10-12)','Phenylethanol_200ppm','Phenylethanol_1000ppm']
t=t[t.prev.isin(cats)]
X=np.c_[np.array([(t.prev==c).values for c in cats]).T.astype(float), t.dT.values, t.dH.values]
y=t.dy.values
b,*_=np.linalg.lstsq(X,y,rcond=None); e=y-X@b
XtXi=np.linalg.inv(X.T@X); S=np.zeros((X.shape[1],)*2)
for dd,idx in t.groupby('day').indices.items():
    s=X[idx].T@e[idx]; S+=np.outer(s,s)
G=t.day.nunique(); V=XtXi@S@XtXi*G/(G-1); se=np.sqrt(np.diag(V))
names=cats+['dT (per K)','dRH (per %RH)']
res=pd.DataFrame(dict(term=names,coef=b,se=se))
res['pct']=100*(np.exp(res.coef)-1); res['ci95_lo_pct']=100*(np.exp(res.coef-1.96*res.se)-1); res['ci95_hi_pct']=100*(np.exp(res.coef+1.96*res.se)-1)
n=t.groupby('prev').size().reindex(cats).tolist()+[len(t),len(t)]; res['n_transitions']=n
raw=t.groupby('prev').dy.agg(['median','mean','count']).reindex(cats); raw['median_pct']=100*(np.exp(raw['median'])-1)
print(res.round(4).to_string()); print(raw.round(4))
print('R2',1-np.sum(e**2)/np.sum((y-y.mean())**2))
# overnight change
f=d.groupby('day').cm.first(); l=d.groupby('day').cm.last(); ov=f.values[1:]-l.values[:-1]
print('between-session median %', 100*(np.exp(np.median(ov))-1))
res.round(5).to_csv(os.path.join(out,'TableS5_woerner_within_session_by_analyte.csv'),index=False)
