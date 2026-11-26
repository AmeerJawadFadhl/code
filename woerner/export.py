import sys, os
HERE=os.path.dirname(os.path.abspath(__file__))
INP=sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,'out','baselines.csv')
OUT=sys.argv[2] if len(sys.argv)>2 else os.path.join(HERE,'out')
os.makedirs(OUT,exist_ok=True)
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
out=OUT+os.sep
d=pd.read_csv(INP,parse_dates=['start']).copy()
d['t']=(d.start-d.start.min()).dt.total_seconds()/86400
R=[f'R{i}' for i in range(1,63)]
g=d.groupby('day'); day=pd.concat([g.start.min().dt.date.rename('date'),g[['t','T','H']].mean().round(3), g[R].median().round(0)],axis=1)
day.rename(columns={'t':'t_days','T':'T_chamber_degC','H':'RH_chamber_pct'}).to_csv(out+'TableS2_woerner_daily_baselines.csv')
L=np.log(day[R]/day[R].iloc[0]); y=L.median(axis=1).values
t=day.t.values; Tc=(day['T']-day['T'].mean()).values; Hc=(day.H-day.H.mean()).values
def ols(X,y,lags=3):
    b,*_=np.linalg.lstsq(X,y,rcond=None); e=y-X@b
    XtXi=np.linalg.inv(X.T@X); S=(X*e[:,None]).T@(X*e[:,None])
    for l in range(1,lags+1):
        w=1-l/(lags+1); G=(X[l:]*e[l:,None]).T@(X[:-l]*e[:-l,None]); S+=w*(G+G.T)
    return b,np.sqrt(np.diag(XtXi@S@XtXi)),1-np.sum(e**2)/np.sum((y-y.mean())**2)
X=np.c_[np.ones(len(y)),Tc,Hc,t]; rows=[]
for s in ['common_mode']+R:
    yy=y if s=='common_mode' else L[s].values
    b,se,r2=ols(X,yy); G=np.log(day[s].iloc[-1]/day[s].iloc[0])/(t[-1]-t[0])*100 if s!='common_mode' else np.nan
    rows.append(dict(sensor=s,bT_per_K=b[1],se_bT=se[1],bRH_per_pctRH=b[2],se_bRH=se[2],trend_per_day=b[3],se_trend=se[3],R2=r2,Gamma_pct_per_day_end_to_end=G))
pd.DataFrame(rows).round(5).to_csv(out+'TableS3_woerner_regression_by_sensor.csv',index=False)
