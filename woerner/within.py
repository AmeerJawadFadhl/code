import sys, os
HERE=os.path.dirname(os.path.abspath(__file__))
INP=sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,'out','baselines.csv')
OUT=sys.argv[2] if len(sys.argv)>2 else os.path.join(HERE,'out')
os.makedirs(OUT,exist_ok=True)
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
d=pd.read_csv(INP,parse_dates=['start']).copy()
d['t']=(d.start-d.start.min()).dt.total_seconds()/86400
d['tw']=d.groupby('day').start.transform(lambda s:(s-s.min()).dt.total_seconds()/3600)  # hours since first meas of day
d['k']=d.groupby('day').cumcount()
R=[f'R{i}' for i in range(1,63)]
rng=d.groupby('day').agg(Hr=('H',lambda x:x.max()-x.min()),Tr=('T',lambda x:x.max()-x.min()),twmax=('tw','max'))
print(rng.describe().round(2))
print('within corr H-tw', d.groupby('day').apply(lambda x: np.corrcoef(x.H,x.tw)[0,1]).median(), 'T-tw', d.groupby('day').apply(lambda x: np.corrcoef(x['T'],x.tw)[0,1]).median())
# within-day demeaned regression, common-mode y = median over sensors of ln(R/R_daymean)
L=np.log(d[R])
Ld=L-L.groupby(d.day).transform('mean')
Hd=d.H-d.groupby('day').H.transform('mean'); Td=d['T']-d.groupby('day')['T'].transform('mean')
lw=np.log1p(d.tw); lwd=lw-lw.groupby(d.day).transform('mean')
X=np.c_[Hd,Td,lwd]
res=[]
for r in R:
    b,*_=np.linalg.lstsq(X,Ld[r],rcond=None); res.append(b)
res=np.array(res)
print('within-day coefs (per %RH, per K, per ln(1+h)) quantiles over 62 sensors')
print(pd.DataFrame(res,columns=['bH','bT','bw']).quantile([.1,.5,.9]).round(4))
X2=np.c_[Hd,Td]
res2=np.array([np.linalg.lstsq(X2,Ld[r],rcond=None)[0] for r in R])
print('without warmup term'); print(pd.DataFrame(res2,columns=['bH','bT']).quantile([.1,.5,.9]).round(4))
# sequence of analytes within the day
print(d[d.day==1][['file','start','H','T','R1']].to_string())
