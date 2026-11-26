import sys, os
HERE=os.path.dirname(os.path.abspath(__file__))
INP=sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,'out','baselines.csv')
OUT=sys.argv[2] if len(sys.argv)>2 else os.path.join(HERE,'out')
os.makedirs(OUT,exist_ok=True)
import pandas as pd, numpy as np, warnings, sys; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.linewidth':0.8,'savefig.dpi':400,'savefig.bbox':'tight','pdf.fonttype':42})
B,O,GR='#1f5f9e','#c8501e','#8a8a8a'
d=pd.read_csv(INP,parse_dates=['start']).copy()
d['t']=(d.start-d.start.min()).dt.total_seconds()/86400
R=[f'R{i}' for i in range(1,63)]
g=d.groupby('day'); day=pd.concat([g[['t','T','H']].mean(), g[R].median()],axis=1)
L=np.log(day[R]/day[R].iloc[0]); y=L.median(axis=1).values
t=day.t.values; Tc=(day['T']-day['T'].mean()).values; Hc=(day.H-day.H.mean()).values
def ols(X,y,lags=3):
    b,*_=np.linalg.lstsq(X,y,rcond=None); e=y-X@b
    XtXi=np.linalg.inv(X.T@X); S=(X*e[:,None]).T@(X*e[:,None])
    for l in range(1,lags+1):
        w=1-l/(lags+1); G=(X[l:]*e[l:,None]).T@(X[:-l]*e[:-l,None]); S+=w*(G+G.T)
    return b,np.sqrt(np.diag(XtXi@S@XtXi))
fig=plt.figure(figsize=(7.2,8.4))
G=fig.add_gridspec(1,2,wspace=0.42)
gl=G[0].subgridspec(3,1,height_ratios=[1.6,0.8,0.8],hspace=0.28); gr=G[1].subgridspec(3,1,height_ratios=[1,1,0.9],hspace=0.55)
a=fig.add_subplot(gl[0]); b_=fig.add_subplot(gl[1],sharex=a); c=fig.add_subplot(gl[2],sharex=a)
q10,q90=np.exp(L.quantile(0.1,axis=1)),np.exp(L.quantile(0.9,axis=1))
a.fill_between(t,q10,q90,color=B,alpha=0.18,lw=0,label='10th–90th percentile of 62 sensors')
a.plot(t,np.exp(y),'-o',color=B,ms=3.2,lw=1.2,label='Median of 62 sensors')
a.axhline(1,color=GR,lw=0.6,ls=':')
a.set_ylabel('R$_0$ / R$_0$(day 1)'); a.legend(fontsize=7,frameon=False,loc='upper left',bbox_to_anchor=(0,1.0))
a.set_title('(a) Session baseline resistance',loc='left',fontsize=8.5,fontweight='bold',pad=3)
b_.plot(t,day.H,'-o',color='#333',ms=2.5,lw=0.9); b_.set_ylabel('RH (%)')
b_.set_title('(b) Chamber humidity',loc='left',fontsize=8,pad=2)
c.plot(t,day['T'],'-o',color='#333',ms=2.5,lw=0.9); c.set_ylabel('T (°C)'); c.set_xlabel('Days since first measurement')
c.set_title('(c) Chamber temperature',loc='left',fontsize=8,pad=2)
for ax in (a,b_): plt.setp(ax.get_xticklabels(),visible=False)
# (d) trend vs assumed RH coefficient
dax=fig.add_subplot(gr[0])
bHs=np.linspace(-0.20,0.02,45); tr=[];lo=[];hi=[]
for bH in bHs:
    X=np.c_[np.ones(len(y)),Tc,t]; bb,se=ols(X,y-bH*Hc); tr.append(100*bb[2]); lo.append(100*(bb[2]-1.96*se[2])); hi.append(100*(bb[2]+1.96*se[2]))
dax.fill_between(100*bHs,lo,hi,color=O,alpha=0.18,lw=0); dax.plot(100*bHs,tr,color=O,lw=1.6)
dax.axhline(0,color=GR,lw=0.6,ls=':')
bj,_=ols(np.c_[np.ones(len(y)),Tc,Hc,t],y)
dax.plot([100*bj[2]],[100*bj[3]],'s',color='k',ms=6); dax.annotate('joint fit\n(T, RH, time)',xy=(100*bj[2],100*bj[3]),xytext=(-11,0.40),fontsize=7,arrowprops=dict(arrowstyle='-|>',lw=0.7))
dax.axvspan(-4.0,-0.65,color=GR,alpha=0.15,lw=0); dax.text(-2.3,-0.17,'within-session\nestimates',ha='center',fontsize=7,color='#444')
dax.set_xlabel('Assumed humidity coefficient (% per %RH)'); dax.set_ylabel('Residual trend (% per day)')
dax.set_title('(d) Trend depends on the humidity correction',loc='left',fontsize=8.5,fontweight='bold',pad=3)
# (e) within-session profile
e=fig.add_subplot(gr[1])
Lr=np.log(d[R]); d['cm']=(Lr-Lr.iloc[0]).median(axis=1)
d['k']=d.groupby('day').cumcount(); d['rel']=d.cm-d.groupby('day').cm.transform('first')
for k_,x in d.groupby('day'): e.plot(x.k+1,100*(np.exp(x.rel)-1),color=GR,lw=0.5,alpha=0.5)
m=d.groupby('k').rel.median(); e.plot(m.index+1,100*(np.exp(m)-1),color=B,lw=2,label='Median of 39 sessions')
e.axhline(0,color=GR,lw=0.6,ls=':'); e.set_xlabel('Measurement number in session (≈20 min apart)'); e.set_ylabel('Change from first baseline (%)')
e.legend(fontsize=7,frameon=False,loc='upper left',bbox_to_anchor=(0,0.9))
e.set_title('(e) Rise within each measurement session',loc='left',fontsize=8.5,fontweight='bold',pad=3)
for ax in (a,b_,c,dax,e): ax.spines[['top','right']].set_visible(False)
f_=fig.add_subplot(gr[2])
S5=pd.read_csv(os.path.join(OUT,'TableS5_woerner_within_session_by_analyte.csv')).iloc[:6]
labs=['EtOH 5%, no. 1–3','Diacetyl 0.1 ppm','Diacetyl 1 ppm','EtOH 5%, no. 10–12','PEA 200 ppm','PEA 1000 ppm']
yy=np.arange(6)[::-1]
f_.errorbar(S5.pct,yy,xerr=[S5.pct-S5.ci95_lo_pct,S5.ci95_hi_pct-S5.pct],fmt='o',color=B,ms=5,lw=1.2,capsize=0)
for i in (0,3): f_.plot(S5.pct[i],yy[i],'o',color=O,ms=6,zorder=5)
f_.axvline(0,color=GR,lw=0.6,ls=':'); f_.set_yticks(yy); f_.set_yticklabels(labs,fontsize=7)
f_.set_xlabel('Baseline change to next measurement (%)')
f_.set_title('(f) Step change by preceding exposure',loc='left',fontsize=8.5,fontweight='bold',pad=3)
f_.spines[['top','right']].set_visible(False)
fig.savefig(os.path.join(OUT,'Figure6_woerner_reanalysis.png')); fig.savefig(os.path.join(OUT,'Figure6_woerner_reanalysis.pdf'))
print('joint',bj, 'trend at bH=0', tr[np.argmin(abs(bHs))])
