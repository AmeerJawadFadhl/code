import sys, os, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.linewidth':0.8,'savefig.dpi':400,'savefig.bbox':'tight','pdf.fonttype':42})
d=np.load(sys.argv[1]); f=np.load(sys.argv[2],allow_pickle=True); out=sys.argv[3]
B1,B2=f['B1'],f['B2']; l1=list(f['l1']); l2=list(f['l2']); names=f['names']; pt=np.array([int(n[-1]) for n in names])
C=['#257de0','#f47230','#00b894','#f2a600']; GR='#8a8a8a'
T=np.arange(100,376,25)
# median-mixture reference
Tg=d['c1_T']; g=list(d['c1_gases']); ok=~np.isnan(Tg).any(axis=1)
xm={}
for j,x in enumerate(g):
    if x=='states': continue
    c=np.median(Tg[ok,j]); xm['RH' if x=='water' else x]=(c-50) if x=='water' else np.log1p(c)-np.log1p({'hydrogen':500,'carbonMonoxide':105}.get(x,0))
common=['acetone','ethanol','formaldehyde','hydrogen','toluene','RH']
da0=B2[:,:,0]-B1[:,:,0]
dam=(B2[:,:,0]+sum(B2[:,:,l2.index(k)]*xm[k] for k in common))-(B1[:,:,0]+sum(B1[:,:,l1.index(k)]*xm[k] for k in common))
fig,ax=plt.subplots(2,2,figsize=(7.2,6.2)); plt.subplots_adjust(hspace=0.45,wspace=0.38)
for a,D,ttl in ((ax[0,0],da0,'(a) Baseline change, clean reference air'),(ax[0,1],dam,'(b) Signal change, median test mixture')):
    for k in range(4):
        s=pt==k; md=np.median(D[s,:12],axis=0)
        a.fill_between(T,D[s,:12].min(0),D[s,:12].max(0),color=C[k],alpha=0.15,lw=0)
        a.plot(T,md,'-o',color=C[k],ms=3,lw=1.4,label=f'Pixel {k}')
    a.axhline(0,color=GR,lw=0.6,ls=':'); a.set_xlabel('Set temperature of step (°C)'); a.set_title(ttl,loc='left',fontsize=8.5,fontweight='bold',pad=3)
ax[0,0].set_ylabel('Second − first (log-G, dataset units)'); ax[0,1].set_ylim(ax[0,0].get_ylim())
ax[0,0].legend(fontsize=7,frameon=False,loc='lower right',ncol=2)
# (c) sensitivity ratio
a=ax[1,0]; gases=['ethanol','acetone','toluene','formaldehyde','hydrogen']; xs=np.arange(len(gases))
for k in range(4):
    s=pt==k
    r=np.array([np.median(B2[s,:12,l2.index(gx)]/B1[s,:12,l1.index(gx)]) for gx in gases])
    lo=np.array([np.percentile(B2[s,:12,l2.index(gx)]/B1[s,:12,l1.index(gx)],25) for gx in gases]); hi=np.array([np.percentile(B2[s,:12,l2.index(gx)]/B1[s,:12,l1.index(gx)],75) for gx in gases])
    a.errorbar(xs+(k-1.5)*0.15,r,yerr=[r-lo,hi-r],fmt='o',color=C[k],ms=4,lw=1,capsize=0)
a.axhline(1,color=GR,lw=0.6,ls=':'); a.set_xticks(xs); a.set_xticklabels(['Ethanol','Acetone','Toluene','HCHO','H$_2$'],fontsize=8)
a.set_ylabel('Sensitivity ratio, second / first'); a.set_title('(c) Gas sensitivity after one year',loc='left',fontsize=8.5,fontweight='bold',pad=3)
# (d) within-calibration rate vs mean rate
a=ax[1,1]
for k in range(4):
    s=pt==k; mr=np.abs(da0[s,:12]).ravel()/390.0
    for B,l,mk in ((B1,l1,'o'),(B2,l2,'^')):
        a.scatter(mr,np.abs(B[s,:12,l.index('t_day')]).ravel(),s=9,color=C[k],marker=mk,alpha=0.6,lw=0)
x=np.logspace(-1,3,10); a.plot(x,x,color='k',lw=0.7); a.plot(x,10*x,color=GR,lw=0.6,ls='--')
a.text(20,13,'1:1',fontsize=7); a.text(20,150,'10:1',fontsize=7,color='#555')
a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(0.5,30); a.set_ylim(0.1,1000)
a.set_xlabel('Mean rate between calibrations (units/day)'); a.set_ylabel('|Rate within a calibration| (units/day)')
a.set_title('(d) Short-term versus mean drift rate',loc='left',fontsize=8.5,fontweight='bold',pad=3)
a.scatter([],[],marker='o',color='k',s=9,label='first'); a.scatter([],[],marker='^',color='k',s=9,label='second'); a.legend(fontsize=7,frameon=False,loc='upper left',title='calibration',title_fontsize=7)
for a in ax.ravel(): a.spines[['top','right']].set_visible(False)
fig.savefig(os.path.join(out,'Figure7_arendes_reanalysis.png')); fig.savefig(os.path.join(out,'Figure7_arendes_reanalysis.pdf'))
w=np.abs(np.r_[B1[:,:12,l1.index('t_day')].ravel(),B2[:,:12,l2.index('t_day')].ravel()]); m=np.abs(np.r_[da0[:,:12].ravel(),da0[:,:12].ravel()])/390
print('frac within>mean',np.mean(w>m),'median ratio',np.median(w/m))
