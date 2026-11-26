import sys, os, numpy as np, csv
d=np.load(sys.argv[1]); f=np.load(sys.argv[2],allow_pickle=True); outdir=sys.argv[3]
names=f['names']; B1,B2=f['B1'],f['B2']; l1=list(f['l1']); l2=list(f['l2'])
i1={k:i for i,k in enumerate(l1)}; i2={k:i for i,k in enumerate(l2)}
ptype=np.array([int(n[-1]) for n in names])
da=B2[:,:,0]-B1[:,:,0]
span=B1[:,11,0]-B1[:,0,0]   # 375C minus 100C at reference, cal 1
eth_rng=np.log(301/2.7); rh_rng=45.0
rows=[]
for p in range(28):
    for s in range(24):
        T='400' if s>=12 else str(100+25*s)
        rows.append(dict(pixel=names[p],pixel_type=ptype[p],step=s+1,set_T_C=T,baseline_change_DU=round(da[p,s],1),
            frac_of_100_375_span=round(da[p,s]/span[p],4),
            x_full_ethanol_response=round(da[p,s]/(B1[p,s,i1['ethanol']]*eth_rng),3),
            x_full_RH_effect=round(da[p,s]/(B1[p,s,i1['RH']]*rh_rng),3),
            ethanol_coef_c1=round(B1[p,s,i1['ethanol']],2),ethanol_coef_c2=round(B2[p,s,i2['ethanol']],2),
            RH_coef_c1=round(B1[p,s,i1['RH']],2),RH_coef_c2=round(B2[p,s,i2['RH']],2),
            trend_c1_DU_per_day=round(B1[p,s,i1['t_day']],1),trend_c2_DU_per_day=round(B2[p,s,i2['t_day']],1)))
with open(os.path.join(outdir,'TableS6_arendes_calibration_comparison.csv'),'w',newline='') as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
low=slice(0,12)
for k in range(4):
    sel=ptype==k
    fr=da[sel,low]/span[sel,None]
    xe=np.abs(da[sel,low]/(B1[sel,low,i1['ethanol']]*eth_rng))
    er=B2[sel,low,i2['ethanol']]/B1[sel,low,i1['ethanol']]
    tr=np.abs(np.r_[B1[sel,low,i1['t_day']].ravel(),B2[sel,low,i2['t_day']].ravel()]); mr=np.abs(da[sel,low]).ravel()/390
    print(f'type {k}: span med {np.median(span[sel]):.0f}; frac of span {np.median(fr):.3f} [{fr.min():.3f},{fr.max():.3f}]; |x eth range| med {np.median(xe):.1f} [{xe.min():.1f},{xe.max():.1f}]; eth coef ratio med {np.median(er):.2f} [{er.min():.2f},{er.max():.2f}]; within/mean rate median {np.median(tr)/np.median(mr):.1f}')
er_all=B2[:,:12,i2['ethanol']]/B1[:,:12,i1['ethanol']]; print('eth ratio >1 frac',np.mean(er_all>1), 'median',np.median(er_all))
for g in ['acetone','formaldehyde','toluene','hydrogen']:
    r=B2[:,:12,i2[g]]/B1[:,:12,i1[g]]; print(g,'ratio median',np.round(np.median(r),2),'frac>1',np.round(np.mean(r>1),2))
# direct check: near-reference cycles
for tag in ('c1','c2'):
    T=d[tag+'_T']; g=list(d[tag+'_gases']); F=d[tag+'_F']
    ok=~np.isnan(T).any(axis=1)
    voc=[j for j,x in enumerate(g) if x in ('acetone','ethanol','formaldehyde','toluene','ethylAcetate')]
    m=ok&(T[:,voc].max(axis=1)<60)&(np.abs(T[:,g.index('water')]-50)<12)
    print(tag,'near-ref cycles',m.sum())
