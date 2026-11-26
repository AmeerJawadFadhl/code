import sys, os, glob, numpy as np, pandas as pd, datetime as dt
root=sys.argv[1]; out=sys.argv[2]
rows=[]
for d in sorted(os.listdir(root)):
    p=os.path.join(root,d)
    if not (os.path.isdir(p) and d.startswith('Day ')): continue
    for f in sorted(os.listdir(p)):
        if not f.endswith('.csv'): continue
        df=pd.read_csv(os.path.join(p,f),sep=' ',index_col=False)
        df.columns=[c.split('[')[0] for c in df.columns]
        st=df['Cycle_Stage']
        b=df[st==1]
        if len(b)<10: print('short',d,f,len(b)); continue
        tail=b.iloc[-min(60,len(b)):]   # last 60 s of baseline stage
        t0=dt.datetime.strptime(df['Date'].iloc[0]+' '+df['Time'].iloc[0],'%y-%m-%d %H:%M:%S')
        r={'day':int(d.split()[1]),'file':f,'analyte':f.rsplit('_',1)[0],'start':t0,
           'n_rows':len(df),'n_base':len(b),'n_s2':int((st==2).sum()),'n_s3':int((st==3).sum()),
           'T':tail['T01'].mean(),'H':tail['H01'].mean()}
        for i in range(1,63):
            r[f'R{i}']=tail[f'R{i}'].median()
            r[f'Rfirst{i}']=b[f'R{i}'].iloc[:10].median()
        rows.append(r)
pd.DataFrame(rows).sort_values('start').to_csv(out,index=False)
print(len(rows))
