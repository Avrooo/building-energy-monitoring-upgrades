from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).parent;old=P.parent/'final_validation'/'parts';d=[];a=[];checks=[]
for f in sorted((P/'parts').glob('*_events.csv.gz')):
 x=pd.read_csv(f);o=pd.read_csv(old/f.name);key=['family','unit','channel','event','interval','method'];j=x.merge(o,on=key,suffixes=('_new','_old'));assert len(j)==len(o[o.interval==60]);err=max((j[c+'_new']-j[c+'_old']).abs().max() for c in ['energy','actionable','net','oracle']);checks.append((f.name,len(j),err));assert err<1e-8;d.extend([x,o[o.interval==30]]);a.append(pd.read_csv(f.with_name(f.name.replace('_events.csv.gz','_alarms.csv'))))
x=pd.concat(d,ignore_index=True);a=pd.concat(a,ignore_index=True);x['regime']=np.where(x.duration<=60,'short','long');keys=['family','unit','group','regime','interval','method'];u=x.groupby(keys)[['energy','actionable','net','captured']].sum().reset_index();
for c in ['actionable','net','captured']:u[c]=100*u[c]/u.energy
u.to_csv(P/'unit_results.csv',index=False);s=u.groupby(['family','group','regime','interval','method']).agg(units=('unit','nunique'),actionable=('actionable','mean'),net=('net','mean')).reset_index();s.to_csv(P/'summary.csv',index=False)
# Pair across sites/floors, no independent floor inference
rows=[];rng=np.random.default_rng(129)
for fam,base,cmp in [('EnerNOC','calendar_mean',['calendar_quantile','mean_multi','quantile_multi']),('CU','calendar_quantile',['peer_quantile','fusion','peer_multi','fusion_multi'])]:
 for (g,r),v in u[u.family==fam].groupby(['group','regime']):
  t=v.pivot(index='unit',columns=['interval','method'],values='actionable');n=v.pivot(index='unit',columns=['interval','method'],values='net');
  for c in cmp:
   z=t[60,c]-t[30,base];zn=n[60,c]-n[30,base];ref='calendar_quantile' if fam=='EnerNOC' else 'peer_quantile';delta=t[60,c]-t[60,ref];lo=hi=np.nan
   if fam=='EnerNOC':lo,hi=np.quantile(rng.choice(z.to_numpy(),(2000,len(z)),replace=True).mean(1),[.025,.975])
   rows.append((fam,g,r,c,len(z),t[30,base].mean(),t[60,c].mean(),z.mean(),int((z>0).sum()),lo,hi,zn.mean(),delta.mean(),int((delta>0).sum())))
pd.DataFrame(rows,columns=['family','group','regime','method','units','meter','detector','detector_minus_meter','detector_wins','lo','hi','net_detector_minus_meter','gain_vs_original_ai','units_gain_vs_original_ai']).to_csv(P/'contrasts.csv',index=False)
a.to_csv(P/'alarms.csv',index=False);w=a.groupby(['family','method']).agg(n=('notifications','sum'),days=('days','sum'),records=('cap','size'));w['rate']=w.n/w.days;w.to_csv(P/'workload.csv');pd.DataFrame(checks,columns=['file','rows','max_error']).to_csv(P/'reproduction.csv',index=False)
print('new',sum(len(pd.read_csv(f)) for f in (P/'parts').glob('*_events.csv.gz')),'events',x[x.interval==60].drop_duplicates(['family','unit','channel','event']).shape[0],'alarms',len(a),'violations',sum(a.notifications>a.cap),'reproduced',sum(c[1] for c in checks));print(s.to_string(index=False));print(w.to_string());print(pd.read_csv(P/'contrasts.csv').query("regime=='long'").to_string(index=False))
