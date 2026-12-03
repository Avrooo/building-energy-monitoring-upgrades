from pathlib import Path
import numpy as np,pandas as pd,itertools
P=Path(__file__).resolve().parent; S=P
e=pd.read_csv(S/'quota_events.csv'); e['date']=pd.to_datetime(e.start); e['period']=np.where(e.date.dt.month==11,'Nov','Dec'); e['day']=e.date.dt.day-1; e['regime']=np.where(e.duration<=60,'short','long');
r=pd.read_csv(S/'quota_detail.csv.gz'); r=r[r.cooldown==60].merge(e[['event','period','day','group','regime']],on='event',validate='many_to_one');
a=pd.read_csv(S/'quota_daily_alarms.csv.gz'); a=a[a.cooldown==60].copy(); a['period']=np.where(a.day<30,'Nov','Dec'); rates=a.groupby(['period','interval','method','budget','channel']).notifications.mean().groupby(level=[0,1,2,3]).agg(['mean','max']);
crates=a.groupby(['period','interval','method','budget','channel']).notifications.mean()
keys=['period','interval','method','budget','group','regime']; dct={k:g.set_index('event').sort_index() for k,g in r.groupby(keys)}
rng=np.random.default_rng(20261202); weights={}
for period,n in [('Nov',30),('Dec',31)]:
 starts=rng.integers(0,n,(1000,int(np.ceil(n/7)))); days=(starts[:,:,None]+np.arange(7))%n; days=days.reshape(1000,-1)[:,:n]; weights[period]=np.array([np.bincount(x,minlength=n) for x in days])
rows=[]
for policy,(base,better),(coarse,fine),budget in itertools.product(['nominal'],[('calendar_quantile','peer_quantile'),('calendar_mean','calendar_quantile')],[(60,30),(30,15),(15,5)],[.1,.25,.5,1]):
 arms=[(coarse,base),(fine,base),(coarse,better),(fine,better)]
 bs=[]
 for m,method in arms:
  if policy=='nominal': bs.append(budget);continue
  choices=[(abs(rates.loc[('Nov',m,method,b),'mean']-.75*budget),b) for b in [.1,.25,.5,1] if rates.loc[('Nov',m,method,b),'mean']<=budget+1e-9]
  if not choices: break
  bs.append(min(choices)[1])
 if len(bs)!=4: continue
 for period,group,regime,lag in itertools.product(['Nov','Dec'],e.group.unique(),['short','long'],[0,15]):
  gs=[dct[(period,m,method,b,group,regime)] for (m,method),b in zip(arms,bs)]
  idx=gs[0].index
  assert all(x.index.equals(idx) and np.allclose(x.energy,gs[0].energy) for x in gs)
  g=gs[0]; en=g.energy.to_numpy(); day=g.day.to_numpy(); n=len(g); nd=30 if period=='Nov' else 31
  arates=np.array([rates.loc[(period,m,method,b),'mean'] for (m,method),b in zip(arms,bs)])
  mrates=np.array([rates.loc[(period,m,method,b),'max'] for (m,method),b in zip(arms,bs)])
  cm=np.vstack([crates.loc[(period,m,method,b)].sort_index().to_numpy() for (m,method),b in zip(arms,bs)])
  out=dict(strict_match=bool(cm.max()<=budget+1e-9 and np.ptp(cm,axis=0).max()<=max(.05,.2*budget)+1e-9),policy=policy,base=base,upgrade=better,coarse=coarse,fine=fine,budget=budget,period=period,population=group,regime=regime,lag=lag,n=n,energy=en.sum(),rate_spread=np.ptp(arates),fair=bool(arates.max()<=budget+1e-9 and np.ptp(arates)<=max(.05,.2*budget)+1e-9),all_circuit=bool(mrates.max()<=budget+1e-9))
  for i,label in enumerate(['baseline','meter','detector','both']): out.update({f'{label}_budget':bs[i],f'{label}_rate':arates[i],f'{label}_maxrate':mrates[i]})
  for metric in ['recall','energy_recall','actionable','net']:
   if metric=='recall': arr=np.array([x.detected.to_numpy(dtype=float) for x in gs]); den=np.ones(n)
   elif metric=='energy_recall': arr=np.array([x.detected.to_numpy(dtype=float)*en for x in gs]);den=en
   else: arr=np.array([x[f'{metric}{lag}'].to_numpy() for x in gs]);den=en
   v=100*arr.sum(axis=1)/den.sum(); contrast=arr[1]-arr[2];
   daily=np.bincount(day,weights=contrast,minlength=nd); dd=np.bincount(day,weights=den,minlength=nd); w=weights[period]; bot=w@dd; boot=100*(w@daily)[bot>0]/bot[bot>0]; lo,hi=np.quantile(boot,[.025,.975]);
   for label,z in zip(['baseline','meter','detector','both'],v):out[f'{metric}_{label}']=z
   out.update({f'{metric}_meter_gain':v[1]-v[0],f'{metric}_detector_gain':v[2]-v[0],f'{metric}_both_gain':v[3]-v[0],f'{metric}_interaction':v[3]-v[1]-v[2]+v[0],f'{metric}_contrast':v[1]-v[2],f'{metric}_lo':lo,f'{metric}_hi':hi})
  ac=out['actionable_contrast']; rc=out['recall_contrast']; nc=out['net_contrast']; out['reversal']=bool(ac*rc<0 and min(abs(ac),abs(rc))>=5); out['strong_reversal']=bool(out['reversal'] and ((out['actionable_lo']>0 and out['recall_hi']<0) or (out['actionable_hi']<0 and out['recall_lo']>0)) and ac*nc>0);out['meter_supported']=bool(ac>=5 and out['actionable_lo']>0);out['detector_supported']=bool(ac<=-5 and out['actionable_hi']<0);rows.append(out)
f=pd.DataFrame(rows); f.to_csv(P/'quota_comparisons.csv',index=False)
summary=[]
for k,g in f.groupby(['policy','base','period','regime','lag']):
 for subset,h in [('all',g),('fair',g[g.fair]),('fair_all_circuit',g[g.fair & g.all_circuit]),('strict_match',g[g.strict_match])]:
  summary.append(dict(zip(['policy','base','period','regime','lag'],k),subset=subset,n=len(h),reversals=h.reversal.sum(),strong_reversals=h.strong_reversal.sum(),meter_supported=h.meter_supported.sum(),detector_supported=h.detector_supported.sum()))
pd.DataFrame(summary).to_csv(P/'quota_summary.csv',index=False)
print(f.shape)
print(pd.DataFrame(summary).query("period=='Dec' and lag==0").to_string(index=False))
print(f.query("period=='Dec' and fair and strong_reversal")[['policy','base','coarse','fine','budget','population','regime','lag','recall_contrast','actionable_contrast','net_contrast','rate_spread','all_circuit']].to_string(index=False))
