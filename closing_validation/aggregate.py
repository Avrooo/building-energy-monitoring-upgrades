import numpy as np,pandas as pd
from pathlib import Path
P=Path(__file__).parent;F=P.parent/'final_validation';E=pd.concat([pd.read_csv(p,dtype={'unit':str}) for p in (F/'parts').glob('*events.csv.gz')],ignore_index=True);A=pd.read_csv(F/'alarm_audit.csv',dtype={'unit':str});E=E[E.group=='original'].copy();E['study']=np.where(E.family=='EnerNOC','E29',np.where(E.unit=='1','E27','E28'));rng=np.random.default_rng(20261208);duration=[];work=[];final=[];oracle=[];loo=[]
def per(t):
 en=t.energy.sum();return pd.Series({'gross':100*t.diff_g.sum()/en,'net':100*t.diff_n.sum()/en,'oracle_gain':100*t.odiff.sum()/en,'meter':100*t.meter.sum()/en,'detector':100*t.detector.sum()/en})
def calc(t,study):
 if study=='E27':return per(t)
 return pd.DataFrame([per(g) for _,g in t.groupby('unit')]).mean()
for study,S in E.groupby('study'):
 b='calendar_mean' if study=='E29' else 'calendar_quantile';c='calendar_quantile' if study=='E29' else 'peer_quantile';cfg=[(60,b),(30,b),(60,c),(30,c)];ix=['unit','channel','event','day','duration','shape'];p=S.pivot(index=ix,columns=['interval','method'],values=['energy','actionable','net','oracle']).dropna(subset=[('actionable',*v) for v in cfg]);t=pd.DataFrame(index=p.index);t['energy']=p.energy[cfg[0]];t['meter']=p.actionable[cfg[1]];t['detector']=p.actionable[cfg[2]];t['diff_g']=t.meter-t.detector;t['diff_n']=p.net[cfg[1]]-p.net[cfg[2]];t['o60']=p.oracle[cfg[0]];t['o30']=p.oracle[cfg[1]];t['odiff']=t.o30-t.o60;t=t.reset_index();t['regime']=np.where(t.duration<=60,'short','long');
 for d,g in t.groupby('duration'):
  duration.append(dict(study=study,duration=d,Pi60=60/d,events=len(g),**calc(g,study).to_dict()));h=g[g['shape']=='step'].copy()
  for m in [30,60]:
   h['diff_g']=h['o'+str(m)];obs=calc(h,study).gross;theory=100*(1-m/(2*d) if m<=d else d/(2*m));oracle.append(dict(study=study,duration=d,interval=m,observed=obs,theory=theory,error_pp=obs-theory))
 a=A[A.study==study].groupby(['unit','channel','interval','method'])[['notifications','days']].sum();rate=(a.notifications/a.days).unstack(['interval','method']).reindex(columns=pd.MultiIndex.from_tuples(cfg));rate['span']=rate.max(axis=1)-rate.min(axis=1);sp=rate['span'].rename('span').reset_index();t=t.merge(sp,on=['unit','channel'],how='left');assert t.span.notna().all();
 for tol in [.05,.1,.2,1.0]:
  for reg,g in t[t.span<=tol].groupby('regime'):
   work.append(dict(study=study,tolerance=tol,regime=reg,circuits=len(g[['unit','channel']].drop_duplicates()),units=g.unit.nunique(),events=len(g),**calc(g,study).to_dict()))
 for reg,g in t.groupby('regime'):
  v=calc(g,study);ci={}
  if study=='E29':
   u=pd.DataFrame([per(h) for _,h in g.groupby('unit')]);sample=rng.integers(0,len(u),size=(3000,len(u)));bs=u[['gross','net']].to_numpy()[sample].mean(1)
  elif study=='E27':
   days=306;arr=g.groupby('day')[['diff_g','diff_n','energy']].sum().reindex(range(days),fill_value=0).to_numpy();inds=(rng.integers(0,days,size=(3000,int(np.ceil(days/7)),1))+np.arange(7))%days;tot=arr[inds.reshape(3000,-1)[:,:days]].sum(1);bs=100*tot[:,:2]/tot[:,2:]
  else:
   bs=np.empty((0,2));
   for u in sorted(g.unit.unique()):loo.append(dict(study=study,regime=reg,excluded_floor=u,**calc(g[g.unit!=u],study).to_dict()))
  if len(bs):
   for i,k in enumerate(['gross','net']):ci.update({k+'_lo':np.quantile(bs[:,i],.025),k+'_hi':np.quantile(bs[:,i],.975)})
  final.append(dict(study=study,regime=reg,events=len(g),units=g.unit.nunique(),**v.to_dict(),**ci))
for n,rows in [('timescale',duration),('oracle_check',oracle),('workload_matched',work),('final_statistics',final),('leave_floor_out',loo)]:
 d=pd.DataFrame(rows);d.to_csv(P/(n+'.csv'),index=False);print(n);print(d.round(3).to_string(index=False))
