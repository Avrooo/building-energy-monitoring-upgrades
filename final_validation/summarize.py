import pandas as pd,numpy as np
from pathlib import Path
P=Path(__file__).parent;parts=P/'parts'
E=pd.concat([pd.read_csv(p,dtype={'unit':str}) for p in parts.glob('*events.csv.gz')],ignore_index=True);A=pd.concat([pd.read_csv(p,dtype={'unit':str}) for p in parts.glob('*alarms.csv')],ignore_index=True);Q=pd.concat([pd.read_csv(p,dtype={'unit':str}) for p in parts.glob('*audit.csv')],ignore_index=True)
E['regime']=np.where(E.duration<=60,'short','long');E['study']=np.where(E.family=='EnerNOC','E29',np.where(E.unit=='1','E27','E28'));A['study']=np.where(A.family=='EnerNOC','E29',np.where(A.unit=='1','E27','E28'));Q['study']=np.where(Q.family=='EnerNOC','E29',np.where(Q.unit=='1','E27','E28'))
A['compliant']=A.notifications<=A.cap;assert A.compliant.all();A.to_csv(P/'alarm_audit.csv',index=False);Q.to_csv(P/'data_audit.csv',index=False)
cols=['study','unit','group','regime','interval','method'];g=E.groupby(cols).agg(n=('event','size'),energy=('energy','sum'),actionable=('actionable','sum'),net=('net','sum'),captured=('captured','sum'),oracle=('oracle','sum')).reset_index();g['actionable_pct']=100*g.actionable/g.energy;g['net_pct']=100*g.net/g.energy;g['capture_pct']=100*g.captured/g.energy;g['timeliness_pct']=100*g.actionable/g.captured.replace(0,np.nan);g['oracle_pct']=100*g.oracle/g.energy;g.to_csv(P/'unit_results.csv',index=False)
# paired event comparisons, no aggregation of absolute energy across anonymized sites
records=[];pools=[];rng=np.random.default_rng(20261207)
for study in ['E27','E28','E29']:
 S=E[E.study==study];base='calendar_mean' if study=='E29' else 'calendar_quantile';candidates=['calendar_quantile'] if study=='E29' else ['peer_quantile','fusion']
 for (group,regime),G in S.groupby(['group','regime']):
  for cand in candidates:
   ids=['unit','channel','event','day'];x=G.pivot(index=ids,columns=['interval','method'],values=['energy','actionable','net','captured','oracle']);cfg=[(60,base),(30,base),(60,cand),(30,cand)];x=x.dropna(subset=[('actionable',*c) for c in cfg]);z=pd.DataFrame(index=x.index);z['energy']=x['energy'][cfg[0]];z['oracle60']=x['oracle'][cfg[0]];z['oracle30']=x['oracle'][cfg[1]]
   for name,c in zip(['baseline','meter','detector','both'],cfg):
    for v in ['actionable','net','captured']:z[name+'_'+v]=x[v][c]
   z=z.reset_index();z['diff']=z.meter_actionable-z.detector_actionable;z['netdiff']=z.meter_net-z.detector_net
   def calc(t):
    en=t.energy.sum();r={n:100*t[n+'_actionable'].sum()/en for n in ['baseline','meter','detector','both']};r.update(meter_advantage=r['meter']-r['detector'],net_advantage=100*t.netdiff.sum()/en)
    c1=t.meter_captured.sum()/en;c2=t.detector_captured.sum()/en;t1=t.meter_actionable.sum()/t.meter_captured.sum() if t.meter_captured.sum()>0 else 0;t2=t.detector_actionable.sum()/t.detector_captured.sum() if t.detector_captured.sum()>0 else 0;r.update(capture_component=100*(c1-c2)*(t1+t2)/2,timeliness_component=100*(t1-t2)*(c1+c2)/2);return r
   unit=pd.DataFrame([dict(unit=u,**calc(t)) for u,t in z.groupby('unit')]);
   for _,r in unit.iterrows():records.append(dict(study=study,group=group,regime=regime,candidate=cand,**r.to_dict()))
   if study=='E29':
    r=unit.drop(columns='unit').mean().to_dict();v=unit.meter_advantage.to_numpy();b=rng.choice(v,size=(1000,len(v)),replace=True).mean(1);lo,hi=np.quantile(b,[.025,.975]);nunits=len(v)
   elif study=='E27':
    r=calc(z);days=306;day=z.groupby('day')[['diff','energy']].sum().reindex(range(days),fill_value=0).to_numpy();ix=(rng.integers(0,days,size=(1000,int(np.ceil(days/7)),1))+np.arange(7))%days;bs=day[ix.reshape(1000,-1)[:,:days]].sum(1);lo,hi=np.quantile(100*bs[:,0]/bs[:,1],[.025,.975]);nunits=1
   else:
    r=unit.drop(columns='unit').mean().to_dict();lo=hi=np.nan;nunits=len(unit)
   pools.append(dict(study=study,group=group,regime=regime,candidate=cand,events=len(z),units=nunits,lo=lo,hi=hi,positive_units=int((unit.meter_advantage>0).sum()),negative_units=int((unit.meter_advantage<0).sum()),**r))
pd.DataFrame(records).to_csv(P/'unit_comparisons.csv',index=False);S=pd.DataFrame(pools);S.to_csv(P/'comparison_summary.csv',index=False)
print('EVENTS',len(E),E.groupby('study').size().to_dict());print('ALARM',A.groupby('study').size().to_dict());print('CIRCUITS',E[['study','unit','channel']].drop_duplicates().groupby('study').size().to_dict());print('SCENARIOS',E[['study','unit','channel','event']].drop_duplicates().groupby('study').size().to_dict());print(S.round(3).to_string(index=False));print('WORKLOAD');a=A.groupby(['study','interval','method'])[['notifications','days']].sum();print((a.notifications/a.days).round(3));print(Q.groupby('study').eligible.agg(['count','sum']))
