from pathlib import Path
import itertools as it
import numpy as np,pandas as pd
P=Path(__file__).parent
E=pd.read_csv(P/'events.csv'); E['day']=E.start_min//1440;E['regime']=np.where(E.duration<=60,'short','long');E['population']=np.where(E.group=='original','original',np.where(E.group=='stress','stress',E.group))
R=pd.read_csv(P/'detail.csv.gz').merge(E[['event','day','regime','population']],on='event',validate='many_to_one');R['det_energy']=R.energy*R.detected
A=pd.read_csv(P/'daily_alarms.csv.gz');K=['interval','method','cooldown','budget'];lags=[0,5,15,30];cols=['energy','detected','det_energy']+[f'{x}{l}' for l in lags for x in ['oracle','actionable','net']];out=[];work=[]
for period,start,n in [('design',0,30),('evaluation',30,31)]:
 rng=np.random.default_rng(20261207+start);ix=(rng.integers(0,n,size=(500,int(np.ceil(n/7)),1))+np.arange(7))%n;ix=ix.reshape(500,-1)[:,:n];w=np.stack([np.bincount(i,minlength=n) for i in ix]);days=np.arange(start,start+n)
 aa=A[A.day.isin(days)]
 for k,g in aa.groupby(K):
  d=g.groupby('day').notifications.sum().reindex(days,fill_value=0).to_numpy()/g.channel.nunique();br=w@d/n;rates=g.groupby('channel').notifications.sum()/n
  maxweek=g.sort_values('day').groupby('channel').notifications.apply(lambda x:x.rolling(7).sum().max()/7)
  work.append((period,*k,d.mean(),np.quantile(br,.95),rates.max(),int((rates>k[-1]).sum()),maxweek.max()))
 rr=R[R.day.isin(days)]
 for k,g in rr.groupby(K+['population','regime']):
  z=g.groupby('day')[cols].sum().reindex(days,fill_value=0).to_numpy(float);tot=z.sum(axis=0);bt=w@z
  for l in lags:
   j=cols.index(f'oracle{l}');rat=tot[j:j+3]/tot[0];bs=bt[:,j:j+3]/np.maximum(bt[:,0,None],1e-12);valid=bt[:,0]>0;lo,hi=np.quantile(bs[valid],[.05,.95],axis=0);out.append((period,*k,l,len(g),tot[0],tot[1]/len(g),tot[2]/tot[0],*rat,*lo,*hi))
W=pd.DataFrame(work,columns=['period']+K+['rate','rate_hi','max_circuit_rate','circuits_over_nominal','max_week_rate']);W.to_csv(P/'workload.csv',index=False)
S=pd.DataFrame(out,columns=['period']+K+['population','regime','lag','n','energy','event_recall','energy_recall','oracle','actionable','net','oracle_lo','actionable_lo','net_lo','oracle_hi','actionable_hi','net_hi']).merge(W,on=['period']+K,validate='many_to_one');S.to_csv(P/'configurations.csv',index=False)
# Main finite-grid decision analysis. B4 and proposed share identical feasibility whenever bounds are ordered.
Q=S.query("cooldown==60 and population=='original'");D=Q.query("period=='design'");T=Q.query("period=='evaluation'");order=['median','calendar_mean','calendar_quantile','peer_mean','peer_quantile']; strategies=['B1_event','B2_energy','B3_actionable','B4_robust','P_oracle'];records=[];screen=[];diag=[]
def pick(d,metric,rate,eta,alpha):
 f=d[(d[metric]>=eta)&(d[rate]<=alpha)].copy()
 if not len(f):return None
 f['order']=f.method.map({x:i for i,x in enumerate(order)});return f.sort_values(['interval','rate','actionable','order','budget'],ascending=[False,True,False,True,True]).iloc[0]
for reg,lag,eta,alpha in it.product(['short','long'],lags,[.3,.5,.7,.9],[.1,.25,.5,1.]):
 d=D[(D.regime==reg)&(D.lag==lag)];t=T[(T.regime==reg)&(T.lag==lag)];d=d.copy(); oracle=d.groupby('interval').oracle_hi.first();bad=oracle[oracle<eta].index.tolist();evaloracle=t.groupby('interval').oracle.first();truef=t[(t.actionable>=eta)&(t.rate<=alpha)];best=max(truef.interval,default=0)
 screen.append((reg,lag,eta,alpha,len(bad),len(bad)*5*8,sum(evaloracle.loc[m]>=eta for m in bad),sum(m in set(truef.interval) for m in bad),best))
 for strategy,metric,rate in [('B1_event','event_recall','rate'),('B2_energy','energy_recall','rate'),('B3_actionable','actionable','rate'),('B4_robust','actionable_lo','rate_hi'),('P_oracle','actionable_lo','rate_hi')]:
  dd=d[~d.interval.isin(bad)] if strategy=='P_oracle' else d;p=pick(dd,metric,rate,eta,alpha)
  if p is None:records.append((reg,lag,eta,alpha,strategy,False,np.nan,'',np.nan,np.nan,np.nan,np.nan,np.nan,False,False,False,best,False,False));continue
  test=t[(t.interval==p.interval)&(t.method==p.method)&(t.budget==p.budget)].iloc[0];success=test.actionable>=eta and test.rate<=alpha
  records.append((reg,lag,eta,alpha,strategy,True,p.interval,p.method,p.budget,test.actionable,test.rate,test.max_circuit_rate,test.net,test.actionable>=eta,test.rate<=alpha,success,best,success and p.interval<best,test.net>=eta and test.rate<=alpha))
 # Upgrade diagnosis with baseline peer quantile, conservative 1/day calibration policy
 for m in [5,15,30,60]:
  cur=d[(d.interval==m)&(d.method=='peer_quantile')&(d.budget==1)].iloc[0];ct=t[(t.interval==m)&(t.method=='peer_quantile')&(t.budget==1)].iloc[0]
  alts=d[d.interval==m]; feasible=alts[(alts.actionable_lo>=eta)&(alts.rate_hi<=alpha)];et=t[t.interval==m];etf=et[(et.actionable>=eta)&(et.rate<=alpha)]
  if cur.oracle_hi<eta: label='meter_or_response_required'
  elif cur.actionable_lo>=eta and cur.rate_hi<=alpha:label='retain'
  elif len(feasible): label='tested_same_meter_alternative'
  elif cur.actionable_lo>=eta and cur.rate_hi>alpha:label='workload_recalibration_or_abstain'
  else:label='unresolved_detector_or_workload'
  if label=='meter_or_response_required':consistent=ct.oracle<eta
  elif label=='retain':consistent=ct.actionable>=eta and ct.rate<=alpha
  elif label=='tested_same_meter_alternative':
   p=pick(feasible,'actionable_lo','rate_hi',eta,alpha);v=et[(et.method==p.method)&(et.budget==p.budget)].iloc[0];consistent=v.actionable>=eta and v.rate<=alpha
  else:consistent=np.nan
  diag.append((reg,lag,eta,alpha,m,label,cur.oracle_hi,cur.actionable,cur.rate,ct.oracle,ct.actionable,ct.rate,len(etf)>0,consistent))
C=pd.DataFrame(records,columns=['regime','lag','target','alarm_budget','strategy','selected','interval','method','cal_budget','eval_actionable','eval_rate','eval_max_circuit_rate','eval_net','energy_pass','workload_pass','success','best_eval_interval','unnecessarily_fine','net_success']);C.to_csv(P/'decisions.csv',index=False)
F=pd.DataFrame(screen,columns=['regime','lag','target','alarm_budget','screened_intervals','avoided_fit_instances','oracle_possible_in_eval','screened_but_tested_feasible','best_eval_interval']);F.to_csv(P/'screening.csv',index=False)
G=pd.DataFrame(diag,columns=['regime','lag','target','alarm_budget','current_interval','decision','design_oracle_hi','design_actionable','design_rate','eval_oracle','eval_actionable','eval_rate','eval_same_meter_feasible','consistent']);G.to_csv(P/'diagnosis.csv',index=False)
sumrows=[]
for (strat,reg),g in C.assign(all_regime='all').groupby(['strategy','all_regime']):
 s=g[g.selected];sumrows.append((strat,reg,len(g),len(s),g.success.sum(),g.net_success.sum(),int((s.energy_pass==False).sum()),int((s.workload_pass==False).sum()),int(s.unnecessarily_fine.sum()),int((~g.selected&(g.best_eval_interval>0)).sum())))
for (strat,reg),g in C.groupby(['strategy','regime']):
 s=g[g.selected];sumrows.append((strat,reg,len(g),len(s),g.success.sum(),g.net_success.sum(),int((s.energy_pass==False).sum()),int((s.workload_pass==False).sum()),int(s.unnecessarily_fine.sum()),int((~g.selected&(g.best_eval_interval>0)).sum())))
H=pd.DataFrame(sumrows,columns=['strategy','regime','queries','selected','success','net_success','energy_violations','workload_violations','unnecessarily_fine','missed_feasible']);H.to_csv(P/'decision_summary.csv',index=False)
# deterministic check: same robust recommendations with or without screen
b=C.query("strategy=='B4_robust'").reset_index(drop=True);p=C.query("strategy=='P_oracle'").reset_index(drop=True);assert b[['selected','interval','method','cal_budget']].equals(p[['selected','interval','method','cal_budget']]);assert (R[[f'actionable{l}' for l in lags]].to_numpy()<=R[[f'oracle{l}' for l in lags]].to_numpy()+1e-8).all()
print('DETAIL',len(R),'config',len(S),'decisions',len(C));print(H[H.regime=='all'].to_string(index=False));print('SCREEN',F.groupby('regime')[['screened_intervals','avoided_fit_instances','oracle_possible_in_eval','screened_but_tested_feasible']].sum());print('DIAG',G.groupby('decision').consistent.value_counts(dropna=False));print('completed')
