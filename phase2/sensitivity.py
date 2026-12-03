from pathlib import Path
import pandas as pd,numpy as np,itertools as it
P=Path(__file__).parent
S=pd.read_csv(P/'configurations.csv');C=pd.read_csv(P/'decisions.csv');Q=S.query("cooldown==60 and population=='original'");D=Q.query("period=='design'");T=Q.query("period=='evaluation'");order=['median','calendar_mean','calendar_quantile','peer_mean','peer_quantile'];out=[]
for reg,lag,eta,alpha in it.product(['short','long'],[0,5,15,30],[.3,.5,.7,.9],[.1,.25,.5,1.]):
 d=D[(D.regime==reg)&(D.lag==lag)].copy();t=T[(T.regime==reg)&(T.lag==lag)]
 for name,metric,rate in [('aggregate_point','actionable','rate'),('individual_point','actionable','max_circuit_rate'),('individual_energy_bound','actionable_lo','max_circuit_rate')]:
  f=d[(d[metric]>=eta)&(d[rate]<=alpha)].copy();f['order']=f.method.map({x:i for i,x in enumerate(order)});f=f.sort_values(['interval',rate,'actionable','order','budget'],ascending=[False,True,False,True,True])
  if not len(f):out.append((reg,lag,eta,alpha,name,False,False,False,False));continue
  p=f.iloc[0];v=t[(t.interval==p.interval)&(t.method==p.method)&(t.budget==p.budget)].iloc[0];out.append((reg,lag,eta,alpha,name,True,v.actionable>=eta,v.rate<=alpha,v.max_circuit_rate<=alpha))
Z=pd.DataFrame(out,columns=['regime','lag','target','budget','policy','selected','energy_pass','aggregate_pass','individual_pass']);Z['all_circuit_success']=Z.energy_pass&Z.individual_pass;Z.to_csv(P/'individual_workload_sensitivity.csv',index=False);print(Z.groupby('policy')[['selected','energy_pass','aggregate_pass','individual_pass','all_circuit_success']].sum().to_string())
# Transfer selected fixed configs to different synthetic populations on December backgrounds. Not independent buildings.
X=C[C.selected].merge(S.query("period=='evaluation' and population!='original' and cooldown==60"),left_on=['interval','method','cal_budget','lag','regime'],right_on=['interval','method','budget','lag','regime'],suffixes=('','_stress'))
X['stress_pass']=(X.actionable>=X.target)&(X.rate<=X.alarm_budget);X['stress_net_pass']=(X.net>=X.target)&(X.rate<=X.alarm_budget);Y=X.groupby(['strategy','population'])[['stress_pass','stress_net_pass']].agg(['sum','count']);Y.to_csv(P/'scenario_transfer.csv');print(Y.to_string())
