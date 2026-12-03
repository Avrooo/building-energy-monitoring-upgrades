from pathlib import Path
import numpy as np,pandas as pd,itertools
P=Path(__file__).resolve().parent; S=P.parent/'phase2'
e=pd.read_csv(S/'events.csv');e['date']=pd.to_datetime(e.start);e['period']=np.where(e.date.dt.month==11,'Nov','Dec');e['day']=e.date.dt.day-1;e['regime']=np.where(e.duration<=60,'short','long')
r=pd.read_csv(S/'detail.csv.gz');r=r[r.cooldown==60].merge(e[['event','period','day','group','regime']],on='event',validate='many_to_one'); a=pd.read_csv(S/'daily_alarms.csv.gz');a=a[a.cooldown==60].copy();a['period']=np.where(a.day<30,'Nov','Dec');rates=a.groupby(['period','interval','method','budget','channel']).notifications.mean(); channels=sorted(r.channel.unique());print('channels',len(channels))
r=r[r.period=='Dec']; store={k:g.set_index('event').sort_index() for k,g in r.groupby(['interval','method','budget','channel'])};rng=np.random.default_rng(12122); starts=rng.integers(0,31,(1000,5)); days=((starts[:,:,None]+np.arange(7))%31).reshape(1000,-1)[:,:31];W=np.array([np.bincount(x,minlength=31) for x in days]); rows=[]; audits=[]
for (base,up),(coarse,fine),cap in itertools.product([('calendar_mean','calendar_quantile'),('calendar_quantile','peer_quantile')],[(60,30),(30,15),(15,5)],[.1,.25,.5,1]):
 arms=[(coarse,base),(fine,base),(coarse,up),(fine,up)]; choices=[]; allrates=[]; key=dict(base=base,upgrade=up,coarse=coarse,fine=fine,cap=cap)
 for m,method in arms:
  policy=[]; vals=[]
  for c in channels:
   candidates=[(abs(rates.loc[('Nov',m,method,b,c)]-.5*cap),b) for b in [.1,.25,.5,1] if rates.loc[('Nov',m,method,b,c)]<=.75*cap+1e-10]
   b=min(candidates)[1] if candidates else None;policy.append(b);v=rates.loc[('Dec',m,method,b,c)] if b is not None else np.nan;vals.append(v)
   audits.append(dict(**key,interval=m,method=method,channel=c,chosen=b,nov_rate=rates.loc[('Nov',m,method,b,c)] if b is not None else np.nan,dec_rate=v))
  choices.append(policy);allrates.append(vals)
 ar=np.array(allrates); valid=np.isfinite(ar).all(); compliance=valid and ar.max()<=cap+1e-10;match=compliance and np.ptp(ar,axis=0).max()<=max(.05,.2*cap)+1e-10
 if not valid:
  rows.append(dict(**key,available=False,compliance=False,match=False));continue
 gs=[pd.concat([store[(m,method,b,c)] for c,b in zip(channels,pol)]).sort_index() for (m,method),pol in zip(arms,choices)];assert all(g.index.equals(gs[0].index) for g in gs)
 for group,regime,lag in itertools.product(e.group.unique(),['short','long'],[0,15]):
  ix=(gs[0].group==group)&(gs[0].regime==regime);g=[x.loc[ix] for x in gs];en=g[0].energy.to_numpy();n=len(en);day=g[0].day.to_numpy();o=dict(**key,available=True,compliance=compliance,match=match,maxrate=ar.max(),maxspread=np.ptp(ar,axis=0).max(),meanrate=ar.mean(),population=group,regime=regime,lag=lag,n=n)
  for metric in ['recall','energy_recall','actionable','net']:
   if metric=='recall': arr=np.array([x.detected.to_numpy(float) for x in g]);den=np.ones(n)
   elif metric=='energy_recall':arr=np.array([x.detected.to_numpy(float)*en for x in g]);den=en
   else:arr=np.array([x[f'{metric}{lag}'].to_numpy() for x in g]);den=en
   v=100*arr.sum(1)/den.sum();d=arr[1]-arr[2];num=W@np.bincount(day,weights=d,minlength=31);bot=W@np.bincount(day,weights=den,minlength=31);lo,hi=np.quantile(100*num[bot>0]/bot[bot>0],[.025,.975]);o.update({f'{metric}_{label}':value for label,value in zip(['base','meter','detector','both'],v)});o.update({f'{metric}_diff':v[1]-v[2],f'{metric}_lo':lo,f'{metric}_hi':hi})
  ac,rc,nc=[o[f'{x}_diff'] for x in ['actionable','recall','net']];o['reversal']=ac*rc<0 and min(abs(ac),abs(rc))>=5;o['strong']=o['reversal'] and ((o['actionable_lo']>0 and o['recall_hi']<0) or(o['actionable_hi']<0 and o['recall_lo']>0)) and ac*nc>0;o['regret']=abs(ac) if ac*rc<0 else 0.;o['meter_supported']=ac>=5 and o['actionable_lo']>0;o['detector_supported']=ac<=-5 and o['actionable_hi']<0
  # exact two-factor decomposition A=E*timeliness, where E=energy recall; percentage units
  E1,E2=o['energy_recall_meter']/100,o['energy_recall_detector']/100;A1,A2=o['actionable_meter']/100,o['actionable_detector']/100
  if E1>0 and E2>0:
   T1,T2=A1/E1,A2/E2;o['energy_capture_component']=100*(E1-E2)*(T1+T2)/2;o['timeliness_component']=100*(T1-T2)*(E1+E2)/2;assert abs(o['energy_capture_component']+o['timeliness_component']-ac)<1e-8
  rows.append(o)
f=pd.DataFrame(rows);f.to_csv(P/'comparisons.csv',index=False);pd.DataFrame(audits).to_csv(P/'policy_audit.csv',index=False)
keys=['base','upgrade','coarse','fine','cap'];print(f.groupby(keys)[['available','compliance','match']].first().to_string());g=f[f.available];print('available cells',len(g));
for name,h in [('all',g),('compliant',g[g.compliance]),('matched',g[g.match])]:
 h=h[h.lag==0];print(name,len(h),h[['reversal','strong','meter_supported','detector_supported']].sum().to_dict(), 'regret',h.regret.mean());print(h.loc[h.reversal,['base','coarse','cap','population','regime','recall_diff','actionable_diff','actionable_lo','actionable_hi','compliance','match']].to_string(index=False))
