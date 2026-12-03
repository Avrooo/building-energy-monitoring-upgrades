from pathlib import Path
import itertools as it
import numpy as np,pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
P=Path(__file__).parent; S=P.parent/'phase2'
e=pd.read_csv(S/'events.csv');e['day']=e.start_min//1440;e['regime']=np.where(e.duration<=60,'short','long')
r=pd.read_csv(S/'detail.csv.gz').query('cooldown==60').merge(e[['event','day','regime','group']],on='event',validate='many_to_one');a=pd.read_csv(S/'daily_alarms.csv.gz').query('cooldown==60')
groups=['original','paired_single','paired_correlated','stress'];channels=sorted(a.channel.unique());methods=['median','calendar_mean','calendar_quantile','peer_mean','peer_quantile'];intervals=[5,15,30,60];lags=[0,5,15,30];keys=list(it.product(intervals,methods,[.1,.25,.5,1.]));K=len(keys);C=len(channels);G=len(groups);ki={x:i for i,x in enumerate(keys)};ci={x:i for i,x in enumerate(channels)};gi={x:i for i,x in enumerate(groups)}
for df in [r,a]:df['k']=[ki[x] for x in zip(df.interval,df.method,df.budget)];df['c']=df.channel.map(ci)
r['g']=r.group.map(gi);cols=['energy']+[f'{v}{l}' for v in ['actionable','net','oracle'] for l in lags];res={};rates={};stats={}
for label,start,n in [('design',0,30),('eval',30,31)]:
 z=np.zeros((K,C,n));aa=a[a.day.between(start,start+n-1)];z[aa.k,aa.c,aa.day-start]=aa.notifications;assert len(aa)==K*C*n
 rng=np.random.default_rng(20261202+start);ix=(rng.integers(n,size=(500,int(np.ceil(n/7)),1))+np.arange(7))%n;w=np.stack([np.bincount(x,minlength=n) for x in ix.reshape(500,-1)[:,:n]])
 br=np.einsum('kcd,bd->bkc',z,w)/n;rates[label]=(z.mean(2),np.quantile(br.max(2),.95,axis=0))
 for reg in ['short','long']:
  x=np.zeros((K,C,G,n,len(cols)));v=r[r.day.between(start,start+n-1)&(r.regime==reg)].groupby(['k','c','g','day'])[cols].sum().reset_index();x[v.k,v.c,v.g,v.day-start]=v[cols].to_numpy();tot=x.sum(3);res[label,reg]=tot
  y=x.sum(1);b=np.einsum('kgdv,bd->bkgv',y,w);rat=b[:,:,:,1:]/np.maximum(b[:,:,:,0,None],1e-15);assert (b[:,:,:,0]>0).all();stats[label,reg]=(tot.sum(1)[:,:,1:]/tot.sum(1)[:,:,0,None],np.quantile(rat,.05,axis=0),np.quantile(rat,.95,axis=0))
rows=[];diag=[];loo=[];ids=np.arange(K);m=np.array([k[0] for k in keys]);method=np.array([k[1] for k in keys]);dr,dh=rates['design'];tr,th=rates['eval'];dmax=dr.max(1);tmax=tr.max(1)
def pick(ok,score,rate):
 q=ids[ok];return int(sorted(q,key=lambda i:(-m[i],-score[i],rate[i],i))[0]) if len(q) else -1
def assess(sel,reg,l,eta,alpha):
 if sel is None:return (False,False,False,False,np.nan,np.nan,np.nan,np.nan,np.nan,np.nan)
 sel=np.array(sel);t=res['eval',reg][sel,np.arange(C)].sum(0);p=t[:,1+l]/t[:,0];net=t[:,5+l]/t[:,0];rr=tr[sel,np.arange(C)];return (True,bool(p[0]>=eta and rr.mean()<=alpha),bool(p[0]>=eta and rr.max()<=alpha),bool(p.min()>=eta and rr.max()<=alpha),p[0],p.min(),net.min(),rr.mean(),rr.max(),int(m[sel[0]]))
def portfolio(reg,l,eta,alpha,only=None):
 for interval in (intervals[::-1] if only is None else [only]):
  q=ids[m==interval];x=res['design',reg][q];E=x[0,:,:,0].sum(0);assert np.allclose(x[:,:,:,0],x[0,:,:,0]);allowed=(dr[q]<=alpha).T.reshape(-1);nc=len(q);nv=C*nc+1
  if not allowed.reshape(C,nc).any(1).all():continue
  eq=np.zeros((C,nv))
  for c in range(C):eq[c,c*nc:(c+1)*nc]=1
  co=x[:,:,:,1+l].transpose(1,0,2).reshape(-1,G)/E;mat=np.column_stack([co.T,-np.ones(G)]);obj=np.r_[np.zeros(nv-1),-1.]
  result=milp(obj,integrality=np.r_[np.ones(nv-1),0],bounds=Bounds(np.r_[np.zeros(nv-1),eta],np.r_[allowed.astype(float),1.]),constraints=[LinearConstraint(eq,1,1),LinearConstraint(mat,0,np.inf)],options={'time_limit':3.})
  if result.success:return q[result.x[:-1].reshape(C,nc).argmax(1)]
 return None
for reg,l,eta,alpha in it.product(['short','long'],range(4),[.3,.5,.7,.9],[.1,.25,.5,1.]):
 d,dl,du=stats['design',reg];t,tl,tu=stats['eval',reg];p=d[:,:,l];low=dl[:,:,l];qmin=p.min(1);qlow=low.min(1);avg=p.mean(1)
 policies={'original_individual':(p[:,0],dmax),'group_average':(avg,dmax),'worst_group':(qmin,dmax),'worst_group_uncertainty':(qlow,dh)}
 for name,(score,rate) in policies.items():
  k=pick((score>=eta)&(rate<=alpha),score,rate);sel=None if k<0 else np.repeat(k,C);rows.append((reg,lags[l],eta,alpha,name,*assess(sel,reg,l,eta,alpha),'' if sel is None else str(k)))
 sel=portfolio(reg,l,eta,alpha);rows.append((reg,lags[l],eta,alpha,'circuit_portfolio',*assess(sel,reg,l,eta,alpha),'' if sel is None else ';'.join(map(str,sel))))
 for hold in range(G):
  gs=[g for g in range(G) if g!=hold];scr=p[:,gs].min(1);k=pick((scr>=eta)&(dmax<=alpha),scr,dmax);ko=pick((p[:,0]>=eta)&(dmax<=alpha),p[:,0],dmax)
  for name,j in [('leave_group_out',k),('original_only',ko)]:
   if name=='original_only' and hold==0:continue
   loo.append((reg,lags[l],eta,alpha,groups[hold],name,j>=0,bool(j>=0 and t[j,hold,l]>=eta and tmax[j]<=alpha),np.nan if j<0 else t[j,hold,l]))
 for interval in intervals:
  cur=ki[interval,'peer_quantile',1.];mask=m==interval
  for name,score,rate in [('original_individual',p[:,0],dmax),('worst_group',qmin,dmax),('worst_group_uncertainty',qlow,dh)]:
   if score[cur]>=eta and rate[cur]<=alpha:label='retain';j=cur
   else:
    j=pick(mask&(score>=eta)&(rate<=alpha),score,rate);label='abstain' if j<0 else 'retune' if method[j]==method[cur] else 'switch_detector'
   diag.append((reg,lags[l],eta,alpha,interval,name,label,j,*assess(None if j<0 else np.repeat(j,C),reg,l,eta,alpha)))
headers=['selected','original_avg_success','original_individual_success','all_group_success','original_energy','worst_energy','worst_net','mean_rate','max_rate','interval'];D=pd.DataFrame(rows,columns=['regime','lag','target','alarm_budget','policy']+headers+['configuration'])
old=pd.read_csv(S/'decisions.csv');oldrows=[]
for row in old[old.strategy.isin(['B3_actionable','B4_robust','P_oracle'])].itertuples():
 j=ki[(int(row.interval),row.method,row.cal_budget)] if row.selected else -1;oldrows.append((row.regime,row.lag,row.target,row.alarm_budget,row.strategy,*assess(None if j<0 else np.repeat(j,C),row.regime,lags.index(row.lag),row.target,row.alarm_budget),'' if j<0 else str(j)))
D=pd.concat([D,pd.DataFrame(oldrows,columns=D.columns)],ignore_index=True);D.to_csv(P/'decisions.csv',index=False);summary=D.groupby('policy')[headers[:4]].sum();summary['queries']=128;summary['success_given_selection']=summary.all_group_success/summary.selected.replace(0,np.nan);summary['net_all_group_success']=D.assign(ok=(D.worst_net>=D.target)&(D.max_rate<=D.alarm_budget)).groupby('policy').ok.sum();summary.to_csv(P/'summary.csv');print(summary.to_string())
L=pd.DataFrame(loo,columns=['regime','lag','target','alarm_budget','held_group','policy','selected','success','held_energy']);L.to_csv(P/'leave_group_out.csv',index=False);print(L.groupby(['policy','held_group'])[['selected','success']].sum())
U=pd.DataFrame(diag,columns=['regime','lag','target','alarm_budget','current_interval','policy','decision','config']+headers);U.to_csv(P/'diagnosis.csv',index=False);print(U.groupby(['policy','decision'])[['selected','original_avg_success','all_group_success']].sum())
origdiag=pd.read_csv(S/'diagnosis.csv');conf=pd.read_csv(S/'configurations.csv');orig=[]
for row in origdiag[origdiag.decision=='tested_same_meter_alternative'].itertuples():
 f=conf[(conf.period=='design')&(conf.population=='original')&(conf.cooldown==60)&(conf.regime==row.regime)&(conf.lag==row.lag)&(conf.interval==row.current_interval)&(conf.actionable_lo>=row.target)&(conf.rate_hi<=row.alarm_budget)].copy();f['order']=f.method.map({x:i for i,x in enumerate(methods)});p=f.sort_values(['interval','rate','actionable','order','budget'],ascending=[False,True,False,True,True]).iloc[0];j=ki[p.interval,p.method,p.budget];orig.append((row.regime,row.lag,row.target,row.alarm_budget,row.current_interval,'phase2_original','retune' if p.method=='peer_quantile' else 'switch_detector',j,*assess(np.repeat(j,C),row.regime,lags.index(row.lag),row.target,row.alarm_budget)))
O=pd.DataFrame(orig,columns=U.columns);O.to_csv(P/'original_alternatives.csv',index=False);print(O.groupby('decision')[['selected','original_avg_success','all_group_success']].sum());pd.DataFrame(keys,columns=['interval','method','budget']).to_csv(P/'configuration_key.csv',index_label='config');pd.DataFrame({'channel':channels}).to_csv(P/'channel_key.csv',index=False);print('done')
