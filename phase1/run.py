import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import pandas as pd,numpy as np,zipfile
from sklearn.ensemble import HistGradientBoostingRegressor
p=Path(__file__).parent
rng=np.random.default_rng(20261202)
z=zipfile.ZipFile(p.parent/'2018Floor1.csv.zip'); d=pd.read_csv(z.open('2018Floor1.csv'),parse_dates=['Date']).set_index('Date').sort_index(); d=d.where(d>=0)
assert d.index.is_unique and (np.diff(d.index.asi8)==60_000_000_000).all()
train=d.loc[:'2018-09-30']; test=d.loc['2018-11-01':]; audit=pd.DataFrame({'coverage_all':d.notna().mean(),'coverage_train':train.notna().mean(),'q95_train':train.quantile(.95),'max_all':d.max(),'coverage_dev':test.notna().mean()}); audit['eligible']=(audit.coverage_train>=.85)&(audit.q95_train>=.1); audit.to_csv(p/'audit.csv'); channels=audit.index[audit.eligible].tolist(); print(audit,flush=True)
# numerical oracle check
checks=[]
for m in [5,15,30,60]:
 for dur in [5,15,30,60,180,360,720,1440]:
  analytic=1-m/(2*dur) if m<=dur else dur/(2*m); waits=(np.arange(10000)+.5)*m/10000; numeric=np.maximum(0,dur-waits).mean()/dur; discrete=np.maximum(0,dur-np.arange(1,m+1)).mean()/dur
  checks.append((m,dur,analytic,numeric,discrete,abs(analytic-numeric)))
pd.DataFrame(checks,columns=['interval','duration','continuous','numerical','discrete_minute','abs_error']).to_csv(p/'oracle_check.csv',index=False)
# scenario arrays
N=len(test); eventlist=[]; profiles={}; per={}; start0=test.index[0]
for c in channels:
 valid=test[c].notna().to_numpy().reshape(-1,60).all(1); bad=np.r_[0,np.cumsum(~valid)]; per[c]=[]
 for dur in [5,15,30,60,180,360,720,1440]:
  starts=np.arange(N-dur+1); ok=(bad[(starts+dur-1)//60+1]-bad[starts//60])==0; starts=starts[ok]
  for shape in ['step','ramp','intermittent']:
   shapevals={'step':np.ones(dur),'ramp':(np.arange(dur)+.5)/dur,'intermittent':(np.arange(dur)//5%2==0).astype(float)}[shape]
   for mag in [.25,.5,1.]:
    amp=mag*audit.loc[c,'q95_train']
    for s in rng.choice(starts,4,replace=False):
     eid=len(eventlist); prof=shapevals*amp; cum=np.r_[0,np.cumsum(prof)/60]; energy=cum[-1]; eventlist.append((eid,c,int(s),start0+pd.Timedelta(minutes=int(s)),dur,shape,mag,amp,energy)); profiles[eid]=cum; per[c].append((eid,int(s),dur,energy))
events=pd.DataFrame(eventlist,columns=['event','channel','start_min','start','duration','shape','magnitude','peak_kw','energy']);events.to_csv(p/'events.csv',index=False);print('events',len(events),flush=True)
# greedy causal notifications, fixed cooldown; threshold selection with monotonic counts

def notify(scores,t,gap):
 ix=np.flatnonzero(scores>t); out=[]; last=-gap
 for i in ix:
  if i-last>=gap: out.append(i);last=i
 return np.array(out,dtype=int)
def choose(scores,budget,days,gap):
 vals=np.unique(np.r_[np.quantile(scores[np.isfinite(scores)],np.linspace(.5,1,501)),np.inf]); lo=0;hi=len(vals)-1
 while lo<hi:
  mid=(lo+hi)//2
  if len(notify(scores,vals[mid],gap))<=budget*days:hi=mid
  else:lo=mid+1
 return vals[lo]
rows=[]; alarms=[]
for m in [5,15,30,60]:
 a=d.resample(f'{m}min').mean().where(d.resample(f'{m}min').count()==m); idx=a.index; minute=idx.hour*60+idx.minute; slots=idx.dayofweek*1440+minute; X=np.column_stack([np.sin(2*np.pi*minute/1440),np.cos(2*np.pi*minute/1440),idx.dayofweek]); ca=(idx>='2018-10-01')&(idx<'2018-11-01'); te=idx>='2018-11-01'; gap=60//m
 for c in channels:
  y=a[c]; tr=(idx<'2018-10-01')&y.notna()
  # precompute affected bin perturbations, true energy remaining
  prepared=[]
  for eid,s,dur,E in per[c]:
   cum=profiles[eid]; bins=np.arange(s//m,(s+dur-1)//m+1); l=np.clip(bins*m-s,0,dur); r=np.clip((bins+1)*m-s,0,dur); delta=(cum[r]-cum[l])*60/m; b=bins[np.flatnonzero(delta>0)[0]]; oracle_delay=(b+1)*m-s; oracle=E-cum[min(dur,oracle_delay)]; prepared.append((eid,s,dur,E,cum,bins,delta,oracle_delay,oracle))
  for method in ['median','calendar','peer_quantile']:
   if method=='median':
    hist=pd.Series(y[tr].to_numpy(),index=slots[tr]).groupby(level=0).median(); pred=hist.reindex(slots).to_numpy()
   else:
    xx=X if method=='calendar' else np.column_stack([X,a.drop(columns=c).to_numpy()]); model=HistGradientBoostingRegressor(loss='squared_error' if method=='calendar' else 'quantile',quantile=None if method=='calendar' else .9,max_iter=55,max_leaf_nodes=15,random_state=1).fit(xx[tr],y[tr]); pred=model.predict(xx)
   res=y.to_numpy()-pred; rc=res[ca]; rt=res[te]; configs=[('cal',b,choose(rc,b,31,gap)) for b in [.5,1,2]]+[('retrospective',1,choose(rt,1,61,gap))]
   for mode,budget,t in configs:
    # preserve cooldown state from October through boundary, calibration starts fresh
    both=notify(np.r_[rc,rt],t,gap)-len(rc); bg=both[both>=0]; mask=np.zeros(len(rt),bool);mask[bg]=True
    alarms.append((c,m,method,mode,budget,t,len(notify(rc,t,gap))/31,len(bg)/61,np.isfinite(rt).mean()))
    for eid,s,dur,E,cum,bins,delta,od,oracle in prepared:
     prev=np.searchsorted(both,bins[0])-1; last=both[prev] if prev>=0 else -gap; hits=[]
     for j in np.flatnonzero(rt[bins]+delta>t):
      b=bins[j]
      if b-last>=gap:
       last=b
       if not mask[b] and delta[j]>0: hits.append(b)
     delay=(hits[0]+1)*m-s if hits else -1; detected=bool(hits); strict=detected and not mask[bins].any()
     def remain(lag):return max(0.,E-cum[min(dur,delay+lag)]) if detected else 0.
     A=remain(0); assert A<=oracle+1e-8
     rows.append((eid,c,m,method,mode,budget,E,detected,strict,delay,od,oracle,E-oracle,oracle-A,A,remain(5),remain(15),remain(30),A if strict else 0.))
  print('done',m,c,flush=True)
cols=['event','channel','interval','method','mode','budget','energy','detected','strict','delay','oracle_delay','oracle','meter_loss','detector_loss','actionable','actionable5','actionable15','actionable30','strict_actionable']; r=pd.DataFrame(rows,columns=cols);r.to_csv(p/'detail.csv.gz',index=False); al=pd.DataFrame(alarms,columns=['channel','interval','method','mode','budget','threshold','cal_notifications_day','dev_notifications_day','valid_dev_bins']);al.to_csv(p/'alarms.csv',index=False)
assert np.max(np.abs(r.energy-r.meter_loss-r.detector_loss-r.actionable))<1e-8
r=r.merge(events[['event','start','duration','shape','magnitude']],on='event');r['detected_energy']=r.energy*r.detected
metrics=['oracle','meter_loss','detector_loss','actionable','actionable5','actionable15','actionable30','strict_actionable','detected_energy']
def summarize(r,keys):
 o=r.groupby(keys).agg(events=('event','size'),event_recall=('detected','mean'),energy=('energy','sum'),**{c:(c,'sum') for c in metrics}).reset_index();
 for c in metrics:o[c]=o[c]/o.energy
 return o
keys=['mode','budget','method','interval']; summary=summarize(r,keys); summary=summary.merge(al.groupby(keys)[['cal_notifications_day','dev_notifications_day']].mean().reset_index(),on=keys);summary.to_csv(p/'summary.csv',index=False)
sub=r[(r['mode']=='cal')&(r.budget==1)]; summarize(sub,['method','interval','duration']).to_csv(p/'duration.csv',index=False);summarize(sub,['method','interval','shape']).to_csv(p/'shape.csv',index=False);summarize(sub,['method','interval','channel']).to_csv(p/'channel.csv',index=False)
# equal duration group weighting (equal group energy), compare default
ss=summarize(sub,['method','interval','duration']);ss.groupby(['method','interval'])[metrics].mean().reset_index().to_csv(p/'equal_duration.csv',index=False)
# paired day-block bootstrap; day clusters by onset date
sub=sub.copy();sub['day']=sub.start.dt.normalize();days=pd.date_range('2018-11-01','2018-12-31'); weights=np.random.default_rng(20261203).multinomial(len(days),np.full(len(days),1/len(days)),1000); boots=[]
for (met,m),g in sub.groupby(['method','interval']):
 agg=g.groupby('day')[['energy','actionable','meter_loss','detector_loss']].sum().reindex(days,fill_value=0); vals=(weights@agg.iloc[:,1:].to_numpy())/(weights@agg.energy.to_numpy())[:,None];
 for j,metric in enumerate(['actionable','meter_loss','detector_loss']):boots.append((met,m,metric,*np.quantile(vals[:,j],[.025,.975])))
pd.DataFrame(boots,columns=['method','interval','metric','lo','hi']).to_csv(p/'bootstrap.csv',index=False)
print(summary[(summary.budget==1)&(summary.method=='peer_quantile')].to_string(index=False),flush=True)
