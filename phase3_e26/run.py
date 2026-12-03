import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd,zipfile
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).parent
TH=pd.read_csv(P/'threshold_source.csv.gz').query('cooldown==60').drop_duplicates(['interval','channel','method','budget']).set_index(['interval','channel','method','budget']).threshold
D18=pd.read_csv(zipfile.ZipFile(P.parent/'2018Floor1.csv.zip').open('2018Floor1.csv'),parse_dates=['Date']).set_index('Date').sort_index().loc[:'2018-10-31']; D19=pd.read_csv(zipfile.ZipFile(P.parent/'2019Floor1.csv.zip').open('2019Floor1.csv'),parse_dates=['Date']).set_index('Date').sort_index().loc['2019-01-01':'2019-02-28'];D=pd.concat([D18,D19]);D=D.where(D>=0)
train=D.loc[:'2018-09-30'];T=D.loc['2019-01-01':];N=len(T);assert N==59*1440 and T.index.is_unique and (np.diff(T.index.asi8)==60000000000).all();channels=pd.read_csv(P.parent/'phase1/audit.csv',index_col=0).query('eligible').index.tolist();q=train.quantile(.95);limits=pd.concat([5*q,2*train.quantile(.999),pd.Series(1.,index=q.index)],axis=1).max(axis=1);C=D.where(D.le(limits));CT=C.loc['2019-01-01':];rng=np.random.default_rng(20261205)
def notify(scores,t,gap,prior=-1000000):
 out=[];last=prior
 for i in np.flatnonzero(scores>t):
  if i-last>=gap:out.append(i);last=i
 return np.asarray(out,dtype=int)
def choose(scores,budget,days,gap):
 f=scores[np.isfinite(scores)]
 if not len(f):return np.inf
 vals=np.unique(np.r_[np.quantile(f,np.linspace(.5,1,501)),np.inf]);lo=0;hi=len(vals)-1
 while lo<hi:
  mid=(lo+hi)//2
  if len(notify(scores,vals[mid],gap))<=budget*days:hi=mid
  else:lo=mid+1
 return vals[lo]
bad={c:np.r_[0,np.cumsum(~CT[c].notna().to_numpy().reshape(-1,60).all(1))] for c in D.columns}
def ok(c,s,d):return bad[c][(s+d-1)//60+1]==bad[c][s//60]
EV=[];PRO={}
def add(c,s,d,shape,mag,prof,group,peer='',pair=-1):
 eid=len(EV);cum=np.r_[0,np.cumsum(prof)/60];PRO[eid]=cum;EV.append((eid,c,s,d,shape,mag,cum[-1],group,peer,pair));return eid
for c in channels:
 for d in [5,15,30,60,180,360,720,1440]:
  starts=np.arange(N-d+1);starts=starts[ok(c,starts,d)]; starts=starts[((starts<31*1440)&(starts+d<=31*1440))|(starts>=31*1440)]
  for shape in ['step','ramp','intermittent']:
   v={'step':np.ones(d),'ramp':(np.arange(d)+.5)/d,'intermittent':(np.arange(d)//5%2==0).astype(float)}[shape]
   for mag in [.25,.5,1.]:
    for s in rng.choice(starts,4,replace=False):add(c,int(s),d,shape,mag,v*mag*q[c],'original')
for c in channels:
 peers=[x for x in channels if x!=c];peer=max(peers,key=lambda x:abs(train[[c,x]].corr().iloc[0,1]) if np.isfinite(train[[c,x]].corr().iloc[0,1]) else -1)
 y=CT[c].to_numpy();high=pd.Series(y).rolling(15,min_periods=15).median().shift(1).to_numpy();low=pd.Series(y).rolling(15,min_periods=15).median().shift(-14).to_numpy()
 for d in [15,60,180,720]:
  starts=np.arange(15,N-d-15);starts=starts[ok(c,starts,d)]
  for mag in [.25,.5]:
   for rep in range(3):
    s=int(rng.choice(starts));v=np.maximum(0,y[s:s+d]);p=mag*v*(.5+np.arange(d)/max(d-1,1))*(1+.2*np.sin(np.arange(d)*.35))
    if p.sum()>0:add(c,s,d,'irregular_load',mag,p,'stress')
    s=int(rng.choice(starts));p=mag*q[c]*(np.arange(d)%10<3);add(c,s,d,'cycling',mag,p,'stress')
    candidates=starts[(high[starts]>.3*q[c])&(low[starts]<.5*high[starts])]
    if len(candidates):
     s=int(rng.choice(candidates));p=mag*np.maximum(high[s]-y[s:s+d],0)
     if p.sum()>0:add(c,s,d,'shutdown_extension',mag,p,'stress')
    candidates=starts[ok(peer,starts,d)]
    if len(candidates):
     s=int(rng.choice(candidates));p=np.full(d,mag*q[c]);eid=add(c,s,d,'common_step',mag,p,'paired_single',peer);add(c,s,d,'common_step',mag,p,'paired_correlated',peer,eid)
E=pd.DataFrame(EV,columns=['event','channel','start_min','duration','shape','magnitude','energy','group','peer','pair']);E['start']=T.index[0]+pd.to_timedelta(E.start_min,unit='m')
def replay(rt,bins,pert,t,gap,bg):
 k=np.searchsorted(bg,bins[0]);last=bg[k-1] if k else -1000000;hits=[]
 for j in np.flatnonzero(rt[bins]+pert>t):
  b=bins[j]
  if b-last>=gap:hits.append(b);last=b
 return np.array(hits,dtype=int)
def work(task):
 variant,m,c=task[:3];matched=len(task)>3;d=D if variant=='raw' else C;a=d.resample(f'{m}min').mean().where(d.resample(f'{m}min').count()==m);idx=a.index;minute=idx.hour*60+idx.minute;slots=idx.dayofweek*1440+minute;X=np.column_stack([np.sin(2*np.pi*minute/1440),np.cos(2*np.pi*minute/1440),idx.dayofweek]);ca=(idx>='2018-10-01')&(idx<'2018-11-01');te=idx>='2019-01-01';gap=60//m;y=a[c];tr=(idx<'2018-10-01')&y.notna();other=a.drop(columns=c);peerX=np.column_stack([X,other.to_numpy()]);testX=peerX[te];daybins=1440//m;prepared=[]
 for e in E[E.channel==c].itertuples():
  s=e.start_min;dur=e.duration;cum=PRO[e.event];bins=np.arange(s//m,(s+dur-1)//m+1);l=np.clip(bins*m-s,0,dur);r=np.clip((bins+1)*m-s,0,dur);delta=(cum[r]-cum[l])*60/m;first=bins[np.flatnonzero(delta>1e-12)[0]];od=(first+1)*m-s;oracle=e.energy-cum[min(dur,od)];prepared.append((e,cum,bins,delta,first,oracle))
 rows=[];alarms=[]
 for method in ['calendar_mean','calendar_quantile','peer_quantile']:
  if method=='median':pred=pd.Series(y[tr].to_numpy(),index=slots[tr]).groupby(level=0).median().reindex(slots).to_numpy()
  else:
   xx=peerX if method.startswith('peer') else X;quant=method.endswith('quantile');model=HistGradientBoostingRegressor(loss='quantile' if quant else 'squared_error',quantile=.9 if quant else None,max_iter=55,max_leaf_nodes=15,random_state=1).fit(xx[tr],y[tr]);pred=model.predict(xx)
  res=y.to_numpy()-pred;rc=res[ca];rt=res[te];pt=pred[te];pert={};mats=[];ids=[];sizes=[]
  if method.startswith('peer'):
   for e,cum,bins,delta,first,oracle in prepared:
    if e.group!='paired_correlated':continue
    arr=testX[bins].copy();arr[:,3+other.columns.get_loc(e.peer)]+=delta*q[e.peer]/q[c];mats.append(arr);ids.append(e.event);sizes.append(len(bins))
   if mats:pert=dict(zip(ids,np.split(model.predict(np.vstack(mats)),np.cumsum(sizes)[:-1])))
  for cooldown in [60]:
   gap=int(np.ceil(cooldown/m));daybins=1440//m
   for budget in [.1,.25,.5,1.]:
    t=TH.loc[(m,c,method,budget)];prev=np.array([],dtype=int);last=-1000000
    bg=[];count=0;mo=0;monthstart=31*daybins
    for j in np.flatnonzero(rt>t):
     mm=int(j>=monthstart)
     if mm!=mo:count=0;mo=mm
     day=(j-mm*monthstart)//daybins+1
     if j-last>=gap and count<int(np.floor(budget*day+1e-9)):
      bg.append(j);last=j;count+=1
    bg=np.array(bg,dtype=int);both=np.r_[prev,bg];mask=np.zeros(len(rt),bool);mask[bg]=True;daily=np.bincount(bg//daybins,minlength=59)
    assert daily[:31].sum()<=np.floor(31*budget+1e-9) and daily[31:].sum()<=np.floor(28*budget+1e-9)
    for day,count in enumerate(daily):alarms.append((m,c,method,cooldown,gap*m,budget,t,day,count,len(notify(rc,t,gap))/31))
    for e,cum,bins,delta,first,oracle in prepared:
     s=e.start_min;dur=e.duration
     if s<31*1440 and s+dur>31*1440:continue
     diff=delta if e.event not in pert else delta+pt[bins]-pert[e.event];k=np.searchsorted(both,bins[0]);last=both[k-1] if k else -1000000;mo=int(bins[0]>=monthstart);count=np.searchsorted(bg,bins[0])-np.searchsorted(bg,mo*monthstart);hits=[]
     for j in np.flatnonzero(rt[bins]+diff>t):
      bb=bins[j];day=(bb-mo*monthstart)//daybins+1
      if bb-last>=gap and count<int(np.floor(budget*day+1e-9)):
       hits.append(bb);last=bb;count+=1
     hits=np.array(hits,dtype=int);new=hits[(~mask[hits])&(delta[hits-bins[0]]>1e-12)];energy=e.energy
     def rem(b,lag=0):return max(0.,energy-cum[np.clip((b+1)*m-s+lag,0,dur)]) if b is not None else 0.
     def first_after(h):
      h=h[h>=first];return h[0] if len(h) else None
     b=new[0] if len(new) else None;ab=first_after(hits);bb=first_after(bg[(bg>=first)&(bg<=bins[-1])]);vals=[]
     for lag in [0,5,15,30]:
      O=rem(first,lag);A=rem(b,lag);net=rem(ab,lag)-rem(bb,lag);assert A<=O+1e-8 and net<=O+1e-8;vals.extend([O,A,net])
     rows.append((e.event,m,c,method,cooldown,budget,energy,b is not None,*vals))
 return rows,alarms

if __name__=='__main__':
 E.to_csv(P/'quota_events.csv',index=False)
 tasks=[('masked',m,c) for m in [5,15,30,60] for c in channels];rows=[];al=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for j,(r,a) in enumerate(pool.map(work,tasks)):
   rows.extend(r);al.extend(a);print(j+1,len(tasks),flush=True)
 R=pd.DataFrame(rows,columns=['event','interval','channel','method','cooldown','budget','energy','detected']+[f'{x}{lag}' for lag in [0,5,15,30] for x in ['oracle','actionable','net']]);R.to_csv(P/'quota_detail.csv.gz',index=False)
 A=pd.DataFrame(al,columns=['interval','channel','method','cooldown','actual_cooldown','budget','threshold','day','notifications','cal_rate']);A.to_csv(P/'quota_daily_alarms.csv.gz',index=False);print('COMPLETE',len(R),len(A),flush=True)
