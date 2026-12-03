import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd,zipfile
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).parent
D=pd.read_csv(zipfile.ZipFile(P.parent/'2018Floor1.csv.zip').open('2018Floor1.csv'),parse_dates=['Date']).set_index('Date').sort_index();D=D.where(D>=0)
train=D.loc[:'2018-09-30'];T=D.loc['2018-11-01':];N=len(T);channels=pd.read_csv(P.parent/'phase1/audit.csv',index_col=0).query('eligible').index.tolist();q=train.quantile(.95);limits=pd.concat([5*q,2*train.quantile(.999),pd.Series(1.,index=q.index)],axis=1).max(axis=1);C=D.where(D.le(limits));CT=C.loc['2018-11-01':];rng=np.random.default_rng(20261204)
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
for r in pd.read_csv(P.parent/'phase1/events.csv').itertuples():
 c=r.channel;s=r.start_min;d=r.duration
 if not ok(c,s,d):continue
 v={'step':np.ones(d),'ramp':(np.arange(d)+.5)/d,'intermittent':(np.arange(d)//5%2==0).astype(float)}[r.shape];add(c,s,d,r.shape,r.magnitude,v*r.peak_kw,'original')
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
 variant,m,c=task[:3];matched=len(task)>3;d=D if variant=='raw' else C;a=d.resample(f'{m}min').mean().where(d.resample(f'{m}min').count()==m);idx=a.index;minute=idx.hour*60+idx.minute;slots=idx.dayofweek*1440+minute;X=np.column_stack([np.sin(2*np.pi*minute/1440),np.cos(2*np.pi*minute/1440),idx.dayofweek]);ca=(idx>='2018-10-01')&(idx<'2018-11-01');te=idx>='2018-11-01';gap=60//m;y=a[c];tr=(idx<'2018-10-01')&y.notna();other=a.drop(columns=c);peerX=np.column_stack([X,other.to_numpy()]);testX=peerX[te];daybins=1440//m;prepared=[]
 for e in E[E.channel==c].itertuples():
  s=e.start_min;dur=e.duration;cum=PRO[e.event];bins=np.arange(s//m,(s+dur-1)//m+1);l=np.clip(bins*m-s,0,dur);r=np.clip((bins+1)*m-s,0,dur);delta=(cum[r]-cum[l])*60/m;first=bins[np.flatnonzero(delta>1e-12)[0]];od=(first+1)*m-s;oracle=e.energy-cum[min(dur,od)];prepared.append((e,cum,bins,delta,first,oracle))
 rows=[];alarms=[]
 for method in ['median','calendar_mean','calendar_quantile','peer_mean','peer_quantile']:
  if method=='median':pred=pd.Series(y[tr].to_numpy(),index=slots[tr]).groupby(level=0).median().reindex(slots).to_numpy()
  else:
   xx=peerX if method.startswith('peer') else X;quant=method.endswith('quantile');model=HistGradientBoostingRegressor(loss='quantile' if quant else 'squared_error',quantile=.9 if quant else None,max_iter=55,max_leaf_nodes=15,random_state=1).fit(xx[tr],y[tr]);pred=model.predict(xx)
  res=y.to_numpy()-pred;rc=res[ca];rt=res[te];pt=pred[te];pert={};mats=[];ids=[];sizes=[]
  if method.startswith('peer'):
   for e,cum,bins,delta,first,oracle in prepared:
    if e.group!='paired_correlated':continue
    arr=testX[bins].copy();arr[:,3+other.columns.get_loc(e.peer)]+=delta*q[e.peer]/q[c];mats.append(arr);ids.append(e.event);sizes.append(len(bins))
   if mats:pert=dict(zip(ids,np.split(model.predict(np.vstack(mats)),np.cumsum(sizes)[:-1])))
  standard=choose(rc,1,31,gap);conservative=max([choose(rc,.75,31,gap)]+[choose(rc[i*daybins:(i+7)*daybins],1,7,gap) for i in range(25)])
  for policy,t in ([(f'matched_dev_{b:g}',choose(rt,b,61,gap)) for b in [.5,1,2]] if matched else [('standard',standard),('conservative',conservative)]):
   both=notify(np.r_[rc,rt],t,gap)-len(rc);bg=both[both>=0];mask=np.zeros(len(rt),bool);mask[bg]=True;daily=np.bincount(bg//daybins,minlength=61);weekly=np.convolve(daily,np.ones(7),mode='valid');alarms.append((variant,m,c,method,policy,t,len(notify(rc,t,gap))/31,len(bg)/61,weekly.max()/7,(weekly>7).mean(),np.isfinite(rt).mean()))
   for e,cum,bins,delta,first,oracle in prepared:
    diff=delta if e.event not in pert else delta+pt[bins]-pert[e.event];hits=replay(rt,bins,diff,t,gap,both);new=hits[(~mask[hits])&(delta[hits-bins[0]]>1e-12)];s=e.start_min;dur=e.duration;energy=e.energy
    def rem(b,lag=0):return max(0.,energy-cum[np.clip((b+1)*m-s+lag,0,dur)]) if b is not None else 0.
    def first_after(h):
     h=h[h>=first];return h[0] if len(h) else None
    b=new[0] if len(new) else None;ab=first_after(hits);bb=first_after(bg[(bg>=first)&(bg<=bins[-1])]);A=rem(b);net=rem(ab)-rem(bb);strict=A if not mask[bins].any() else 0.
    assert A<=oracle+1e-8 and rem(ab)<=oracle+1e-8
    rows.append((e.event,variant,m,method,policy,energy,oracle,energy-oracle,oracle-A,A,rem(b,5),rem(b,15),rem(b,30),strict,net,rem(ab),rem(bb),b is not None))
 return rows,alarms
if __name__=='__main__':
 qc=pd.DataFrame({'q95_train':q,'q999_train':train.quantile(.999),'flag_limit':limits,'flags_all':(D>limits).sum(),'flags_train':(train>limits).sum(),'flags_dev':(T>limits).sum(),'raw_max':D.max(),'masked_max':C.max()});qc.to_csv(P/'qc.csv');E.to_csv(P/'events.csv',index=False);print('events',E.groupby('group').size().to_dict(),flush=True)
 for k in range(2000):
  rt=rng.normal(size=100);t=.5;gap=int(rng.integers(1,15));b=notify(rt,t,gap);s=int(rng.integers(0,80));bins=np.arange(s,s+20);p=rng.normal(size=20);rr=rt.copy();rr[bins]+=p;full=notify(rr,t,gap);assert np.array_equal(replay(rt,bins,p,t,gap,b),full[(full>=s)&(full<s+20)])
 print('replay checks passed',flush=True)
 tasks=[(v,m,c) for v in ['raw','masked'] for m in [5,15,30,60] for c in channels];rows=[];al=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for j,(r,a) in enumerate(pool.map(work,tasks)):
   rows.extend(r);al.extend(a);print(j+1,len(tasks),flush=True)
 R=pd.DataFrame(rows,columns=['event','variant','interval','method','policy','energy','oracle','meter_loss','detector_loss','actionable','actionable5','actionable15','actionable30','strict','net','any_injected','any_background','detected']).merge(E.drop(columns='energy'),on='event');A=pd.DataFrame(al,columns=['variant','interval','channel','method','policy','threshold','cal_rate','dev_rate','max_week_rate','fraction_weeks_over','valid_fraction']);A.to_csv(P/'alarms.csv',index=False);R.to_csv(P/'detail.csv.gz',index=False);assert np.max(abs(R.energy-R.meter_loss-R.detector_loss-R.actionable))<1e-8
 R['regime']=np.where(R.duration<=60,'short','long');metrics=['oracle','meter_loss','detector_loss','actionable','actionable5','actionable15','actionable30','strict','net','any_injected','any_background']
 def summary(df,keys):
  z=df.groupby(keys)[['energy']+metrics].sum();z[metrics]=z[metrics].div(z.energy,axis=0);z['n']=df.groupby(keys).size();return z.reset_index()
 keys=['variant','interval','method','policy','regime'];summary(R[R.group=='original'],keys).to_csv(P/'summary.csv',index=False);summary(R[R.group!='original'],keys+['group','shape']).to_csv(P/'stress.csv',index=False);summary(R[R.group=='original'],keys+['channel']).to_csv(P/'channel.csv',index=False)
 S=R.query("group=='original' and variant=='masked' and method=='peer_quantile' and policy=='conservative'").copy();S['day']=(S.start-T.index[0]).dt.days;out=[]
 for block in [3,7,14]:
  br=np.random.default_rng(20261205+block);ix=(br.integers(0,61,size=(1000,int(np.ceil(61/block)),1))+np.arange(block))%61;ix=ix.reshape(1000,-1)[:,:61];w=np.stack([np.bincount(i,minlength=61) for i in ix])
  for reg,g in S.groupby('regime'):
   vs={}
   for m,h in g.groupby('interval'):
    z=h.groupby('day')[['energy','actionable','meter_loss','detector_loss','net']].sum().reindex(range(61),fill_value=0);v=(w@z.to_numpy());v=v[:,1:]/v[:,[0]];vs[m]=v
    for name,arr in [('actionable',v[:,0]),('meter_minus_detector',v[:,1]-v[:,2]),('net',v[:,3])]:out.append((block,reg,m,name,*np.quantile(arr,[.025,.5,.975])))
   out.append((block,reg,60,'fine_minus_coarse',*np.quantile(vs[5][:,0]-vs[60][:,0],[.025,.5,.975])))
 pd.DataFrame(out,columns=['block_days','regime','interval','metric','lo','median','hi']).to_csv(P/'bootstrap.csv',index=False);print('COMPLETE',len(R),flush=True)
