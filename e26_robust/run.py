import sys
from pathlib import Path
P=Path(__file__).parent
sys.path.insert(0,str(P.parent/'phase3_e26'))
import run as B
import numpy as np,pandas as pd
from scipy.signal import lfilter
from sklearn.ensemble import HistGradientBoostingRegressor
from concurrent.futures import ProcessPoolExecutor

def filt(x,m,prior=0.):
 a=1-2**(-m/60);return lfilter([a],[1,-(1-a)],np.nan_to_num(x,nan=0.),zi=[(1-a)*prior])[0]
def threshold(s,m):
 for t in np.r_[np.unique(np.quantile(s[np.isfinite(s)],np.linspace(.5,1,501))),np.inf]:
  if len(B.notify(s,t,60//m))<=15.5:return t
 return np.inf
def quota(s,t,m):
 n=1440//m;last=-1000000;count=0;mo=0;hits=[]
 for j in np.flatnonzero(s>t):
  mm=int(j>=31*n)
  if mm!=mo:mo=mm;count=0
  if j-last>=60//m and count<int(np.floor(.5*((j-mm*31*n)//n+1))):hits.append(j);last=j;count+=1
 return np.array(hits,dtype=int)
def work(task):
 m,c=task;a=B.C.resample(f'{m}min').mean().where(B.C.resample(f'{m}min').count()==m);idx=a.index;minute=idx.hour*60+idx.minute;X=np.column_stack([np.sin(2*np.pi*minute/1440),np.cos(2*np.pi*minute/1440),idx.dayofweek]);ca=(idx>='2018-10-01')&(idx<'2018-11-01');te=idx>='2019-01-01';y=a[c];tr=(idx<'2018-10-01')&y.notna();other=a.drop(columns=c);peerX=np.column_stack([X,other.to_numpy()]);models=[];rs=[];preds=[];cent=[];scale=[]
 for xx in [X,peerX]:
  mod=HistGradientBoostingRegressor(loss='quantile',quantile=.9,max_iter=55,max_leaf_nodes=15,random_state=1).fit(xx[tr],y[tr]);pred=mod.predict(xx);r=y.to_numpy()-pred;models.append(mod);rs.append(r);preds.append(pred);cent.append(np.nanmedian(r[ca]));scale.append(max(np.nanquantile(r[ca],.95)-cent[-1],1e-6))
 z=[(r-mu)/sc for r,mu,sc in zip(rs,cent,scale)];zc=[v[ca] for v in z];zt=[v[te] for v in z];fc=np.maximum(*zc);ft=np.maximum(*zt);ec=filt(fc,m);et=filt(ft,m);mu=np.nanmedian(ec[np.isfinite(fc)]);sc=max(np.nanquantile(ec[np.isfinite(fc)],.95)-mu,1e-6);cal=[rs[0][ca],rs[1][ca],fc,np.where(np.isfinite(fc),np.maximum(fc,(ec-mu)/sc),np.nan)];test=[rs[0][te],rs[1][te],ft,np.where(np.isfinite(ft),np.maximum(ft,(et-mu)/sc),np.nan)]
 names=['calendar_quantile','peer_quantile','fusion','fusion_ewma'];ts=[B.TH.loc[(m,c,k,.5)] for k in names[:2]]+[threshold(v,m) for v in cal[2:]];bgs=[quota(v,t,m) for v,t in zip(test,ts)];n=1440//m;mo0=31*n;rows=[];aud=[]
 for name,t,bg in zip(names,ts,bgs):
  for mo,days in [(0,31),(1,28)]:
   count=int(np.sum((bg>=mo*mo0)&(bg<(mo0 if mo==0 else len(ft)))));assert count<=int(.5*days);aud.append((m,c,name,mo,count,t))
 for e in B.E[B.E.channel==c].itertuples():
  s=e.start_min;dur=e.duration
  if s<31*1440 and s+dur>31*1440:continue
  cum=B.PRO[e.event];bins=np.arange(s//m,(s+dur-1)//m+1);l=np.clip(bins*m-s,0,dur);r=np.clip((bins+1)*m-s,0,dur);delta=(cum[r]-cum[l])*60/m;first=bins[np.flatnonzero(delta>1e-12)[0]];diff=delta.copy()
  if e.group=='paired_correlated':
   arr=peerX[te][bins].copy();arr[:,3+other.columns.get_loc(e.peer)]+=delta*B.q[e.peer]/B.q[c];diff+=preds[1][te][bins]-models[1].predict(arr)
  f=np.maximum(zt[0][bins]+delta/scale[0],zt[1][bins]+diff/scale[1]);ew=filt(f,m,et[bins[0]-1] if bins[0] else 0.);pert=[test[0][bins]+delta,test[1][bins]+diff,f,np.where(np.isfinite(f),np.maximum(f,(ew-mu)/sc),np.nan)]
  for name,t,bg,v in zip(names,ts,bgs,pert):
   k=np.searchsorted(bg,bins[0]);last=bg[k-1] if k else -1000000;mo=int(bins[0]>=mo0);count=k-np.searchsorted(bg,mo*mo0);hits=[]
   for j in np.flatnonzero(v>t):
    bb=bins[j];day=(bb-mo*mo0)//n+1
    if bb-last>=60//m and count<int(np.floor(.5*day)):hits.append(bb);last=bb;count+=1
   hits=np.array(hits,dtype=int);new=hits[(~np.isin(hits,bg))&(delta[hits-bins[0]]>1e-12)];energy=e.energy
   def rem(b):return max(0.,energy-cum[np.clip((b+1)*m-s,0,dur)]) if b is not None else 0.
   def fa(h):
    h=h[(h>=first)&(h<=bins[-1])];return h[0] if len(h) else None
   gross=rem(new[0] if len(new) else None);net=rem(fa(hits))-rem(fa(bg));oracle=rem(first);assert gross<=oracle+1e-8 and net<=oracle+1e-8
   rows.append((e.event,m,c,name,e.group,e.duration,e.shape,s//1440,energy,gross,net,oracle))
 return rows,aud
if __name__=='__main__':
 rows=[];aud=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for i,(r,a) in enumerate(pool.map(work,[(m,c) for m in [30,60] for c in B.channels])):rows.extend(r);aud.extend(a);print(i+1,flush=True)
 pd.DataFrame(rows,columns=['event','interval','channel','method','group','duration','shape','day','energy','actionable','net','oracle']).to_csv(P/'events.csv.gz',index=False)
 pd.DataFrame(aud,columns=['interval','channel','method','month','notifications','threshold']).to_csv(P/'alarms.csv',index=False)
