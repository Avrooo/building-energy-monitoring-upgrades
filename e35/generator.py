import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd,zipfile,tarfile,io
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
P=Path(__file__).parent; ROOT=P.parent
EL=pd.read_csv(ROOT/'phase1/audit.csv',index_col=0).query('eligible').index.tolist()
def loadfloor(year,f):
 name=f'{year}Floor{f}.csv';z=zipfile.ZipFile(ROOT/(name+'.zip'));cols=pd.read_csv(z.open(name),nrows=0).columns;d=pd.read_csv(z.open(name),usecols=[c for c in cols if c=='Date' or c.endswith('(kW)')]);d['Date']=pd.to_datetime(d.Date,format='%Y-%m-%d %H:%M:%S',errors='coerce');return d.dropna(subset=['Date']).set_index('Date').sort_index()
def prepare():
 dest=P/'enernoc_input';dest.mkdir(exist_ok=True)
 with tarfile.open(ROOT/'csv-only.tar.gz','r:gz') as a:
  for m in a:
   if m.isfile() and m.name.startswith('csv/') and m.name.endswith('.csv'):
    name=Path(m.name).name;(dest/name).write_bytes(a.extractfile(m).read())
 return sorted(dest.glob('*.csv'))
def notify(s,t,gap):
 hits=[];last=-1000000
 for j in np.flatnonzero(s>t):
  if j-last>=gap:hits.append(j);last=j
 return np.asarray(hits,dtype=int)
def threshold(s,m,days):
 a=s[np.isfinite(s)]
 if len(a)==0:return np.inf
 for t in np.r_[np.unique(np.quantile(a,np.linspace(.5,1,501))),np.inf]:
  if len(notify(s,t,60//m))<=.5*days:return t
 return np.inf

def task(x):
 family,id=x;native=5 if family=='EnerNOC' else 1
 if family=='EnerNOC':
  f=P/'enernoc_input'/f'{id}.csv';d=pd.read_csv(f,parse_dates=['dttm_utc']);v=pd.to_numeric(d.value,errors='coerce')*12;v=v.where((d.estimated==0)&d.anomaly.isna()&(v>=0));D=pd.DataFrame({'site':v.to_numpy()},index=d.dttm_utc).groupby(level=0).first().reindex(pd.date_range('2012-01-01','2012-12-31 23:55',freq='5min'));tr_end='2012-04-01';cal_end='2012-05-01';eval_start=cal_end;days=30
 else:
  f=int(id);D=loadfloor(2019,f);D=D.reindex(pd.date_range('2019-01-01','2019-12-31 23:59',freq='min'))
  if f==1:
   D=pd.concat([loadfloor(2018,1).loc[:'2018-10-31'],D.loc['2019-03-01':]]);tr_end='2018-10-01';cal_end='2018-11-01';eval_start='2019-03-01';days=31
  else:tr_end='2019-04-01';cal_end='2019-05-01';eval_start=cal_end;days=30
 D=D.where(D>=0);train=D[D.index<tr_end];q=train.quantile(.95);limits=pd.concat([5*q,2*train.quantile(.999),pd.Series(1.,index=q.index)],axis=1).max(axis=1);C=D.where(D.le(limits));CT=C.loc[eval_start:];N=len(CT);ix=CT.index;assert len(ix) and ix.is_unique and np.all(np.diff(ix.asi8)==native*60*10**9)
 ch=EL if family=='CU' and int(id)==1 else list(q.index[(train.notna().mean()>=.85)&(q>=.1)]);audit=[];rows=[];alarms=[];seed=20261206+int(id)+(1000 if family=='EnerNOC' else 0);rng=np.random.default_rng(seed)
 for c in D:
  audit.append((family,id,c,float(train[c].notna().mean()),float(q[c]),float(CT[c].notna().mean()),c in ch))
 if not ch:return rows,alarms,audit
 perhour=60//native;bad={c:np.r_[0,np.cumsum(~CT[c].notna().to_numpy().reshape(-1,perhour).all(1))] for c in D};months=ix.to_period('M').astype(str).to_numpy();day=ix.day.to_numpy();E={c:[] for c in ch}
 def ok(c,s,d):return bad[c][(s+d-1)//perhour+1]==bad[c][s//perhour]
 def add(c,s,d,shape,mag,p,group,peer=''):
  cum=np.r_[0,np.cumsum(p)*native/60];E[c].append((len(E[c]),int(s),d,shape,mag,cum,group,peer))
 def starts(c,d,margin=0):
  a=np.arange(margin,N-d+1-margin);return a[ok(c,a,d)&(months[a]==months[a+d-1])]
 corr_all=train[ch].corr() if family=='CU' else None
 for c in ch:
  for dur in [5,15,30,60,180,360,720,1440]:
   d=dur//native;ss=starts(c,d)
   if len(ss)<4:continue
   for shape in ['step','ramp','intermittent']:
    v={'step':np.ones(d),'ramp':(np.arange(d)+.5)/d,'intermittent':(np.arange(d)*native//5%2==0).astype(float)}[shape]
    for mag in [.25,.5,1.]:
     for s in rng.choice(ss,4,replace=False):add(c,s,d,shape,mag,v*mag*q[c],'original')
  if family=='EnerNOC':continue
  peers=[x for x in ch if x!=c];corr=corr_all[c] if peers else pd.Series(dtype=float);peer=max(peers,key=lambda x:abs(corr[x]) if np.isfinite(corr[x]) else -1) if peers else None
  y=CT[c].to_numpy();high=pd.Series(y).rolling(15,min_periods=15).median().shift(1).to_numpy();low=pd.Series(y).rolling(15,min_periods=15).median().shift(-14).to_numpy()
  for d in [15,60,180,720]:
   ss=starts(c,d,15)
   if not len(ss):continue
   for mag in [.25,.5]:
    for rep in range(3):
     s=int(rng.choice(ss));p=mag*np.maximum(0,y[s:s+d])*(.5+np.arange(d)/max(d-1,1))*(1+.2*np.sin(np.arange(d)*.35))
     if p.sum()>0:add(c,s,d,'irregular_load',mag,p,'stress')
     s=int(rng.choice(ss));add(c,s,d,'cycling',mag,mag*q[c]*(np.arange(d)%10<3),'stress')
     cand=ss[(high[ss]>.3*q[c])&(low[ss]<.5*high[ss])]
     if len(cand):
      s=int(rng.choice(cand));p=mag*np.maximum(high[s]-y[s:s+d],0)
      if p.sum()>0:add(c,s,d,'shutdown_extension',mag,p,'stress')
     if peer:
      cand=ss[ok(peer,ss,d)]
      if len(cand):
       s=int(rng.choice(cand));p=np.full(d,mag*q[c]);add(c,s,d,'common_step',mag,p,'paired_single',peer);add(c,s,d,'common_step',mag,p,'paired_correlated',peer)
 return E,native
