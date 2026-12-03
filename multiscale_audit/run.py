import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd,zipfile,tarfile,io
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
OUT=Path(__file__).parent; ROOT=OUT.parent; P=ROOT/"final_validation"
TH=pd.read_csv(ROOT/'phase3_e26/threshold_source.csv.gz').query('cooldown==60').drop_duplicates(['interval','channel','method','budget']).set_index(['interval','channel','method','budget']).threshold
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
 for m in [60]:
  binsize=m//native;a=C.resample(f'{m}min').mean().where(C.resample(f'{m}min').count()==binsize);idx=a.index;minute=idx.hour*60+idx.minute;X=np.column_stack([np.sin(2*np.pi*minute/1440),np.cos(2*np.pi*minute/1440),idx.dayofweek]);ca=(idx>=tr_end)&(idx<cal_end);te=idx>=eval_start;ti=idx[te];test_ids=np.flatnonzero(te);tm=ti.to_period('M').astype(str).to_numpy();td=ti.day.to_numpy();monthstart=np.r_[0,np.flatnonzero(tm[1:]!=tm[:-1])+1];month_ix=np.searchsorted(monthstart,np.arange(len(ti)),side='right')-1
  for c in ch:
   if not E[c]:continue
   y=a[c];tr=(idx<tr_end)&y.notna();other=a.drop(columns=c);XX=np.column_stack([X,other.to_numpy()]);models={};rs={};pred={};cent={};scale={};names=['calendar_mean','calendar_quantile'] if family=='EnerNOC' else ['calendar_quantile','peer_quantile','fusion']
   for name in names[:2]:
    xx=XX if name.startswith('peer') else X;quant=name.endswith('quantile');model=HGB(loss='quantile' if quant else 'squared_error',quantile=.9 if quant else None,max_iter=55,max_leaf_nodes=15,random_state=1).fit(xx[tr],y[tr]);p=model.predict(xx);r=y.to_numpy()-p;models[name]=model;rs[name]=r;pred[name]=p;cent[name]=np.nanmedian(r[ca]);scale[name]=max(np.nanquantile(r[ca],.95)-cent[name],1e-6)
   if family=='CU':rs['fusion']=np.maximum(*[(rs[n]-cent[n])/scale[n] for n in names[:2]])
   base_names=names[:2]; extras={}; win=3
   def roll(v):
    v=np.asarray(v);o=np.full(len(v),np.nan)
    if len(v)>=win:o[win-1:]=np.lib.stride_tricks.sliding_window_view(v,win).mean(axis=-1)
    return o
   def normfit(v):
    finite=v[np.isfinite(v)]
    if not len(finite):return 0.,1.
    mu=np.median(finite);return mu,max(np.quantile(finite,.95)-mu,1e-6)
   for n in base_names:
    cv=roll(rs[n][ca]);mu,sc=normfit(cv);extras[n]=(mu,sc)
   def multi(n,v,rv):
    mu,sc=extras[n];z=(v-cent[n])/scale[n];return np.where(np.isfinite(v),np.fmax(z,(rv-mu)/sc),np.nan)
   extra_names=['mean_multi','quantile_multi'] if family=='EnerNOC' else ['peer_multi','fusion_multi']
   cal_multi={n:multi(n,rs[n][ca],roll(rs[n][ca])) for n in base_names}
   te_multi={n:multi(n,rs[n][te],roll(rs[n][te])) for n in base_names}
   def combine(v):
    if family=='EnerNOC':return dict(zip(extra_names,[v[n] for n in base_names]))
    return dict(zip(extra_names,[v[base_names[1]],np.maximum(v[base_names[0]],v[base_names[1]])]))
   extra_cal=combine(cal_multi);extra_test=combine(te_multi)
   for n in extra_names:
    rs[n]=np.full(len(idx),np.nan);rs[n][ca]=extra_cal[n];rs[n][te]=extra_test[n]
   names+=extra_names
   ts={};bg={}
   for name in names:
    t=TH.loc[(m,c,name,.5)] if family=='CU' and int(id)==1 and name in base_names else threshold(rs[name][ca],m,days);ts[name]=t;last=-1000000;count=0;mo=-1;hits=[]
    for j in np.flatnonzero(rs[name][te]>t):
     if month_ix[j]!=mo:mo=month_ix[j];count=0
     if j-last>=60//m and count<int(np.floor(.5*td[j])):hits.append(j);last=j;count+=1
    h=np.array(hits,dtype=int);bg[name]=h
    for mm,start in enumerate(monthstart):
     stop=monthstart[mm+1] if mm+1<len(monthstart) else len(ti);n=np.sum((h>=start)&(h<stop));cap=int(np.floor(.5*td[stop-1]));assert n<=cap;alarms.append((family,id,c,m,name,tm[start],int(n),cap,int(td[stop-1]),float(t)))
   for eid,s,d,shape,mag,cum,group,peer in E[c]:
    bins=np.arange(s//binsize,(s+d-1)//binsize+1);l=np.clip(bins*binsize-s,0,d);r=np.clip((bins+1)*binsize-s,0,d);delta=(cum[r]-cum[l])*60/m;first=bins[np.flatnonzero(delta>1e-12)[0]];diff=delta.copy()
    if group=='paired_correlated':
     arr=XX[test_ids[bins]].copy();arr[:,3+other.columns.get_loc(peer)]+=delta*q[peer]/q[c];diff+=pred['peer_quantile'][test_ids[bins]]-models['peer_quantile'].predict(arr)
    vals={n:rs[n][test_ids[bins]]+(diff if n.startswith('peer') else delta) for n in names[:2]}
    if family=='CU':vals['fusion']=np.maximum(*[(vals[n]-cent[n])/scale[n] for n in names[:2]])
    multi_pert={}
    for n in base_names:
     start=bins[0];prefix=rs[n][test_ids[max(0,start-win+1):start]];v=vals[n];rv=roll(np.r_[prefix,v])[-len(v):];multi_pert[n]=multi(n,v,rv)
    vals.update(combine(multi_pert))
    energy=cum[-1]
    def rem(b):return max(0.,energy-cum[np.clip((b+1)*binsize-s,0,d)]) if b is not None else 0.
    def fa(h):
     h=h[(h>=first)&(h<=bins[-1])];return h[0] if len(h) else None
    for name in names:
     h=bg[name];k=np.searchsorted(h,bins[0]);last=h[k-1] if k else -1000000;mo=month_ix[bins[0]];count=k-np.searchsorted(h,monthstart[mo]);hits=[]
     for j in np.flatnonzero(vals[name]>ts[name]):
      bb=bins[j]
      if bb-last>=60//m and count<int(np.floor(.5*td[bb])):hits.append(bb);last=bb;count+=1
     hits=np.array(hits,dtype=int);new=hits[(~np.isin(hits,h))&(delta[hits-bins[0]]>1e-12)];gross=rem(new[0] if len(new) else None);net=rem(fa(hits))-rem(fa(h));oracle=rem(first);assert gross<=oracle+1e-8 and net<=oracle+1e-8
     rows.append((family,id,c,eid,m,name,group,d*native,shape,mag,s*native//1440,energy,energy if len(new) else 0.,gross,net,oracle))
 return rows,alarms,audit
if __name__=='__main__':
 sites=sorted((P/"enernoc_input").glob("*.csv")) or prepare();tasks=[('EnerNOC',sites[i].stem) for i in np.linspace(0,len(sites)-1,20,dtype=int)]+[('CU',str(f)) for f in [1,2,5]];out=OUT/'parts';out.mkdir(exist_ok=True)
 import concurrent.futures as cf
 cols=['family','unit','channel','event','interval','method','group','duration','shape','magnitude','day','energy','captured','actionable','net','oracle'];ac=['family','unit','channel','interval','method','month','notifications','cap','days','threshold'];qc=['family','unit','channel','training_coverage','q95','evaluation_coverage','eligible']
 with ProcessPoolExecutor(max_workers=6) as pool:
  futures={pool.submit(task,t):t for t in tasks if not (out/("_".join(t)+"_audit.csv")).exists()}
  for f in cf.as_completed(futures):
   t=futures[f]
   try:
    r,a,q=f.result();tag='_'.join(t);pd.DataFrame(r,columns=cols).to_csv(out/(tag+'_events.csv.gz'),index=False);pd.DataFrame(a,columns=ac).to_csv(out/(tag+'_alarms.csv'),index=False);pd.DataFrame(q,columns=qc).to_csv(out/(tag+'_audit.csv'),index=False);print(t,len(r),len(a),flush=True)
   except Exception as e:print('ERROR',t,repr(e),flush=True)
