import generator as g
import numpy as np,pandas as pd,zipfile,io
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).parent
PARTS=P.parent/'final_validation'/'parts'
DELAYS=[0,5,15,30,60]
def run(t):
 tag="_".join(t); dest=P/(tag+"_delay.csv.gz"); aud=P/(tag+"_audit.csv")
 if dest.exists() and aud.exists(): return pd.read_csv(aud).iloc[0].tolist()
 family,unit=t;E,native=g.task(t)
 D=pd.read_csv(PARTS/f'{family}_{unit}_events.csv.gz',compression='gzip',dtype={'unit':str})
 D=D[(D.group=='original')&(D.method!='fusion')].copy()
 events={(c,eid):(s,d,shape,mag,cum) for c,ev in E.items() for eid,s,d,shape,mag,cum,group,peer in ev if group=='original'}
 assert len(D)==4*len(events),(t,len(D),len(events))
 out=[];max_err=0.;max_oracle=0.;pos=0
 for r in D.itertuples(index=False):
  s,d,shape,mag,cum=events[(r.channel,r.event)];en=cum[-1];bs=r.interval//native
  assert shape==r.shape and mag==r.magnitude and d*native==r.duration and s*native//1440==r.day
  assert np.isclose(en,r.energy,rtol=1e-10,atol=1e-9),(t,r,en)
  bins=np.arange(s//bs,(s+d-1)//bs+1);l=np.clip(bins*bs-s,0,d);end=np.clip((bins+1)*bs-s,0,d);ok=(cum[end]-cum[l])*60/r.interval>1e-12
  rem=np.maximum(0,en-cum[end]);oracle=rem[np.flatnonzero(ok)[0]];assert np.isclose(oracle,r.oracle,rtol=1e-9,atol=1e-8),(t,r,oracle)
  max_oracle=max(max_oracle,abs(oracle-r.oracle))
  if r.actionable>1e-9:
   hits=np.flatnonzero(ok & np.isclose(rem,r.actionable,rtol=1e-10,atol=1e-9));assert len(hits)==1,(t,r,hits)
   j=hits[0];alarm=int((bins[j]+1)*bs-s);vals=[max(0,en-cum[min(d,alarm+ell//native)]) for ell in DELAYS];pos+=1
  else:
   alarm=-1;vals=[0.]*len(DELAYS)
  max_err=max(max_err,abs(vals[0]-r.actionable));assert np.isclose(vals[0],r.actionable,rtol=1e-10,atol=1e-9)
  assert np.all(np.diff(vals)<=1e-9) and all(v==0 for ell,v in zip(DELAYS,vals) if ell>=r.duration)
  out.append((*r, s*native,alarm*native if alarm>=0 else -1,*vals))
 pd.DataFrame(out,columns=list(D.columns)+['onset_min','positive_alarm_lag_min']+[f'R{v}' for v in DELAYS]).to_csv(dest,index=False); a=(family,unit,len(D),len(events),pos,max_err,max_oracle);pd.DataFrame([a],columns=['family','unit','arm_rows','events','positive_opportunity_rows','max_zero_delay_error','max_oracle_error']).to_csv(aud,index=False);return a
if __name__=='__main__':
 sites=sorted((P/'enernoc_input').glob('*.csv')) or g.prepare();tasks=[('EnerNOC',f.stem) for f in sites]+[('CU',str(f)) for f in range(1,8)]
 import sys
 if len(sys.argv)>1:
  start,stop=map(int,sys.argv[1:]);tasks=tasks[start:stop]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for a in pool.map(run,tasks):print(a,flush=True)
