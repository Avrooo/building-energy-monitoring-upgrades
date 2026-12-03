from pathlib import Path
import numpy as np,pandas as pd
p=Path(__file__).parent
r=pd.read_csv(p/'detail.csv.gz').merge(pd.read_csv(p/'events.csv')[['event','start','duration','shape']],on='event');r['regime']=np.where(r.duration<=60,'5–60 min','3–24 h');r['day']=pd.to_datetime(r.start).dt.normalize()
metrics=['oracle','meter_loss','detector_loss','actionable','actionable5','actionable15','actionable30','strict_actionable']; keys=['mode','budget','method','interval','regime'];g=r.groupby(keys)[['energy']+metrics].sum();g[metrics]=g[metrics].div(g.energy,axis=0);g.reset_index().to_csv(p/'regimes.csv',index=False)
sub=r.query('mode=="cal" and budget==1');days=pd.date_range('2018-11-01','2018-12-31');w=np.random.default_rng(20261203).multinomial(len(days),np.full(len(days),1/len(days)),1000);out=[]
for (method,m,reg),x in sub.groupby(['method','interval','regime']):
 a=x.groupby('day')[['energy','actionable','meter_loss','detector_loss']].sum().reindex(days,fill_value=0); v=(w@a.iloc[:,1:].values)/(w@a.energy.values)[:,None];diff=v[:,1]-v[:,2]
 out.append([method,m,reg,*np.quantile(v[:,0],[.025,.975]),*np.quantile(diff,[.025,.975])])
pd.DataFrame(out,columns=['method','interval','regime','actionable_lo','actionable_hi','meter_minus_detector_lo','meter_minus_detector_hi']).to_csv(p/'regime_bootstrap.csv',index=False)
print(g.reset_index().query('method=="peer_quantile" and budget==1')[keys+['meter_loss','detector_loss','actionable','actionable15','strict_actionable']].round(4).to_string(index=False));print(pd.read_csv(p/'regime_bootstrap.csv').query('method=="peer_quantile"').round(4).to_string(index=False))
