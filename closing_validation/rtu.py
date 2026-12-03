import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd,zipfile
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
P=Path(__file__).parent;z=zipfile.ZipFile(P.parent/'LBNL_FDD_Data_Sets_RTU_all_3.zip')
def load(n):
 d=pd.read_csv(z.open(n),usecols=['Datetime','RTU_TOT_WATT','RTU_OA_TEMP']);d.Datetime=pd.to_datetime(d.Datetime,errors='coerce');d=d.dropna(subset=['Datetime']).set_index('Datetime').apply(pd.to_numeric,errors='coerce');d=d[d.RTU_TOT_WATT>=0].groupby(level=0).first();out={}
 for k,g in d.groupby(d.index.normalize()):
  g=g.reindex(pd.date_range(k,periods=1440,freq='min'))
  if g.notna().all(axis=1).mean()>=.95:out[k]=g
 return out
def bins(g,m):return g.resample(f'{m}min').mean().where(g.resample(f'{m}min').count()==m)
def X(a,ctx):
 t=a.index.hour*60+a.index.minute;v=np.column_stack([np.sin(2*np.pi*t/1440),np.cos(2*np.pi*t/1440),a.index.dayofweek]);return np.column_stack([v,a.RTU_OA_TEMP]) if ctx else v
def hit(r,t,m):
 h=[];last=-99999
 for j in np.flatnonzero(r>t):
  if j-last>=60//m:h.append(j);last=j
 return h
def ref(g,N,field):
 a=g.RTU_OA_TEMP.to_numpy();ft=g.index[0];fn=g.RTU_TOT_WATT.mean()*24/1000;can=[(k,v) for k,v in N.items() if k!=ft];same=[(k,v) for k,v in can if (k.weekday()<5)==(ft.weekday()<5)];can=same if field and same else can
 vs=sorted((np.sqrt(np.nanmean((a-v.RTU_OA_TEMP.to_numpy())**2)),k,v.RTU_TOT_WATT.mean()*24/1000) for k,v in can)[:3]
 if not vs:return [np.nan]*7
 dif=[fn-v[2] for v in vs];return [vs[0][0],str(vs[0][1].date()),fn,dif[0],min(dif),max(dif),len(vs)]
rows=[];refs=[];audit=[]
for family,unit,n,fl in [('ORNL',s,f'ORNL_RTU/ERTU_{s}.csv',[x for x in z.namelist() if x.startswith('ORNL_RTU/') and x.endswith(s+'.csv') and '/ERTU_' not in x]) for s in ['Fall_2020','Spring_2021','Summer_2021','Winter_2022']]+[('Field','Site1','Field RTU/Site1_Unfaulted.csv',['Field RTU/Site1_Staging_Fault.csv']),('Field','Site2','Field RTU/Site2_Unfaulted.csv',['Field RTU/Site2_Undercharged40.csv'])]:
 N=load(n);ks=sorted(N);nt=len(ks)//2;nc=len(ks) if family=='ORNL' else int(.75*len(ks));tr=ks[:nt];ca=ks[nt:nc];te=ks[nc:];F={(Path(f).stem,k):g for f in fl for k,g in load(f).items()};audit.append([family,unit,len(N),len(tr),len(ca),len(te),len(F)])
 for (nm,k),g in F.items():refs.append([family,unit,'fault',nm,str(k.date()),*ref(g,N,family=='Field')])
 for k,g in N.items():refs.append([family,unit,'normal',n,str(k.date()),*ref(g,N,family=='Field')])
 for m in [30,60]:
  a=pd.concat([bins(N[k],m) for k in tr]);ok=a.RTU_TOT_WATT.notna()
  for name in ['calendar','weather']:
   ctx=name=='weather';model=HGB(loss='quantile',quantile=.9,max_iter=55,max_leaf_nodes=15,random_state=1).fit(X(a,ctx)[ok],a.RTU_TOT_WATT[ok])
   def resid(g):
    b=bins(g,m);return b.RTU_TOT_WATT.to_numpy()-model.predict(X(b,ctx))
   cr=[resid(N[k]) for k in ca];r=np.concatenate(cr);r=r[np.isfinite(r)];T=next(t for t in np.r_[np.unique(np.quantile(r,np.linspace(.5,1,501))),np.inf] if sum(len(hit(x,t,m)) for x in cr)<=len(ca))
   for kind,sets in [('calibration',[(n,k,N[k]) for k in ca]),('normal_test',[(n,k,N[k]) for k in te]),('fault',[(nm,k,g) for (nm,k),g in F.items()])]:
    for nm,k,g in sets:
     h=hit(resid(g),T,m);rows.append([family,unit,kind,nm,str(k.date()),m,name,T,len(h),int(bool(h)),(h[0]+1)*m if h else np.nan])
 print(family,unit,audit[-1],flush=True)
D=pd.DataFrame(rows,columns=['family','unit','kind','file','day','interval','method','threshold_W','uncapped_notifications','capped_notifications','first_alarm_min']);D.to_csv(P/'rtu_detection.csv',index=False);pd.DataFrame(audit,columns=['family','unit','normal_days','train_days','cal_days','test_days','fault_days']).to_csv(P/'rtu_inventory.csv',index=False)
A=D.groupby(['family','unit','kind','interval','method']).agg(days=('day','size'),alarm_days=('capped_notifications','sum'),uncapped=('uncapped_notifications','sum'),median_alarm_min=('first_alarm_min','median')).reset_index();A.to_csv(P/'rtu_summary.csv',index=False)
B=pd.DataFrame(refs,columns=['family','unit','kind','file','day','weather_rmse_native','nearest_normal_day','daily_kWh','difference_kWh','min_difference_kWh','max_difference_kWh','n_reference']);B['weather_rmse_C']=B.weather_rmse_native*np.where(B.family=='ORNL',5/9,1);B['weather_overlap']=B.weather_rmse_C<=2;B.to_csv(P/'rtu_reference_audit.csv',index=False)
print(A.to_string(index=False));print(B.groupby(['family','kind']).agg(n=('day','size'),overlap=('weather_overlap','sum'),positive=('difference_kWh',lambda x:(x>0).sum()),stable_positive=('min_difference_kWh',lambda x:(x>0).sum()),median_abs_diff=('difference_kWh',lambda x:x.abs().median())).to_string())
