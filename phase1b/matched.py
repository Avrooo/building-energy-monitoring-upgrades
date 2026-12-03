from run import *
# Post-protocol exploratory sensitivity: select thresholds using development background only.
# Never use these thresholds as prospective results.
if __name__=='__main__':
 tasks=[('masked',m,c,True) for m in [5,15,30,60] for c in channels];rows=[];al=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for j,(r,a) in enumerate(pool.map(work,tasks)):
   rows.extend(r);al.extend(a);print(j+1,len(tasks),flush=True)
 R=pd.DataFrame(rows,columns=['event','variant','interval','method','policy','energy','oracle','meter_loss','detector_loss','actionable','actionable5','actionable15','actionable30','strict','net','any_injected','any_background','detected']).merge(E.drop(columns='energy'),on='event');A=pd.DataFrame(al,columns=['variant','interval','channel','method','policy','threshold','cal_rate','dev_rate','max_week_rate','fraction_weeks_over','valid_fraction']); A.to_csv(P/'matched_alarms.csv',index=False)
 R=R[R.group=='original'].copy();R['regime']=np.where(R.duration<=60,'short','long');keys=['interval','method','policy','regime'];metrics=['oracle','meter_loss','detector_loss','actionable','net','strict'];s=R.groupby(keys)[['energy']+metrics].sum();s[metrics]=s[metrics].div(s.energy,axis=0);s=s.reset_index().merge(A.groupby(keys[:-1]).dev_rate.mean().reset_index(),on=keys[:-1]);s.to_csv(P/'matched_summary.csv',index=False);print('COMPLETE',len(rows),flush=True)
