from pathlib import Path
import pandas as pd, numpy as np
P=Path(__file__).resolve().parent
src=(P.parent/'final_validation/run.py').read_text().split("if __name__=='__main__':")[0]
src=src.replace('P=Path(__file__).parent; ROOT=P.parent','P=Path(__file__).parent; ROOT=P.parent').replace("ROOT/'phase3_e26/threshold_source.csv.gz'","P.parent/'phase3_e26/threshold_source.csv.gz'")
src=src.replace('for c in ch:\n   if not E[c]:continue','for c in ch:\n   if c != "z1_Light(kW)" or not E[c]:continue')
# Capture actual original events with selected identifiers, without altering policy
needle='     rows.append((family,id,c,eid,m,name,group,d*native,shape,mag,s*native//1440,energy,energy if len(new) else 0.,gross,net,oracle))'
insert='''     if eid in [116,224] and name in names[:2]:
      lo=max(0,bins[0]-2);hi=min(len(ti),bins[-1]+3);ww=np.arange(lo,hi); dd=np.zeros(len(ww));dd[bins-lo]=delta
      pp=pred[name][test_ids[ww]]; raw=a[c].to_numpy()[test_ids[ww]]; sc=rs[name][test_ids[ww]]+dd
      trc=pd.DataFrame({'event':eid,'interval':m,'method':name,'report_time':ti[ww]+pd.to_timedelta(m,unit='m'),'minutes_from_onset':(ww+1)*m-s,'background_report':raw,'injected_report':raw+dd,'predicted':pp,'residual':sc,'threshold':ts[name],'background_notification':np.isin(ww,h),'injection_notification':np.isin(ww,hits),'attributed_notification':np.isin(ww,new),'affected':np.isin(ww,bins),'first_report_min':(first+1)*m-s,'alarm_min':(new[0]+1)*m-s if len(new) else np.nan,'duration':d,'energy':energy,'actionable':gross,'oracle':oracle,'start':ix[s]})
      traces.append(trc)
      if m==30 and name==names[0]:
       ns=max(0,s-120);ne=min(N,s+d+120);u=np.arange(ns,ne);bgraw=CT[c].to_numpy()[u];inc=np.zeros(len(u));inc[s-ns:s-ns+d]=np.diff(cum)*60/native
       natives.append(pd.DataFrame({'event':eid,'time':ix[u],'minutes_from_onset':(u-s)*native,'background':bgraw,'injected':bgraw+inc,'excess':inc}))
'''
assert needle in src
src=src.replace(needle,insert+needle)
# Capture globals from executed script
ns={'__file__':str(P/'replay_examples.py'),'traces':[],'natives':[]};exec(compile(src,'archived_run.py','exec'),ns)
r,a,q=ns['task'](('CU','1'))
tr=pd.concat(ns['traces'],ignore_index=True);nt=pd.concat(ns['natives'],ignore_index=True)
orig=pd.read_csv(P.parent/'final_validation/parts/CU_1_events.csv.gz'); orig=orig[(orig.channel=='z1_Light(kW)')&orig.event.isin([116,224]) & (orig.method!='fusion')]
check=tr.drop_duplicates(['event','interval','method']).merge(orig,on=['event','interval','method'],suffixes=('','_archive'))
assert len(check)==8
for c in ['energy','actionable','oracle']:np.testing.assert_allclose(check[c],check[c+'_archive'],rtol=1e-10,atol=1e-9)
tr.to_csv(P/'worked_replay_reports.csv',index=False);nt.to_csv(P/'worked_replay_native.csv',index=False)
check[['event','interval','method','start','energy','oracle','actionable','alarm_min','first_report_min']].to_csv(P/'worked_replay_verified.csv',index=False)
print(check[['event','interval','method','start','energy','oracle','actionable','alarm_min','first_report_min']].to_string(index=False))
