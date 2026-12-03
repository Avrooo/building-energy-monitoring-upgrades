from pathlib import Path
p=Path(__file__).resolve().parent;s=(p.parent/'final_validation/run.py').read_text()
s=s.replace('P=Path(__file__).parent; ROOT=P.parent','OUT=Path(__file__).parent; ROOT=OUT.parent; P=ROOT/"final_validation"')
s=s.replace('for m in [30,60]:','for m in [60]:')
s=s.replace('   ts={};bg={}', '''   base_names=names[:2]; extras={}; win=3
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
   ts={};bg={}''')
s=s.replace("and name!='fusion' else threshold", "and name in base_names else threshold")
s=s.replace('    energy=cum[-1]', '''    multi_pert={}
    for n in base_names:
     start=bins[0];prefix=rs[n][test_ids[max(0,start-win+1):start]];v=vals[n];rv=roll(np.r_[prefix,v])[-len(v):];multi_pert[n]=multi(n,v,rv)
    vals.update(combine(multi_pert))
    energy=cum[-1]''')
s=s.replace("out=P/'parts'", "out=OUT/'parts'")
s=s.replace("tasks=[('EnerNOC',f.stem) for f in sites]+[('CU',str(f)) for f in range(1,8)]", "tasks=[('EnerNOC',sites[i].stem) for i in np.linspace(0,len(sites)-1,20,dtype=int)]+[('CU',str(f)) for f in [1,2,5]]")
s=s.replace('max_workers=4','max_workers=6')
(p/'run.py').write_text(s)
