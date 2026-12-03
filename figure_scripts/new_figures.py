from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import zipfile, shutil
P=Path(__file__).resolve().parent; F=P/'figures_v2'; F.mkdir(exist_ok=True); A=P.parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,'axes.titlesize':11,'savefig.dpi':350,'figure.dpi':130})
blue='#325f91';orange='#b86525';teal='#237c70';gray='#747c84';red='#a74b45';purple='#78568b'
def save(fig,n):
 fig.savefig(F/f'Fig{n}.png',bbox_inches='tight',pad_inches=.12,facecolor='white');plt.close(fig)
for old,new in [(1,5),(3,7),(4,8),(5,9),(6,10),(7,11)]:shutil.copyfile(P/'figures'/f'Fig{old}.png',F/f'Fig{new}.png')
# Figure 1: pipeline, four horizontal modules with explicit data dependencies
fig,ax=plt.subplots(figsize=(10,6.1));ax.set_axis_off();ax.set(xlim=(0,10),ylim=(0,8.4));
def box(x,y,w,h,text,fc='white',ec='#657587',fs=10):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.035',facecolor=fc,edgecolor=ec,lw=1));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs)
def arrow(x,y,u,v):ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',color='#566573',lw=1.25,shrinkA=1,shrinkB=1))
for y,c,label in [(6.55,blue,'I   Measured data and chronological partitions'),(4.6,orange,'II   Paired disturbance and report construction'),(2.65,purple,'III   Frozen monitoring and notification replay'),(.7,teal,'IV   Energy accounting and comparative validation')]:
 ax.add_patch(FancyBboxPatch((.05,y-.15),9.9,1.62,boxstyle='round,pad=.03',facecolor=c,alpha=.055,edgecolor=c,lw=1));ax.text(.25,y+1.22,label,color=c,weight='bold',fontsize=10.5)
box(.3,6.7,2.6,.78,'CU-BEMS\n1 min | 84 circuits','#eef3f8',blue);box(3.15,6.7,2.6,.78,'EnerNOC\n5 min | 100 sites','#eef3f8',blue);box(6.1,6.7,3.55,.78,'Screen → fit → calibrate → test\nNon-overlapping time partitions','#eef3f8',blue,9);arrow(2.9,7.09,3.15,7.09) if False else None;arrow(5.75,7.09,6.1,7.09);ax.plot([1.6,1.6,7.9],[6.7,6.55,6.55],color=blue,lw=.8);arrow(7.9,6.55,7.9,6.7)
box(.3,4.75,3.0,.78,'Measured background $p_0$\nKnown positive increment $a$','#fbf2e7',orange);box(3.6,4.75,2.65,.78,'Identical event onsets\nand energy profiles','#fbf2e7',orange);box(6.55,4.75,3.1,.78,'Complete-bin averaging\n30 and 60 min','#fbf2e7',orange);arrow(3.3,5.14,3.6,5.14);arrow(6.25,5.14,6.55,5.14);arrow(8.0,6.55,8.0,5.56)
for i,(txt,w) in enumerate([('B\n60 min / baseline',1.65),('M\n30 min / baseline',1.65),('D\n60 min / enhanced',1.65),('MD\n30 min / enhanced',1.65)]):box(.30+i*1.8,2.8,w,.78,txt,'#f4eff8',purple,9)
box(7.55,2.8,2.1,.78,'Threshold, cooldown,\nquota; paired replay','#f4eff8',purple,8.8);arrow(7.35,3.19,7.55,3.19);arrow(8.1,4.6,8.1,3.6)
box(.3,.85,3.0,.78,'First affected report\nReporting loss + monitoring gap','#eaf4f1',teal,9);box(3.6,.85,2.65,.78,'Remaining energy\nCapture × timeliness','#eaf4f1',teal,9);box(6.55,.85,3.1,.78,'Paired contrast\nTemporal / floor / site tests','#eaf4f1',teal,9);arrow(3.3,1.24,3.6,1.24);arrow(6.25,1.24,6.55,1.24);arrow(8.5,2.65,8.5,1.65);save(fig,1)
# Dataset characteristics: actual data and quality audit
tr=pd.read_csv(P/'worked_replay_native.csv',parse_dates=['time']);q=pd.read_csv(A/'final_validation/data_audit.csv');q=q[q.eligible];
fig,ax=plt.subplots(2,2,figsize=(10,6.1));a=ax[0,0];z=tr[tr.event==224];a.plot(z.minutes_from_onset/60,z.background,color=blue,lw=.9);a.set(title='(a) CU-BEMS: measured lighting circuit',xlabel='Time relative to example onset (h)',ylabel='Measured power (kW)');a.grid(alpha=.18)
# EnerNOC first sorted member, one week May, quality filtering
import tarfile
with tarfile.open(P.parent/'csv-only.tar.gz','r:gz') as tf:
 members=sorted([m for m in tf if m.isfile() and m.name.startswith('csv/') and m.name.endswith('.csv')],key=lambda m:m.name)
 member=members[0];d=pd.read_csv(tf.extractfile(member),parse_dates=['dttm_utc']); site=Path(member.name).stem
 d=d[(d.dttm_utc>='2012-05-01')&(d.dttm_utc<'2012-05-08')].copy();v=pd.to_numeric(d.value,errors='coerce')*12;v=v.where((d.estimated==0)&d.anomaly.isna()&(v>=0));a=ax[0,1];a.plot(d.dttm_utc,v,color=teal,lw=.8);a.set(title=f'(b) EnerNOC: site {site}, one week',ylabel='Scaled power (relative units)',xlabel='UTC date in May 2012');a.tick_params(axis='x',rotation=20);a.grid(alpha=.18);d.assign(scaled_power=v).to_csv(P/'enernoc_example.csv',index=False)
a=ax[1,0];groups=[q[(q.family=='CU')&(q.unit==i)].evaluation_coverage*100 for i in range(1,8)]+[q[q.family=='EnerNOC'].evaluation_coverage*100];a.boxplot(groups,labels=[str(i) for i in range(1,8)]+['Sites'],showfliers=True,flierprops={'markersize':2});a.set(title='(c) Eligible-unit evaluation coverage',xlabel='CU-BEMS floor / EnerNOC',ylabel='Valid native samples (%)',ylim=(0,103));a.grid(axis='y',alpha=.2)
a=ax[1,1];a.axis('off');a.set_title('(d) Chronological roles',loc='left');segments=[('Floor 1, 2018',[(0,3,blue,'Fit'),(3,1,orange,'Cal.'),(4,2,gray,'Dev.')]),('Floor 1, 2019',[(0,2,teal,'E26'),(2,10,teal,'E27')]),('Other floors / sites',[(0,3,blue,'Fit'),(3,1,orange,'Cal.'),(4,8,teal,'Test')])];a.set(xlim=(-.1,12.2),ylim=(-.6,3.2));
for j,(name,sg) in enumerate(segments):
 y=2.35-j*1.05;a.text(0,y+.34,name,fontsize=10,weight='medium');
 for start,width,c,txt in sg:a.barh(y,width,left=start,height=.42,color=c,edgecolor='white');a.text(start+width/2,y,txt,ha='center',va='center',color='white',fontsize=8)
a.text(0,-.48,'Segment widths = number of calendar months.',fontsize=8,color=gray);fig.tight_layout(h_pad=2.0);save(fig,2)
# disturbance profiles: exact generator formulas for representative 60-min shape, actual background stress
fig,ax=plt.subplots(2,3,figsize=(10,4.6),sharex=True);t=np.arange(60);yy=tr[tr.event==224].background.to_numpy(); q95=16.45; mag=.5; k=int(np.nanargmax(pd.Series(yy).rolling(60).mean().to_numpy()))-59; y=yy[k:k+60]; hs=pd.Series(yy).rolling(15,min_periods=15).median().shift(1).to_numpy(); ls=pd.Series(yy).rolling(15,min_periods=15).median().shift(-14).to_numpy(); cand=np.arange(15,len(yy)-60); cand=cand[(hs[cand]>.3*q95)&(ls[cand]<.5*hs[cand])]; k2=int(cand[0]); shut=np.maximum(hs[k2]-yy[k2:k2+60],0)/q95
profiles=[('Step',np.ones(60)),('Ramp',(t+.5)/60),('Intermittent',(t//5%2==0).astype(float)),('Irregular load',np.maximum(y,0)/q95*(.5+t/59)*(1+.2*np.sin(t*.35))),('Cycling',(t%10<3).astype(float)),('Shutdown extension',shut)]
for i,(a,(name,v)) in enumerate(zip(ax.flat,profiles)):
 a.step(np.r_[-5,t,60,65],np.r_[0,v,0,0]*mag,where='post',color=blue,lw=1.5);a.set_title(f'({chr(97+i)}) {name}');a.set(xlim=(-5,65),ylim=(0,max(.65,float(np.nanmax(v)*mag)*1.15)));a.grid(alpha=.15)
for a in ax[:,0]:a.set_ylabel('Added load / training P95')
for a in ax[1]:a.set_xlabel('Time (min)')
fig.tight_layout();save(fig,3)
# worked example: two columns, 4 rows (native + four configurations in two residual plots per event + accounting)
r=pd.read_csv(P/'worked_replay_reports.csv');v=pd.read_csv(P/'worked_replay_verified.csv');fig,ax=plt.subplots(4,2,figsize=(10.5,9.2),gridspec_kw={'height_ratios':[1.15,1.15,1.15,.83]});
for j,(eid,dur) in enumerate([(116,60),(224,720)]):
 z=tr[tr.event==eid]; scale=1 if dur==60 else 60; a=ax[0,j];a.plot(z.minutes_from_onset/scale,z.background,color=gray,lw=1,label='Measured background');a.plot(z.minutes_from_onset/scale,z.injected,color=blue,lw=1.15,label='Injected trace');a.axvspan(0,dur/scale,color=orange,alpha=.09);a.set(title=f'({chr(97+j)}) {dur//60} h event, native trace',ylabel='Power (kW)');g=r[(r.event==eid)&(r.interval==30)&(r.method=='calendar_quantile')]; a.scatter(g.minutes_from_onset/scale,g.injected_report,marker='s',facecolors='none',edgecolors=orange,s=14,label='30-min report',zorder=4); a.plot(g.minutes_from_onset/scale,g.predicted,ls='--',color=purple,lw=1.2,label='30-min calendar prediction');a.legend(fontsize=7,frameon=False,loc='upper right',ncol=1)
 for i,m in enumerate([60,30],1):
  a=ax[i,j];a.axvspan(0,dur/scale,color=orange,alpha=.09)
  for name,col,lab in [('calendar_quantile',blue,'Calendar'),('peer_quantile',teal,'Peer-context')]:
   g=r[(r.event==eid)&(r.interval==m)&(r.method==name)];x=g.minutes_from_onset/scale;score=g.residual-g.threshold;a.plot(x,score,'o-',ms=2.7,lw=1,color=col,label=lab);h=g[g.attributed_notification];a.scatter(h.minutes_from_onset/scale,h.residual-h.threshold,marker='*',s=95,color=col,edgecolor='black',linewidth=.5,zorder=5)
  a.axhline(0,color=red,ls='--',lw=.9);a.set(title=f'({chr(97+2*i+j)}) {m}-min reports',ylabel='Residual − threshold (kW)');a.legend(fontsize=8,frameon=False,loc='upper right')
  a.grid(alpha=.16)
 a=ax[3,j];sel=v[v.event==eid].set_index(['interval','method']).loc[[(60,'calendar_quantile'),(30,'calendar_quantile'),(60,'peer_quantile'),(30,'peer_quantile')]];o=100*sel.oracle.to_numpy()/sel.energy.to_numpy();a0=100*sel.actionable.to_numpy()/sel.energy.to_numpy();xx=np.arange(4);a.bar(xx,100-o,color=red,label='Reporting loss');a.bar(xx,o-a0,bottom=100-o,color=orange,label='Monitoring gap');a.bar(xx,a0,bottom=100-a0,color=teal,label='Remaining');a.set(xticks=xx,xticklabels=['B','M','D','MD'],ylabel='Injected energy (%)',ylim=(0,100),title=f'({chr(103+j)}) Energy partition');a.legend(fontsize=7,frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.19))
 for i in range(3):ax[i,j].set_xlabel('Minutes from onset' if scale==1 else 'Hours from onset')
fig.tight_layout(h_pad=1.15);save(fig,4)
# oracle verification, empirical versus exact grid
q=pd.read_csv(A/'closing_validation/oracle_grid_check.csv');fig,ax=plt.subplots(1,3,figsize=(10,3.35),sharey=True,sharex=True)
for a,study,lab in zip(ax,['E27','E28','E29'],['Floor 1','Floors 2–7','EnerNOC']):
 for m,col in [(30,blue),(60,orange)]:
  z=q[(q.study==study)&(q.interval==m)].sort_values('duration');a.semilogx(z.duration,z.grid_theory,color=col,ls='--',lw=1.25);a.semilogx(z.duration,z.observed,color=col,marker='o',ms=3,lw=1,label=f'{m} min')
 a.set(title=lab,xlabel='Step-event duration (min)',xticks=[5,60,720],xticklabels=['5','60','720'],ylim=(-2,103));a.grid(alpha=.18)
ax[0].set_ylabel('Oracle opportunity (%)');ax[0].legend(frameon=False,fontsize=8);fig.text(.5,.01,'Solid markers: empirical replay   |   Dashed: exact native-grid expectation',ha='center',fontsize=9);fig.tight_layout(rect=[0,.045,1,1]);save(fig,6)
# RTU: raw measured power, actual first issued hourly calendar notifications; no fabricated reference
q=pd.read_csv(A/'closing_validation/rtu_detection.csv');q=q[(q.kind=='fault')&(q.method=='calendar')&(q.interval==60)];fig,ax=plt.subplots(1,3,figsize=(10,3.25));z=zipfile.ZipFile(P.parent/'LBNL_FDD_Data_Sets_RTU_all_3.zip');records=[]
for a,unit,label in zip(ax,['Spring_2021','Site1','Site2'],['ORNL economizer setpoint','Field compressor staging','Field refrigerant undercharge']):
 row=q[q.unit==unit].sort_values(['file','day']).iloc[0];m=next(n for n in z.namelist() if n.endswith('/'+row.file+'.csv'));g=pd.read_csv(z.open(m),usecols=['Datetime','RTU_TOT_WATT']);g['Datetime']=pd.to_datetime(g.Datetime,errors='coerce');g=g.dropna(subset=['Datetime']);g=g[g.Datetime.dt.strftime('%Y-%m-%d')==row.day].copy();g['hour']=g.Datetime.dt.hour+g.Datetime.dt.minute/60;g['power_kW']=pd.to_numeric(g.RTU_TOT_WATT,errors='coerce')/1000;g.loc[g.power_kW<0,'power_kW']=np.nan;a.plot(g.hour,g.power_kW,color=blue,lw=.75);a.set(title=label,xlabel='Hour of record',xlim=(0,24),xticks=[0,6,12,18,24]);a.grid(alpha=.18)
 if np.isfinite(row.first_alarm_min):a.axvline(row.first_alarm_min/60,color=red,ls='--',lw=1.4,label='First issued alarm');a.legend(fontsize=7,frameon=False,loc='upper left')
 else:a.text(.04,.94,'No issued alarm',transform=a.transAxes,va='top',fontsize=8,color=gray)
 a.text(.5,-.31,row.day,ha='center',transform=a.transAxes,fontsize=8);records.append(g.assign(unit=unit,file=row.file,first_alarm_min=row.first_alarm_min))
ax[0].set_ylabel('Measured RTU electrical power (kW)');fig.tight_layout(rect=[0,.035,1,1]);save(fig,12);pd.concat(records).to_csv(P/'rtu_example_traces.csv',index=False)
print('generated',len(list(F.glob('*.png'))),'EnerNOC site',site)
# Expanded heterogeneity/uncertainty figure; the additional floors are descriptive only.
u=pd.read_csv(A/'final_validation/unit_comparisons.csv',dtype={'unit':str});u=u[(u.group=='original')&(u.candidate!='fusion')];stats=pd.read_csv(A/'closing_validation/final_statistics.csv');e26=pd.read_csv(A/'phase3_e26/primary_comparison.csv').query('group=="original"');
fig=plt.figure(figsize=(10,6.4));gs=fig.add_gridspec(2,2,height_ratios=[1.18,1]);a=fig.add_subplot(gs[0,:]);
for i,(study,label) in enumerate([('E26','Floor 1 Jan–Feb'),('E27','Floor 1 Mar–Dec'),('E28','Floors 2–7'),('E29','EnerNOC sites')]):
 for regime,col,mkr,offset in [('short',teal,'o',.16),('long',orange,'s',-.16)]:
  if study=='E26':z=e26[e26.regime==regime].iloc[0];val=z.meter_advantage*100;lo=z.lo*100;hi=z.hi*100
  else:z=stats[(stats.study==study)&(stats.regime==regime)].iloc[0];val=z.gross;lo=z.gross_lo;hi=z.gross_hi
  yy=3-i+offset
  if np.isfinite(lo):a.errorbar(val,yy,xerr=[[val-lo],[hi-val]],fmt=mkr,color=col,capsize=3,markersize=5,label=regime.capitalize() if i==0 else None)
  else:a.plot(val,yy,mkr,color=col,markersize=5);a.text(val+.65,yy,'descriptive',va='center',fontsize=8,color=gray)
a.axvline(0,color=gray,lw=.9,ls='--');a.set(yticks=np.arange(4),yticklabels=['EnerNOC sites','Floors 2–7','Floor 1 Mar–Dec','Floor 1 Jan–Feb'],xlabel='Metering advantage (percentage points)',title='(a) Paired contrasts and pointwise 95% bootstrap intervals',ylim=(-.5,3.5));a.grid(axis='x',alpha=.18);a.legend(frameon=False,ncol=2,loc='lower left');
a=fig.add_subplot(gs[1,0]);z=u[u.study=='E28'].pivot(index='unit',columns='regime',values='meter_advantage');xx=np.arange(len(z));a.bar(xx-.17,z.short,.34,color=teal,label='Short');a.bar(xx+.17,z.long,.34,color=orange,label='Long');a.axhline(0,color=gray,lw=.8);a.set(xticks=xx,xticklabels=z.index,xlabel='CU-BEMS floor',ylabel='Metering advantage (pp)',title='(b) Floor-level contrasts');a.grid(axis='y',alpha=.18)
a=fig.add_subplot(gs[1,1]);z=u[u.study=='E29'].pivot(index='unit',columns='regime',values='meter_advantage');a.scatter(z.short,z.long,color=blue,alpha=.7,s=14);a.axhline(0,color=gray,lw=.8);a.axvline(0,color=gray,lw=.8);a.set(xlabel='Short-event advantage (pp)',ylabel='Long-event advantage (pp)',title='(c) Paired site-level contrasts');a.grid(alpha=.18);fig.tight_layout(h_pad=1.65);save(fig,10)
# Correct sequential order of methodology figures.
(F/'Fig4.png').rename(F/'replay_tmp.png');(F/'Fig5.png').rename(F/'Fig4.png');(F/'replay_tmp.png').rename(F/'Fig5.png')
