from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
P=Path(__file__).resolve().parent; R=P.parent; F=P/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,'figure.dpi':150,'savefig.dpi':350})
blue='#325f91'; orange='#b86525'; teal='#237c70'; gray='#777777'; red='#a74b45'; colors=[blue,orange,teal]
def save(fig,n):fig.savefig(F/f'Fig{n}.png',bbox_inches='tight',facecolor='white',pad_inches=.12);plt.close(fig)
# illustrative schematic and continuous benchmark
fig,ax=plt.subplots(1,2,figsize=(9.2,3.15),gridspec_kw={'width_ratios':[1.15,1]});a=ax[0];x=np.linspace(0,120,241);y=np.where((x>=12)&(x<=105),1,0);a.plot(x,y,color='black',lw=1.5);a.fill_between(x,0,y,where=(x>=12)&(x<=30),color=red,alpha=.85,label='Reporting-latency loss');a.fill_between(x,0,y,where=(x>=30)&(x<=60),color=orange,alpha=.8,label='Additional detection loss');a.fill_between(x,0,y,where=(x>=60)&(x<=105),color=teal,alpha=.8,label='Potentially actionable');
for t in [0,30,60,90,120]:a.axvline(t,color='0.65',lw=.65,ls=':')
a.annotate('First affected\nreport',xy=(30,1),xytext=(30,1.25),ha='center',arrowprops={'arrowstyle':'-','lw':.7});a.annotate('Alarm',xy=(60,1),xytext=(65,1.25),ha='center',arrowprops={'arrowstyle':'-','lw':.7});a.set(xlim=(0,120),ylim=(0,1.47),xlabel='Time (min)',ylabel='Excess power (normalized)',yticks=[0,1],title='(a) Illustrative interval-only monitoring');a.legend(loc='lower center',bbox_to_anchor=(.5,-.52),frameon=False,fontsize=8)
a=ax[1];pi=np.logspace(-2,2,401);a.semilogx(pi,np.where(pi<=1,1-pi/2,1/(2*pi))*100,color=blue,lw=2);a.axvline(1,color='0.45',ls='--',lw=.8);a.scatter([1],[50],color=blue,zorder=3);a.set(xlabel='Reporting interval / event duration, Π',ylabel='Oracle remaining energy (%)',ylim=(0,103),title='(b) Rectangular event, uniform onset phase');a.grid(alpha=.2);save(fig,1)
# design diagram
fig,ax=plt.subplots(figsize=(8.7,3.2));ax.set_axis_off();ax.set_xlim(0,10);ax.set_ylim(0,5)
def box(x,y,w,h,t,fc='#edf2f7'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.05',edgecolor='#516477',facecolor=fc,linewidth=.9));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=9)
def arr(x,y,X,Y):ax.annotate('',xy=(X,Y),xytext=(x,y),arrowprops={'arrowstyle':'->','color':'#516477','lw':1.2})
box(.1,3.65,2.35,1,'Measured power\nchronological splits');box(.1,1.9,2.35,1,'Injected excess load\nknown energy profile');box(3.05,3.65,3.1,1,'Interval aggregation\n30 / 60 min');box(3.05,1.9,3.1,1,'Baseline / enhanced\ncausal residual scores');box(7,3.65,2.8,1,'Calibration + cooldown\nmonthly quota');box(7,1.9,2.8,1,'Paired replay\nbackground vs injection');box(3.05,.15,6.75,.95,'Physical oracle → energy accounting → paired upgrade contrast', '#e6f1eb');arr(2.45,4.15,3.05,4.15);arr(2.45,2.4,3.05,2.4);arr(4.6,3.65,4.6,2.9);arr(6.15,2.4,7,2.4);arr(8.4,3.65,8.4,2.9);arr(8.4,1.9,8.4,1.1);save(fig,2)
s=pd.read_csv(R/'phase1b/summary.csv');s=s[(s.variant=='masked')&(s.method=='peer_quantile')&(s.policy=='conservative')];fig,ax=plt.subplots(1,2,figsize=(8.7,3.3),sharey=True)
for a,r in zip(ax,['short','long']):
 q=s[s.regime==r].sort_values('interval');bot=np.zeros(len(q));
 for col,c,label in [('meter_loss',red,'Reporting loss'),('detector_loss',orange,'Additional gap'),('actionable',teal,'Actionable')]:
  val=q[col]*100;a.bar(q.interval.astype(str),val,bottom=bot,color=c,label=label,width=.7);bot+=val.to_numpy()
 a.set(title=f'({"a" if r=="short" else "b"}) {r.capitalize()} events',xlabel='Reporting interval (min)',ylim=(0,100));a.grid(axis='y',alpha=.15)
ax[0].set_ylabel('Injected energy (%)');handles,labels=ax[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.08));fig.tight_layout();save(fig,3)
# factorial plots
s=pd.read_csv(R/'final_validation/comparison_summary.csv');s=s[(s.group=='original')&(s.candidate!='fusion')];e26=pd.read_csv(R/'phase3_e26/primary_comparison.csv');e26=e26[e26.group=='original'].copy();e26['study']='E26';e26[['baseline','meter','detector','both']]*=100;s=pd.concat([e26,s]);fig,ax=plt.subplots(2,2,figsize=(8.6,5.4),sharey=True); x=np.arange(2);w=.19
for a,study,title in zip(ax.flat,['E26','E27','E28','E29'],['(a) Floor 1, Jan–Feb','(b) Floor 1, Mar–Dec','(c) Floors 2–7','(d) 100 EnerNOC sites']):
 q=s[s.study==study].set_index('regime').loc[['short','long']]
 for i,(c,k,l) in enumerate(zip([gray,blue,orange,teal],['baseline','meter','detector','both'],['Baseline','Meter','Detector','Both'])):a.bar(x+(i-1.5)*w,q[k],w,color=c,label=l)
 a.set(xticks=x,xticklabels=['Short','Long'],title=title,ylim=(0,86));a.grid(axis='y',alpha=.18)
for a in ax[:,0]:a.set_ylabel('Actionable energy (%)')
h,l=ax[0,0].get_legend_handles_labels();fig.legend(h,l,ncol=4,loc='lower center',bbox_to_anchor=(.5,-.03),frameon=False);fig.tight_layout(rect=(0,.03,1,1));save(fig,4)
# contrast vs duration + components
q=pd.read_csv(R/'closing_validation/timescale.csv');ss=pd.read_csv(R/'final_validation/comparison_summary.csv');ss=ss[(ss.group=='original')&(ss.candidate!='fusion')&(ss.regime=='short')];fig,ax=plt.subplots(1,2,figsize=(9,3.45));
for study,c,l in zip(['E27','E28','E29'],colors,['Floor 1','Floors 2–7','EnerNOC']):
 t=q[q.study==study];ax[0].semilogx(t.duration,t.gross,marker='o',ms=3.5,lw=1.5,color=c,label=l)
ax[0].axhline(0,color='0.5',lw=.8);ax[0].set(xlabel='Event duration (min)',ylabel='Meter − detector (pp)',title='(a) Duration dependence',xticks=[5,15,60,180,720,1440],xticklabels=['5','15','60','180','720','1440']);ax[0].legend(frameon=False,fontsize=8);ax[0].grid(alpha=.18)
x=np.arange(3);ss=ss.set_index('study').loc[['E27','E28','E29']];ax[1].bar(x-.17,ss.capture_component,.34,color=orange,label='Energy capture');ax[1].bar(x+.17,ss.timeliness_component,.34,color=teal,label='Timeliness');ax[1].axhline(0,color='0.5',lw=.8);ax[1].set(xticks=x,xticklabels=['Floor 1','Floors 2–7','EnerNOC'],ylabel='Contribution (pp)',title='(b) Short-event mechanism');ax[1].legend(frameon=False,fontsize=8);ax[1].grid(axis='y',alpha=.18);fig.tight_layout();save(fig,5)
# unit plot distributions sorted
u=pd.read_csv(R/'final_validation/unit_comparisons.csv',dtype={'unit':str});u=u[(u.group=='original')&(u.candidate!='fusion')];fig,ax=plt.subplots(1,2,figsize=(8.7,3.2));v=u[u.study=='E28'].pivot(index='unit',columns='regime',values='meter_advantage');x=np.arange(len(v));ax[0].bar(x-.18,v.short,.36,color=blue,label='Short');ax[0].bar(x+.18,v.long,.36,color=orange,label='Long');ax[0].axhline(0,color='0.5',lw=.8);ax[0].set(xticks=x,xticklabels=v.index,xlabel='CU-BEMS floor',ylabel='Meter − detector (pp)',title='(a) Additional floors');ax[0].legend(frameon=False);v=u[u.study=='E29'];
for r,c in [('short',blue),('long',orange)]:
 z=np.sort(v[v.regime==r].meter_advantage);ax[1].plot(np.arange(1,len(z)+1),z,color=c,label=r.capitalize(),lw=1.6)
ax[1].axhline(0,color='0.5',lw=.8);ax[1].set(xlabel='Site rank (separately sorted)',ylabel='Meter − detector (pp)',title='(b) 100 independent sites');ax[1].legend(frameon=False);fig.tight_layout();save(fig,6)
# robustness
w=pd.read_csv(R/'closing_validation/workload_matched.csv');w=w[w.regime=='short'];fig,ax=plt.subplots(figsize=(7.2,3.15));x=np.arange(3)
for i,(t,c) in enumerate(zip([1.,.2,.1,.05],[gray,blue,orange,teal])):
 z=w[w.tolerance==t].set_index('study').loc[['E27','E28','E29']];b=ax.bar(x+(i-1.5)*.19,z.gross,.18,color=c,label='All' if t==1 else f'≤ {t:.2f}/day');
 for b1,n in zip(b,z.circuits):ax.text(b1.get_x()+b1.get_width()/2,b1.get_height()+.25,str(n),ha='center',fontsize=7)
ax.set(xticks=x,xticklabels=['Floor 1','Floors 2–7','EnerNOC'],ylabel='Short-event meter advantage (pp)',ylim=(0,14));ax.legend(ncol=4,frameon=False,loc='upper center',fontsize=8);ax.grid(axis='y',alpha=.18);save(fig,7)
