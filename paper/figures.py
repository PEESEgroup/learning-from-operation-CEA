"""Rebuild the R1 quantitative panels from accompanying CSV files."""
import os, sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FormatStrFormatter

ROOT=Path(__file__).resolve().parent
D=ROOT/'source_data'
OUT=ROOT/'artwork'
OUT.mkdir(exist_ok=True)
def read(k):return pd.read_csv(D/(k+'.csv'))
ink='#162e45'; teal='#00776b'; navy='#185994'; red='#b44c15'; violet='#78538e'; gray='#5d7180'; pale='#dfe6e9'
mpl.rcParams.update({'font.family':['Arial','DejaVu Sans'],'font.sans-serif':['Arial','DejaVu Sans'],
 'font.size':8.0,'axes.titlesize':9,'axes.titleweight':'bold','axes.labelsize':8,
 'xtick.labelsize':7.6,'ytick.labelsize':7.7,'xtick.color':ink,'ytick.color':ink,'text.color':ink,
 'axes.labelcolor':ink,'axes.edgecolor':gray,'axes.linewidth':.65,'axes.spines.right':False,
 'axes.spines.top':False,'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.axisbelow':True,
 'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none','legend.fontsize':7.5,
 'savefig.facecolor':'white','lines.linewidth':1.35,'axes.unicode_minus':True})
def setup(h=69,n=2,rows=1,left=.135,right=.965,bottom=.20,top=.75,gap=.40):
 f,ax=plt.subplots(rows,n,figsize=(158/25.4,h/25.4),squeeze=False)
 f.subplots_adjust(left=left,right=right,bottom=bottom,top=top,wspace=gap,hspace=.73)
 return f,ax.flatten()
def title(a,k,s):
 a.text(0,1.075,k+'   '+s,transform=a.transAxes,fontsize=9.15,va='bottom',fontweight='bold')
def leg(f,labels,y=.994,ncol=None):
 marks=[Line2D([],[],marker=m,ls='none',color=c,ms=4.6,label=t) for t,m,c in labels]
 f.legend(handles=marks,ncol=ncol or len(labels),loc='upper center',bbox_to_anchor=(.50,y),handletextpad=.25,columnspacing=1.5,borderaxespad=.1)
def zero(a):
 a.axvline(0,c=gray,ls='--',lw=.75,zorder=1)
def cat(a,names):
 a.set_yticks(np.arange(len(names)),names)
 a.set_ylim(len(names)-.4,-.6)
 a.tick_params(axis='y',length=0,pad=5)
 a.spines['left'].set_visible(False)
 a.grid(axis='y',lw=.55,color=pale)
def save(f,key):
 f.canvas.draw()
 f.savefig(OUT/(key+'.pdf'))
 f.savefig(OUT/(key+'.svg'))
 f.savefig(OUT/(key+'.png'),dpi=600)
 f.savefig(OUT/(key+'.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
 plt.close(f)
def f7():
 w=read('winter'); ci=read('intervals').set_index('comparator')
 p=w.pivot(index='regime_idx',columns='label',values='profit')
 names=['Zero context','Two-position','Online ridge','Tightened','Deterministic']
 f,(a,b,c,d)=setup(124,rows=2,top=.874,bottom=.107,left=.158,right=.971,gap=.535)
 leg(f,[('Crop regime','o',teal),('Regime mean','D',ink),('Training seed','s',red),('Seed mean and 95% CI','D',navy)],y=.996)
 for ax,k,t in [(a,'a','Selected checkpoint'),(b,'b','Across initializations')]:
  title(ax,k,t);cat(ax,names);zero(ax);ax.set_xlabel('Net value difference (Hfl/m²)')
 for y,key in enumerate(ci.index[:5]):
  v=(p.icmpc_default-p[key]).values
  a.scatter(v,y+np.linspace(-.19,.19,len(v)),s=12,c=teal,edgecolors='white',linewidths=.30,zorder=3)
  a.scatter(v.mean(),y,s=28,c=ink,marker='D',edgecolor='white',linewidth=.5,zorder=4)
  z=ci.loc[key]
  b.scatter(z[['seed0','seed1','seed2']],np.full(3,y-.17),s=12,c=red,marker='s',zorder=4)
  b.errorbar(z['mean'],y+.12,xerr=[[z['mean']-z.lo],[z.hi-z['mean']]],fmt='D',color=navy,ms=4.2,lw=1.1,capsize=2,zorder=4)
 a.set(xlim=(-.169,.249),xticks=[-.1,0,.1,.2]);b.set(xlim=(-.32,.28),xticks=[-.3,-.15,0,.15,.25])
 title(c,'c','Production and inputs');cat(c,['Dry mass','Resource cost','Heat','CO₂ supply']);zero(c);c.grid(False)
 keys=['yield','resource_cost','heating_kwh','co2_kg']
 v,w2=[w.loc[w.label==k].sort_values('regime_idx')[keys].to_numpy() for k in ['icmpc_default','two_position_control']]
 for y,dx in enumerate(((v/w2-1)*100).T):
  avg=100*(v[:,y].mean()/w2[:,y].mean()-1)
  c.scatter(dx,y+np.linspace(-.16,.16,len(dx)),s=12,c=teal,edgecolor='white',lw=.3,zorder=3)
  c.scatter(avg,y,s=26,marker='D',c=ink,edgecolor='white',lw=.5,zorder=4)
  c.text(avg-9 if y==0 else (avg+9.4 if y!=2 else avg-9.4),y,f'{avg:.2f}%' if y==0 else f'{avg:.1f}%',ha='center',va='center',fontsize=7.2)
 c.set(xlim=(-43,10),xticks=[-40,-30,-20,-10,0],xlabel='Change from two-position control (%)')
 title(d,'d','Time outside each band (%)')
 order=['icmpc_default',*list(ci.index)]
 data=w.groupby('label')[['viol_T','viol_RH','viol_CO2']].mean().loc[order].to_numpy()
 heat(d,data,['Contextual',*names,'PI-like'],['Temp.','RH','CO₂'],lambda x:f'{x:.2f}',55,False,7.4)
 d.set_xlabel('Climate variable',labelpad=4)
 save(f,'Fig7')
def heat(a,arr,ys,xs,fmt,vmax,flip=False,fs=8):
 cm=LinearSegmentedColormap.from_list('severity',['#f1f6f7','#abcfd3','#4f949c','#14516b','#12334d'])
 a.imshow(arr,aspect='auto',cmap=cm.reversed() if flip else cm,vmin=0,vmax=vmax,interpolation='nearest')
 for i,row in enumerate(arr):
  for j,v in enumerate(row):
   a.text(j,i,fmt(v),ha='center',va='center',color='white' if (vmax-v if flip else v)>.53*vmax else ink,fontsize=fs)
 a.set_xticks(range(len(xs)),xs);a.set_yticks(range(len(ys)),ys)
 a.tick_params(length=0,pad=4)
 for s in a.spines.values():s.set_visible(False)
def s4():
 g=read('margins');p=g.pivot(index='regime',columns='arm',values='profit')
 f,(a,b)=setup(67,left=.11,gap=.50,right=.971)
 title(a,'a','Contextual minus nominal')
 cat(a,['Regime '+str(i) for i in range(5)]+['Mean']);zero(a)
 x=p.icl_own-p.nominal_own;y=p.icl_common-p.nominal_common
 for n,(v,w) in enumerate(zip([*x,x.mean()],[*y,y.mean()])):
  a.plot([v,w],[n,n],c=gray,lw=1.1)
  a.plot(v,n,'o',ms=5.4,color=navy);a.plot(w,n,'s',ms=4.8,color=red)
 a.set(xlim=(-.008,.044),xticks=[0,.01,.02,.03,.04],xlabel='Net value difference (Hfl/m²)')
 title(b,'b','Common margins')
 names=['Nominal','Observer','Contextual','True model']
 z=g[g.arm.str.endswith('_common')].copy()
 z['co2']=(z.viol_CO2*z.steps/100).round();z['rh']=(z.viol_RH*z.steps/100).round()
 v=z.groupby('arm')[['co2','rh']].sum().loc[['nominal_common','offset_common','icl_common','oracle_common']]
 cat(b,names);b.grid(False)
 b.barh(range(4),v.rh,color=teal,height=.49)
 b.barh(range(4),v.co2,left=v.rh,color=violet,height=.49)
 for i,vv in enumerate(v.sum(axis=1)): b.text(vv+2,i,str(int(vv)),ha='left',va='center')
 b.set(xlim=(0,119),xticks=[0,25,50,75,100],xlabel='Intervals outside a band (of 16,800)')
 leg(f,[('Own margins','o',navy),('Common margins','s',red),('RH violation','s',teal),('CO₂ violation','s',violet)])
 save(f,'FigS4')
def s5():
 data=read('architectures');x=read('architecture_cells').pivot(index='regime',columns='model',values='net')
 f,(a,b)=setup(68,left=.148,right=.96,gap=.37)
 title(a,'a','Normalized forecast error')
 cat(a,['Transformer','GRU','LSTM','TCN','Compact'])
 for i,r in data.iterrows():
  a.plot([r.one_step,r.fifteen_step],[i,i],lw=.95,c=gray)
  a.plot(r.one_step,i,'o',color=teal,ms=4.9);a.plot(r.fifteen_step,i,'s',color=red,ms=4.6)
 a.set(xlabel='Normalized RMSE',xlim=(-.002,.094),xticks=[0,.02,.04,.06,.08])
 title(b,'b','Value and computation')
 for i,(label,dx,dy) in enumerate([('Transformer',-8,-1),('GRU',6,1),('LSTM',4,-9),('TCN',6,1),('Compact',7,6)]):
  e=data.iloc[i]
  b.scatter(e.time_median_ms,e.net,s=23,marker='D',c=navy,zorder=3)
  b.annotate(label,(e.time_median_ms,e.net),xytext=(dx,dy),textcoords='offset points',va='center',ha='right' if dx<0 else 'left',fontsize=7.7)
 b.set(xlim=(85,405),ylim=(5.892,6.017),xticks=[100,200,300,400],yticks=[5.90,5.95,6.00],
       xlabel='Median decision time (ms)',ylabel='Mean net value (Hfl/m²)')
 b.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
 leg(f,[('One step','o',teal),('15 steps','s',red),('Five-regime mean','D',navy)])
 save(f,'FigS5')
def s6():
 p=read('probes').query("arm=='icl_common'"); z=read('integration')
 f,(a,b)=setup(72,left=.12,gap=.38,right=.971,top=.76,bottom=.214)
 title(a,'a','Input perturbation');title(b,'b','Reference dynamics')
 for key,m,c,l in [('co2','o',navy,'CO₂'),('vent','s',red,'Ventilation'),('heat','^',teal,'Heat')]:
  a.plot(p.fraction*100,p['jacobian_rmse_'+key],color=c,marker=m,ms=4,label=l)
 for k,m,c,l in [('baseline','o',navy,'Original'),('vent','s',red,'Ventilation'),('envelope','^',teal,'Envelope'),('transp','D',violet,'Transpiration')]:
  s=z[z.truth==k]; b.plot(s.substeps,s.nrmse,marker=m,c=c,ms=4,label=l)
 for ax,ticks,xlab,ylab in [(a,[1,2,5],'Input change (% of range)','Normalized column RMSE'),(b,[1,2,4],'RK4 substeps per interval','Normalized Jacobian RMSE')]:
  ax.set_xticks(ticks);ax.set_xlabel(xlab);ax.set_ylabel(ylab);ax.set_ylim(0,.05);ax.set_yticks([0,.01,.02,.03,.04,.05])
  ax.legend(loc='lower center',bbox_to_anchor=(.5,1.19),handlelength=1.1,ncol=2 if ax is b else 3,columnspacing=.8,handletextpad=.35,fontsize=7.3,borderaxespad=.0)
 save(f,'FigS6')
def s7():
 p=read('passes');q=read('direct')
 f,(a,b)=setup(70,left=.124,gap=.41,right=.966,top=.756,bottom=.222)
 title(a,'a','Affine approximation error')
 for g,m,c in [(1,'o',navy),(2,'s',red)]:
  y=p.loc[p['pass']==g].iloc[-1];xx=np.arange(3)+(.12 if g==2 else -.12)
  med=y[['T','rh','co2']].values;hi=y[['T90','rh90','co290']].values
  a.vlines(xx,med,hi,color=c,lw=1.45)
  a.scatter(xx,med,marker=m,c=c,s=22,zorder=3)
  a.scatter(xx,hi,marker='_',c=c,s=35,zorder=3)
 a.set(yscale='log',ylim=(.011,790),xlim=(-.45,2.45),ylabel='Absolute error at step 15')
 a.set_xticks([0,1,2],['Temp. (°C)','RH (pp)','CO₂ (ppm)'])
 a.set_yticks([.02,.1,1,10,100,500],['0.02','0.1','1','10','100','500']); a.minorticks_off()
 title(b,'b','Direct minus two-pass MPC')
 y=1000*(q.nlp_economic-q.qp_economic)
 b.axhline(0,c=gray,ls='--',lw=.75)
 b.scatter(q.matched_score_gain,y,color=teal,s=21,edgecolor='white',lw=.5)
 b.annotate('2 decisions',(q.matched_score_gain[y>0].mean(),y[y>0].mean()),xytext=(-10,0),textcoords='offset points',ha='right',va='center',fontsize=7.35)
 b.set(xscale='log',xlim=(.0006,13000),ylim=(-1.65,1.4),xticks=[.001,.1,10,1000],yticks=[-1,0,1],ylabel='Economic term (10⁻³ Hfl/m²)',xlabel='Penalized objective gain')
 b.set_xticklabels(['0.001','0.1','10','1,000']);b.minorticks_off()
 leg(f,[('First pass','o',navy),('Second pass','s',red),('Matched decision','o',teal)])
 save(f,'FigS7')
def s8():
 d=read('coverage');rows=['clean','delay','sensor','forecast','sensor_forecast','vent_shift','envelope_shift','transp_shift']
 labels=['Reference','CO₂ delay','Sensor noise','Forecast noise','Both noise sources','Ventilation +25%','Envelope loss +25%','Transpiration +25%']
 f,(a,)=setup(73,n=1,left=.234,right=.963,top=.867,bottom=.165)
 z=d.pivot(index='variant',columns='horizon',values='joint_pct').loc[rows].to_numpy()
 heat(a,z,labels,['Step 1','Step 5','Step 15'],lambda x:f'{x:.2f}%',100,True,8.3)
 title(a,'','Joint coverage of the four state errors')
 save(f,'FigS8')
def s9():
 w=read('switch')
 f,(a,b)=setup(72,left=.107,gap=.285,right=.972,top=.75,bottom=.19)
 for i,(ax,k,u) in enumerate(zip((a,b),('a','b'),(128,0))):
  title(ax,k,'128 completed transitions' if u else 'No completed transitions')
  for key,col in [('native',navy),('switch',red)]:
   s=w[(w.plant==key)&(w.context==u)];p=s.pivot(index='window_step',columns='regime',values='post_C')
   temp=np.vstack([s[s.window_step==1].sort_values('regime').pre_C.to_numpy(),p.to_numpy()])
   x=np.arange(97)/4.
   ax.fill_between(x,temp.min(axis=1),temp.max(axis=1),lw=0,color=col,alpha=.21)
   ax.plot(x,temp.mean(axis=1),color=col,lw=1.45)
  v=s[s.regime==0].sort_values('window_step').upper_C.to_numpy()
  ax.step(x,np.r_[v,v[-1]],where='post',ls='--',lw=1.15,c=ink)
  ax.set(xlim=(0,24),ylim=(9,25.5),xticks=[0,6,12,18,24],yticks=[10,15,20,25],xlabel='Hours since switch')
 a.set_ylabel('Air temperature (°C)')
 f.legend(handles=[Line2D([],[],ls=ls,c=c,label=t) for ls,c,t in [('-',navy,'Original model'),('-',red,'Fitted model'),('--',ink,'Upper limit')]],ncol=3,loc='upper center',bbox_to_anchor=(.50,1.01))
 save(f,'FigS9')
def s10():
 d=read('windows');rows=['clean','sensor','delay','dropout','deadband','fallback']
 z=d.pivot(index='arm',columns='regime',values='joint10').loc[rows]
 n=np.rint((100-z.to_numpy())*.96)
 f,(a,)=setup(65,n=1,left=.257,right=.962,top=.85,bottom=.16)
 heat(a,n,['No fault','Sensor noise','CO₂ delay','Four missing samples','Actuator deadband','Forced fallback'],['Regime '+str(i) for i in z.columns],lambda v:f'{v:.0f}',6,False,8.3)
 title(a,'','Intervals outside at least one climate band (of 96)')
 save(f,'FigS10')
def s11():
 co=read('emission_equations')
 f,(a,b)=setup(62,left=.129,gap=.43,right=.967,top=.822,bottom=.219)
 for ax,(_,row),key,t,l,yl in zip([a,b],co.iterrows(),['a','b'],['Per cultivated area','Per unit of dry mass'],['kg CO₂e/m²','kg CO₂e/kg dry mass'],[(-.035,.112),(-.18,.104)]):
  title(ax,key,t);root=-row.intercept/row.slope
  ax.axhline(0,c=gray,ls='--',lw=.8)
  ax.plot([0,1.8],[row.intercept,row.intercept+1.8*row.slope],c=navy,lw=1.8)
  ax.scatter(root,0,s=29,zorder=4,c=red,edgecolors='white',lw=.5)
  ax.annotate(f'{root:.2f}',(root,0),xytext=(0,11),textcoords='offset points',ha='center',color=red,weight='bold',fontsize=8)
  ax.set(xlim=(0,1.8),ylim=yl,xticks=[0,.5,1,1.5],xlabel='Supply factor (kg CO₂e/kg CO₂)',ylabel='Difference ('+l+')')
 save(f,'FigS11')
if __name__=='__main__':
 for fn in [f7,s4,s5,s6,s7,s8,s9,s10,s11]:
  if len(sys.argv)==1 or fn.__name__ in sys.argv:fn()


