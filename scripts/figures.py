"""Draw all manuscript figures. Figure 2 is local-only unless its inputs are regenerated."""
from pathlib import Path
import json,csv,argparse
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,colors,font_manager,patches
import numpy as np
P=Path(__file__).resolve().parents[1];R=P/'results';parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=P/'figures');parser.add_argument('--contours',type=Path);parser.add_argument('--zh',action='store_true');opt=parser.parse_args();out=opt.out;out.mkdir(parents=True,exist_ok=True)
def t(a,b):return b if opt.zh else a
def table(name):
 with (R/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
blue='#244D79';teal='#006F68';orange='#B74717';paper='#F1F4F6';gray='#8C9FAF';ink='#162C40'
plt.rcParams.update({'font.family':'Microsoft YaHei' if opt.zh else 'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.unicode_minus':False,'axes.edgecolor':gray,'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'xtick.labelsize':8,'ytick.labelsize':8,'axes.titlesize':9.3,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'xtick.major.size':2.5,'ytick.major.size':2.5,'mathtext.fontset':'dejavusans'})
def save(f,name):
 f.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.035,metadata={'CreationDate':None,'Creator':'Matplotlib'});f.savefig(out/(name+'.png'),dpi=450,bbox_inches='tight',pad_inches=.035);plt.close(f)
def arr(s):return np.array([[int(x) for x in row]for row in s.split('/')])
def title(ax,u):ax.set_title(u,loc='left',pad=8)
def grid(ax):ax.set_axisbelow(True);ax.grid(axis='y',color='#DBE3EA',lw=.6)
def pic(ax,a,label,hi):
 ax.imshow(a,cmap=colors.ListedColormap(['#E8EEF2',hi]),vmin=0,vmax=1,interpolation='none');ax.set_xticks(np.arange(-.5,6),minor=True);ax.set_yticks(np.arange(-.5,5),minor=True);ax.set_xticks([]);ax.set_yticks([]);ax.tick_params(which='minor',length=0);ax.grid(which='minor',color='white',lw=.8);ax.set_title(label,pad=3,fontsize=8.2,fontweight='normal');[s.set_visible(False) for s in ax.spines.values()]
def toy():
 c=json.loads((R/'v4_pixel_pilot.json').read_text())['curve'];row=next(q for q in table('v4_pixel_masks.csv')if q['row']=='5');f=plt.figure(figsize=(6.45,2.42));g=f.add_gridspec(2,5,height_ratios=[1,1],width_ratios=[1,1,.35,1.42,1.42],wspace=.25,hspace=.62)
 for i,(mask,l,col) in enumerate([(row['A'],r'$A=R$',blue),(row['B'],r'$B$',blue),(c[0]['example'],r'$r_5=0$',gray),(c[6]['example'],r'$r_5=6$',teal)]):pic(f.add_subplot(g[i//2,i%2]),arr(mask),l,col)
 f.text(.122,.993,t('(a)  Image 5, area 25','(a)  第 5 幅图，面积为 25'),weight='bold',fontsize=9.3); ax=f.add_subplot(g[:,3:]);x=[v['saving'] for v in c];y=[v['J']for v in c];ax.axhline(3,color=teal,lw=1.35,ls='--');ax.plot(x,y,color=blue,ls=':',lw=1.1,zorder=1);ax.scatter(x,y,s=24,color=blue,zorder=2);ax.scatter([6],[3],s=55,color=orange,zorder=3,marker='D',ec='white',lw=.8);ax.set_ylim(2.82,4.31);ax.set_xlim(-.38,8.38);ax.set_xticks(range(9));ax.set_yticks([3,4]);ax.set_xlabel(t('Saving on the hidden row, $r_5$','隐藏行的节省量 $r_5$'));ax.set_ylabel(t('Number of records','记录数'));ax.text(.12,3.11,t('$K=3$ throughout','各点均为 $K=3$'),color=teal);ax.text(1.3,3.68,r'$J=4$',color=blue);ax.annotate('$J=3$',(6,3.06),xytext=(6.1,3.5),fontsize=8.7,ha='center',color=orange,arrowprops={'arrowstyle':'->','color':orange,'lw':.8});title(ax,t('(b)  Smallest certifying release','(b)  可核实最小值的最短披露'));save(f,'fig1-toy')
def case():
 if not opt.contours:return
 z=np.load(opt.contours);a,b,r,y=[z[k] for k in 'ABRY'];l,L,x,U,u=z['vals']*1000;assert int((r&y).sum())==2541 and y.sum()==2563
 f=plt.figure(figsize=(6.45,2.48));g=f.add_gridspec(1,3,width_ratios=[1,1,1.37],wspace=.23);y0,x0=np.nonzero(a|b|r|y);mid=((x0.min()+x0.max())/2,(y0.min()+y0.max())/2);d=max(x0.max()-x0.min(),y0.max()-y0.min())/2+3
 for n,grp in enumerate([[(a,blue,'-',r'${A}$'),(b,orange,'--',r'${B}$')],[(r,blue,'-',r'${R}$'),(y,teal,'--',r'${Y}$')]]):
  ax=f.add_subplot(g[n]);ax.set_aspect('equal');ax.set_facecolor(paper);ax.set_xlim(mid[0]-d,mid[0]+d);ax.set_ylim(mid[1]+d,mid[1]-d);ax.set_xticks([]);ax.set_yticks([]);[s.set_visible(False) for s in ax.spines.values()]
  for mask,col,ls,lab in grp:ax.contour(mask,[.5],colors=col,linewidths=1.05,linestyles=ls);ax.plot([],[],color=col,ls=ls,label=lab,lw=1.5)
  if n==1:ax.contourf(y.astype(int)-r.astype(int),[-1.5,-.5,.5,1.5],colors=[blue,'white',teal],alpha=.17)
  ax.legend(loc='upper center',bbox_to_anchor=(.5,-.035),frameon=False,ncol=2,fontsize=8.4,handlelength=1.65,columnspacing=1.1,borderaxespad=0);title(ax,[t('(a)  Predictions','(a)  模型预测'),t('(b)  Reference masks','(b)  参考掩膜')][n]);ax.plot([mid[0]-d+2,mid[0]-d+12],[mid[1]+d-3]*2,color=ink,lw=1.25)
 ax=f.add_subplot(g[2]);ax.set_position([.62,.208,.37,.64]);title(ax,t('(c)  One admissible loss','(c)  可行的损失取值'));ax.set_xlim(1.26,3.03);ax.set_ylim(-.48,2.6);ax.set_yticks([]);ax.set_xticks([1.5,2,2.5,3]);ax.spines['left'].set_visible(False);ax.set_xlabel(t('Loss  ($\\times 10^{-3}$)','损失  ($\\times 10^{-3}$)'),labelpad=2);ax.axvspan(L,U,color='#D5EAE6');ax.hlines(1.7,1.26,U,color=blue,lw=2);ax.hlines(.68,L,3.03,color=orange,lw=2);ax.scatter([U,L],[1.7,.68],s=25,ec=[blue,orange],fc=[blue,'white'],lw=1.2,zorder=4);ax.text(1.29,1.88,t('151 suffice','151 份足够'),color=blue,fontsize=8.4);ax.text(1.64,.88,t('150 fail','150 份不够'),color=orange,fontsize=8.4);ax.vlines(x,-.42,2.49,color=teal,lw=1,linestyle=':');ax.scatter([x],[.05],marker='D',s=23,c=teal);ax.text(x+.07,-.04,'2.022',fontsize=8.1,color=teal);save(f,'fig2-case')
def policy():
 c=[r for r in table('v4_full_policy_pairs.csv') if r['group']=='confirm' and r['status']=='stable'];assert len(c)==32; f,axes=plt.subplots(1,2,figsize=(6.45,2.65));f.subplots_adjust(wspace=.29)
 for ax,k,lab,y,ticks in zip(axes,['J','extra'],[t('(a)  Complete disclosures, $J$','(a)  完整披露量 $J$'),t('(b)  Additional evidence, $J-K$','(b)  补充证据量 $J-K$')],[(-8,315),(-1,26)],[range(0,301,60),range(0,26,5)]):
  arr1=np.array([[int(r[k+str(j)]) for j in range(3)] for r in c]);grid(ax);ax.plot(range(3),arr1.T,color=gray,alpha=.58,linewidth=.7);avg=arr1.mean(0);ax.plot(range(3),avg,color=teal if k=='J' else orange,lw=2.2,marker='o',ms=5,markeredgecolor='white',zorder=4);title(ax,lab);ax.set_xlim(-.19,2.19);ax.set_ylim(*y);ax.set_yticks(list(ticks));ax.set_xticks([0,1,2],t(['Base','Area','Area + overlap'],['基础','面积','面积和交集']));ax.tick_params(axis='x',labelsize=7.8);ax.set_ylabel(t('Records per setting','每项设置的记录数'),fontsize=8.2,labelpad=2)
  for j,value in enumerate(avg):ax.annotate(f'{value:.1f}',(j,value),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8.2,fontweight='bold',bbox=dict(fc='white',ec='none',pad=.35,alpha=.90))
 save(f,'fig3-policy')
def timing():
 rows=[r for r in table('v4_timing_paired.csv') if int(r['total']) and not int(r['old8'])];assert len(rows)==243;f,ax=plt.subplots(figsize=(6.44,2.33));axis=[('original',t('Development','开发组')),('transfer',t('Transfer','迁移组')),('confirm',t('Confirmation','确认组'))];ax.axvline(1,color=orange,ls='--',lw=1);ax.grid(axis='x',lw=.45,color='#D6E0E7');ax.set_axisbelow(True);ax.spines['left'].set_visible(False);ax.set_yticks([2,1,0]);ax.set_yticklabels([v for k,v in axis]);ax.tick_params(axis='y',length=0);ax.set_ylim(-.47,2.53)
 for j,(key,label) in enumerate(axis):
  q=sorted(float(r['full_B_over_C_total'])for r in rows if r['group']==key);yy=2-j;off=(((np.arange(len(q))*17)%29)/28-.5)*.5;ax.scatter(q,yy+off,c=[orange if v<1 else blue for v in q],s=9,lw=.1,alpha=.68);ax.scatter([np.median(q)],[yy],s=53,marker='D',ec='white',lw=.8,color=teal,zorder=5);ax.text(.995,(yy+.32+0.47)/3, f'{np.median(q):.3f}  (n={len(q)})',transform=ax.transAxes,ha='right',va='center',fontsize=8.2,color=teal)
 ax.set_xlabel(t('Time ratio, cached direct / batch','耗时比，共享中间量的逐项法 / 批量法'));save(f,'fig4-runtime')
toy();case();policy();timing()
