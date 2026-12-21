import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
plt.rcParams['font.family']='Microsoft YaHei'
d=pd.read_csv('local.csv',dtype={'gt':str})
fig,axes=plt.subplots(5,2,figsize=(10,9),sharex=True)
for i,(v,g) in enumerate(d.groupby('video')):
 for j,k in enumerate(['contrast','detail']):
  ax=axes[i,j]
  ax.axvline(0,color='#535f72',ls='--',lw=1)
  ax.axhline(0,color='#aabbcc',lw=.7)
  for col,color,label in [(k,'#00797b','烟源附近'),(k+'_bg','#d87630','邻近背景')]:
   vals=(g[col]/g.loc[g['gt']=='0',col].mean()-1)*100
   ax.plot(g.sec,vals.where(g['gt']!='U'),lw=1.3,color=color,label=label)
  ax.spines[['top','right']].set_visible(False)
  ax.set_xlim(-5,5)
  ax.set_ylabel(v if not j else '')
  if not i:ax.set_title(['局部对比度','纹理细节'][j])
  if i==4:ax.set_xlabel('相对起烟时间（播放秒）')
fig.suptitle('相对起烟前均值的变化（%）',fontsize=16,y=.99)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.965),ncol=2,frameon=False)
fig.tight_layout(rect=(0,0,1,.935))
fig.savefig('local.png',dpi=110)
