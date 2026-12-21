from run import *
from collections import Counter
W=r.read_csv(P/'decisions.csv')
rows=[]
for mode in ['regular','aligned']:
 for group in ['all','other7','lapse4']:
    a=[x for x in W if x[mode]=='1' and (group=='all' or x['group']==group)]
    for label in ['early','0','1']:
        if mode=='aligned' and label!='early':continue
        selected=[x for x in a if (x['gt']==label if label!='early' else int(x['onset'])!=1 and 0<=int(x['frame'])-int(x['onset'])<5*int(x['fps']))]
        for left in ['var8','var8.8','sum4']:
            for right in ['naive','D10','D12']:
                c=Counter(x[left]+x[right] for x in selected)
                rows.append(dict(group=group,mode=mode,label=label,left=left,right=right,both=c['11'],left_only=c['10'],right_only=c['01'],neither=c['00']))
r.write_csv(P/'paired.csv',rows)
