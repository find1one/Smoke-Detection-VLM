from run import *
videos=['fire20','fire23','fire28','fire22','fire26','fire29','Fire5']
rows=sum([b.read_csv(H/f'{v}.csv') for v in videos],[])
y=np.array([r['y'] for r in rows])
v=np.array([r['video'] for r in rows])
first=np.array([r['frame']=='1' for r in rows])
size=np.array([int(r['pixels']) for r in rows])
print(len(y),np.unique(y,return_counts=True))
def score(k):
    a=np.array([int(r[k]) for r in rows])*100000//size
    a[first]=100001
    return a
base=score('dense0')
def metrics(a,t):
    hit=a>=t
    r=dict(area=t/1000,tp=sum_np(hit,'1'),fp=sum_np(hit,'0'),calls=int(hit.sum()))
    for name in videos[:3]:
        start=np.flatnonzero((v==name)&(y=='1'))[0]
        end=np.flatnonzero((v!=name)|(y!='1')) 
        stop=end[end>start][0]
        hits=np.flatnonzero(hit[start:stop])
        r[name]=int(hits[0]) if len(hits) else 99999
    return r
def sum_np(hit,label):return int((hit&(y==label)).sum())
out=[]
for mode in ['dense','four']:
    for t in levels:
        a=score(mode+str(t))
        for setting in ['fixed','95','sameTP']:
            area=28 if setting=='fixed' else int(np.sort(a[y=='1'])[-(int(np.ceil(.95*(y=='1').sum())) if setting=='95' else 19945)])
            if area<1:continue
            r=metrics(a,area)
            eq=int(np.sort(base[y=='1'])[-r['tp']])
            out.append(dict(mode=mode,R=t,setting=setting,**r,base_area=eq/1000,base_fp=metrics(base,eq)['fp']))
b.write_csv(H/'summary.csv',out)
detail=[]
for k,t in [('dense0',28),('dense2',28),('dense2',26),('dense0',15),('dense3',15)]:
    a=score(k)
    print(k,metrics(a,t))
    for name in videos:
        hit=(v==name)&(a>=t)
        detail.append(dict(video=name,key=k,area=t/1000,tp=sum_np(hit,'1'),fp=sum_np(hit,'0'),calls=int(hit.sum())))
b.write_csv(H/'detail.csv',detail)
