from run import H,b,np,levels
videos=['fire20','fire23','fire28','fire22','fire26','fire29','Fire5']
old=H.parent/'motion_ratio20'
truth=sum([b.read_csv(old/f'{name}.csv') for name in videos],[])
y=np.array([r['y'] for r in truth])
v=np.array([r['video'] for r in truth])
first=np.array([r['frame']=='1' for r in truth])
size=np.array([int(r['pixels']) for r in truth])
pos=y=='1'
neg=y=='0'
assert (len(y),pos.sum(),neg.sum())==(27574,20943,6481)
events={}
for name in videos[:3]:
    start=np.flatnonzero((v==name)&pos)[0]
    stop=start+np.flatnonzero(~pos[start:])[0]
    events[name]=slice(start,stop)
def stats(hit):
    tp=int((hit&pos).sum())
    fp=int((hit&neg).sum())
    r=dict(tp=tp,fp=fp,recall=round(100*tp/pos.sum(),3),fpr=round(100*fp/neg.sum(),3),calls=int(hit.sum()))
    for n,s in events.items():
        ix=np.flatnonzero(hit[s])
        r[n]=int(ix[0]) if len(ix) else 'miss'
    return r
def cutoff(a,train):
    p=a[pos&train]
    k=len(p)//20
    return int(np.partition(p,k)[k])
upper=[];grid=[];best=[];folds=[];detail=[]
for sec in [3,5]:
    rows=sum([b.read_csv(H/f'{sec}s_{name}.csv') for name in videos],[])
    assert len(rows)==len(truth) and all(x[k]==z[k] for x,z in zip(rows,truth) for k in ['frame','video','pixels','y','dense0'])
    upper.append(dict(sec=sec,**stats(first | np.array([int(r['dense0'])>0 for r in rows]))))
    scores={}
    for mode in ['dense','step']:
        for t in levels:
            a=np.array([int(r[mode+str(t)]) for r in rows])*100000//size
            a[first]=100001
            if t:assert np.all(a<=prev)
            prev=a
            scores[mode,t]=a
            for kind,h in [('fixed',28),('target95',cutoff(a,True)),('sameTP',int(np.sort(a[pos])[-19945])),('minimum',1)]:
                if h:grid.append(dict(sec=sec,mode=mode,R=t/100,setting=kind,area=h/1000,**stats(a>=h)))
    assert np.array_equal(scores['dense',0],scores['step',0])
    for mode in ['base','dense','step']:
        options={0:scores['dense',0]} if mode=='base' else {t:scores[mode,t] for t in levels}
        def choose(train):
            choices=[]
            for t,a in options.items():
                h=cutoff(a,train)
                if not h:continue
                m=(a>=h)&train
                choices.append(((m&neg).sum(),-(m&pos).sum(),m.sum(),t,h))
            if not choices:return 0,1,False
            return (*min(choices)[-2:],True)
        t,h,ok=choose(True)
        hit=options[t]>=h
        test=np.zeros_like(pos)
        feasible=0
        for n in videos:
            mask=v==n
            u,j,f=choose(~mask)
            feasible+=int(f)
            test[mask]=options[u][mask]>=j
            folds.append(dict(sec=sec,mode=mode,held=n,R=u/100,area=j/1000,train_ok=f,tp=int((test&mask&pos).sum()),fp=int((test&mask&neg).sum())))
            detail.append(dict(sec=sec,mode=mode,video=n,R=t/100,area=h/1000,tp=int((hit&mask&pos).sum()),fp=int((hit&mask&neg).sum())))
        result=dict(sec=sec,mode=mode,R=t/100,area=h/1000,ok=ok,**stats(hit),feasible_folds=feasible,**{'cv_'+k:z for k,z in stats(test).items()})
        best.append(result)
    print(sec,flush=True)
for name,data in [('upper',upper),('grid',grid),('best',best),('folds',folds),('detail',detail)]:
    b.write_csv(H/(name+'.csv'),data)


compare=[]
for s in [3,5]:
    for name in videos:
        rs=b.read_csv(H/f'{s}s_{name}.csv')
        label=y[v==name]
        for key,h in [('dense0',28),('dense0',4),('step80',4),('dense2',28)]:
            hit=np.array([int(r[key])*100000>=h*int(r['pixels']) for r in rs])
            hit[0]=True
            early=''
            if name in events:
                start=np.flatnonzero(label=='1')[0]
                fps=int(float(b.read_csv(H.parent/'motion_threshold20/parts'/f'{name}.csv')[0]['fps']))
                early=int(hit[start:min(start+fps*20,start+events[name].stop-events[name].start)].sum())
            compare.append(dict(seconds=s,video=name,key=key,area=h/1000,tp=int((hit&(label=='1')).sum()),fp=int((hit&(label=='0')).sum()),calls=int(hit.sum()),first20s=early))
b.write_csv(H/'compare.csv',compare)
