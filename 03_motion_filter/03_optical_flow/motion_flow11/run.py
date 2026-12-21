from pathlib import Path
import sys,time
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'motion_dense'))
import run_dense as r
from run_dense import cv,np
prev=P.parent/'motion_flow_variance'
def compute(v,labels):
    cap=r.capture(r.source(r.VIDEOS,v))
    fps=round(cap.get(cv.CAP_PROP_FPS))
    assert fps==cap.get(cv.CAP_PROP_FPS)
    onset=labels.index('1')+1
    end=next((j for j in range(onset,len(labels)) if labels[j]!='1'),len(labels))
    old={int(x['frame']):x for x in r.read_csv(prev/(v+'.csv'))} if (prev/(v+'.csv')).exists() else {}
    old={i:x for i,x in old.items() if int(x["px4"])<=214748}
    regular=set(range(1,len(labels)+1,fps))
    aligned=set(range(onset,end+1,fps)) if labels[0]=='0' else set()
    wanted=regular|aligned
    if '--repair' in sys.argv:
        old={int(x['frame']):x for x in r.read_csv(P/(v+'.csv')) if int(x['px4'])<=214748}
    todo=wanted-set(old)-{1}
    ids={i:np.rint(np.linspace(max(1,i-5*fps),i,min(31,i))).astype(int) for i in todo}
    need={j for a in ids.values() for j in a}
    engine=cv.FarnebackOpticalFlow_create(*r.FLOW_ARGS)
    frames={};cache={};rows=[];start=time.perf_counter()
    for i,y in enumerate(labels,1):
        assert cap.grab()
        if i in need:
            ok,f=cap.retrieve();assert ok
            frames[i]=cv.UMat(cv.cvtColor(f,cv.COLOR_BGR2GRAY))
        frames.pop(i-5*fps-1,None)
        if i not in wanted:continue
        source='start' if i==1 else ('cached' if i in old else 'new')
        if '--repair' in sys.argv and i in old:source=old[i]['source']
        if i==1:peak=count=0;best=0.
        elif i in old:
            a=old[i];assert a['gt']==y and int(a['fps'])==fps
            peak,count,best=int(a['px4']),int(a['candidates']),float(a['score'])
        else:
            cache={k:val for k,val in cache.items() if k[0]>=i-5*fps}
            x,z,q=np.zeros((3,*f.shape[:2]),np.float64)
            for a,b in zip(ids[i],ids[i][1:]):
                if (a,b) not in cache:cache[a,b]=cv.split(engine.calc(frames[a],frames[b],None).get())
                u,w=cache[a,b]
                x+=u;z+=w;q+=u*u+w*w
            steps=len(ids[i])-1
            mag=np.hypot(x,z)
            n,lab,stats,_=cv.connectedComponentsWithStats((mag>=4).astype('uint8'),connectivity=8)
            peak=int(stats[1:,4].max(initial=0));best=0.;count=0
            for k in np.flatnonzero(stats[1:,4].astype(np.int64)*10000>=5*mag.size)+1:
                l,t,bw,bh,m=map(int,stats[k])
                sl=np.s_[t:t+bh,l:l+bw]
                mask=lab[sl]==k
                def avg(a):return float(a[sl][mask].mean())
                var=max(0.,avg(q)/steps-(avg(x)/steps)**2-(avg(z)/steps)**2)
                best=max(best,avg(mag)/var if var else float('inf'));count+=1
        rows.append(dict(video=v,frame=i,gt=y,fps=fps,regular=int(i in regular),aligned=int(i in aligned),onset=onset,source=source,px4=peak,candidates=count,score=best))
        if len(rows)%50==0 and source=='new':print(v,i,len(rows),round(time.perf_counter()-start),flush=True)
    assert not cap.read()[0]
    cap.release()
    r.write_csv(P/(v+'.csv'),rows)
    print(v,len(rows),len(todo),round(time.perf_counter()-start),flush=True)
if __name__=='__main__':
    cv.setNumThreads(2);cv.ocl.setUseOpenCL(True);assert cv.ocl.useOpenCL()
    print(cv.ocl.Device_getDefault().name(),flush=True)
    truth,_,_=r.reference()
    for v in [k for k in sys.argv[1:] if k!="--repair"] or ['fire20','fire23','fire28','Fire5','Fire1','Fire8','Fire2','Fire7','fire22','fire26','fire29']:
        compute(v,truth[v])
