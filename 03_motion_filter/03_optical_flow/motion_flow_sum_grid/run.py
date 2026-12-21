from pathlib import Path
import sys,time
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'motion_dense'))
import run_dense as r
from run_dense import cv,np
V=['fire20','fire23','fire28']
D=[2,4,6,8,10]
A=[2,5,10,20]
previous=P.parent/'motion_flow_hsv'
def compute(v,labels):
    cap=r.capture(r.source(r.VIDEOS,v))
    fps=round(cap.get(cv.CAP_PROP_FPS))
    length=5*fps
    engine=cv.FarnebackOpticalFlow_create(*r.FLOW_ARGS)
    onset=labels.index('1')+1
    frames={};cache={};rows=[]
    t=time.perf_counter()
    for i,y in enumerate(labels,1):
        ok,f=cap.read()
        assert ok
        frames[i]=cv.UMat(cv.cvtColor(f,cv.COLOR_BGR2GRAY))
        frames.pop(i-length-1,None)
        if i<=length or ((i-1)%fps and (i-onset)%fps):continue
        ids=np.rint(np.linspace(i-length,i,31)).astype(int)
        cache={k:val for k,val in cache.items() if k[0]>=i-length}
        x=np.zeros(f.shape[:2],np.float64)
        z=np.zeros_like(x)
        for a,b in zip(ids,ids[1:]):
            if (a,b) not in cache:cache[a,b]=cv.split(engine.calc(frames[a],frames[b],None).get())
            u,w=cache[a,b]
            x+=u;z+=w
        mag=np.hypot(x,z)
        areas=[]
        for d in D:
            stats=cv.connectedComponentsWithStats((mag>=d).astype('uint8'),connectivity=8)[2]
            areas.append(int(stats[1:,4].max(initial=0)))
        assert areas==sorted(areas,reverse=True)
        rows.append(dict(video=v,frame=i,gt=y,offset_s=(i-onset)//fps if (i-onset)%fps==0 else '',regular=int((i-1)%fps==0),fps=fps,width=f.shape[1],height=f.shape[0],**dict(zip(['px'+str(d) for d in D],areas))))
        if len(rows)%300==0:print(v,len(rows),round(time.perf_counter()-t),flush=True)
    assert not cap.read()[0]
    cap.release()
    old=r.read_csv(previous/(v+'_windows.csv'))
    assert len(old)==len(rows)
    assert all(all(str(a[k])==b[k] for k in ('video','frame','gt','offset_s','regular')) for a,b in zip(rows,old))
    r.write_csv(P/(v+'.csv'),rows)
    print(v,len(rows),'mismatches',sum((a['px10']>200)!=(int(b['candidates'])>0) for a,b in zip(rows,old)),flush=True)
if __name__=='__main__':
    cv.setNumThreads(2)
    cv.ocl.setUseOpenCL(True)
    assert cv.ocl.useOpenCL()
    print(cv.ocl.Device_getDefault().name(),flush=True)
    truth,_,_=r.reference()
    for v in sys.argv[1:] or ['fire28','fire20','fire23']:compute(v,truth[v])
