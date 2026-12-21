from pathlib import Path
import sys,time
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'motion_dense'))
import run_dense as r
from run_dense import cv,np
V=['fire20','fire23','fire28']
previous=P.parent/'motion_flow_sum_grid'
def compute(v,labels):
    cap=r.capture(r.source(r.VIDEOS,v))
    fps=round(cap.get(cv.CAP_PROP_FPS))
    length=5*fps
    engine=cv.FarnebackOpticalFlow_create(*r.FLOW_ARGS)
    onset=labels.index('1')+1
    regions=[];frames={};cache={};rows=[]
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
        z=np.zeros_like(x);q=np.zeros_like(x)
        for a,b in zip(ids,ids[1:]):
            if (a,b) not in cache:cache[a,b]=cv.split(engine.calc(frames[a],frames[b],None).get())
            u,w=cache[a,b]
            x+=u;z+=w;q+=u*u+w*w
        mag=np.hypot(x,z)
        n,lab,stats,_=cv.connectedComponentsWithStats((mag>=4).astype('uint8'),connectivity=8)
        best=0.;count=0
        for k in np.flatnonzero(stats[1:,4]*10000>=5*mag.size)+1:
            l,t0,w0,h,m=map(int,stats[k])
            sl=np.s_[t0:t0+h,l:l+w0]
            mask=lab[sl]==k
            def avg(a):return float(a[sl][mask].mean())
            mu,mv,ms=avg(x)/30,avg(z)/30,avg(q)/30
            var=max(0.,ms-mu**2-mv**2)
            magnitude=avg(mag)
            ratio=magnitude/var if var else float('inf')
            regions.append(dict(video=v,frame=i,k=k,left=l,top=t0,width=w0,height=h,area=m,mag=magnitude,mean_u=mu,mean_v=mv,mean_square=ms,var=var,ratio=ratio))
            best=max(best,ratio);count+=1
        rows.append(dict(video=v,frame=i,gt=y,offset_s=(i-onset)//fps if (i-onset)%fps==0 else '',regular=int((i-1)%fps==0),fps=fps,px4=int(stats[1:,4].max(initial=0)),candidates=count,score=best))
        if len(rows)%300==0:print(v,len(rows),round(time.perf_counter()-t),flush=True)
    assert not cap.read()[0]
    cap.release()
    old=r.read_csv(previous/(v+'.csv'))
    assert len(old)==len(rows)
    assert all(all(str(a[k])==b[k] for k in ('video','frame','gt','offset_s','regular','px4')) for a,b in zip(rows,old))
    r.write_csv(P/(v+'.csv'),rows)
    r.write_csv(P/(v+'_regions.csv'),regions)
    print(v,len(rows),len(regions),flush=True)
if __name__=='__main__':
    cv.setNumThreads(2)
    cv.ocl.setUseOpenCL(True)
    assert cv.ocl.useOpenCL()
    print(cv.ocl.Device_getDefault().name(),flush=True)
    truth,_,_=r.reference()
    for v in sys.argv[1:] or ['fire28','fire20','fire23']:compute(v,truth[v])
