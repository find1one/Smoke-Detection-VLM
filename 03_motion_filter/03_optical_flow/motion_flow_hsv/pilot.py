from pathlib import Path
import sys,collections
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'motion_dense'))
import run_dense as r
from run_dense import cv,np
cv.setNumThreads(2)
cv.ocl.setUseOpenCL(True)
assert cv.ocl.useOpenCL()
truth,_,_=r.reference()
for v in (sys.argv[1:] or ['fire20','fire23','fire28']):
    cap=r.capture(r.source(r.VIDEOS,v))
    fps=round(cap.get(cv.CAP_PROP_FPS))
    assert fps in (7,9,25)
    length=fps*5
    engine=cv.FarnebackOpticalFlow_create(*r.FLOW_ARGS)
    onset=truth[v].index('1')+1
    frames={}; cache={}; regions=[]; windows=[]
    for i,y in enumerate(truth[v],1):
        ok,f=cap.read()
        assert ok
        frames[i]=cv.UMat(cv.cvtColor(f,cv.COLOR_BGR2GRAY))
        frames.pop(i-length-1,None)
        if i<=length or ((i-1)%fps and (i-onset)%fps):continue
        ids=np.rint(np.linspace(i-length,i,31)).astype(int)
        cache={k:val for k,val in cache.items() if k[0]>=i-length}
        x,y1,q=[np.zeros(f.shape[:2],np.float64) for _ in range(3)]
        for a,b in zip(ids,ids[1:]):
            if (a,b) not in cache:cache[a,b]=engine.calc(frames[a],frames[b],None).get()
            u,w=cv.split(cache[a,b])
            x+=u;y1+=w;q+=u*u+w*w
        mag=np.hypot(x,y1)
        count,lab,stats,_=cv.connectedComponentsWithStats((mag>=10).astype('uint8'),8)
        hsv=cv.cvtColor(f,cv.COLOR_BGR2HSV)
        info=dict(video=v,frame=i,gt=y,offset_s=(i-onset)//fps if (i-onset)%fps==0 else '',regular=int((i-1)%fps==0))
        n=0
        for k in range(1,count):
            left,top,width,height,m=map(int,stats[k])
            if m<=200:continue
            sl=np.s_[top:top+height,left:left+width]
            mask=lab[sl]==k
            def avg(arr):return float(arr[sl][mask].mean())
            var=max(0,avg(q)/30-(avg(x)/30)**2-(avg(y1)/30)**2)
            regions.append(dict(**info,k=k,left=left,top=top,width=width,height=height,pixels=m,mag=avg(mag),var=var,S=avg(hsv[:,:,1]),V=avg(hsv[:,:,2])))
            n+=1
        windows.append(dict(**info,candidates=n))
    cap.release()
    if regions:
        r.write_csv(P/(v+'_regions.csv'),regions)
    else:
        (P/(v+'_regions.csv')).write_text('video,frame,gt,offset_s,regular,k,left,top,width,height,pixels,mag,var,S,V\n',encoding='utf-8')
    r.write_csv(P/(v+'_windows.csv'),windows)
    print(v,len(windows),len(regions),flush=True)

