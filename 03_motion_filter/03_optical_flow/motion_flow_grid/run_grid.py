import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'motion_dense'))
import run_dense as r
from run_dense import cv,np
D=[0.5,1.0,1.5,2.0]
A=[5,10,20,50] # parts per 10,000
def run():
    truth,_,_=r.reference()
    cv.setNumThreads(3)
    cv.ocl.setUseOpenCL(True)
    assert cv.ocl.useOpenCL()
    print(cv.ocl.Device_getDefault().name(),flush=True)
    t=time.perf_counter()
    for v in ['fire20','fire28','fire23','Fire8','Fire1']+[v for v in truth if '0' not in truth[v]]:
        out=ROOT/(v+'.csv')
        if out.exists():continue
        cap=r.capture(r.source(r.VIDEOS,v))
        model=cv.FarnebackOpticalFlow_create(*r.FLOW_ARGS)
        prev=None
        rows=[]
        for i,y in enumerate(truth[v],1):
            ok,f=cap.read()
            assert ok
            cur=cv.UMat(r.prepare(f))
            areas=[0]*4
            if prev is not None:
                mag=cv.magnitude(*cv.split(model.calc(cur,prev,None)))
                for j,d in enumerate(D):
                    areas[j]=r.peak(cv.compare(mag,d,cv.CMP_GT).get())[0]
                    if areas[j]==0:break
            prev=cur
            assert areas==sorted(areas,reverse=True)
            rows.append(dict(video_id=v,frame_id=i,smoke_gt=y,width=f.shape[1],height=f.shape[0],fps=cap.get(cv.CAP_PROP_FPS),**{f'px_{d}':a for d,a in zip(D,areas)}))
            if i%1000==0 or i==len(truth[v]):print(v,i,round(time.perf_counter()-t,1),flush=True)
        assert not cap.read()[0]
        cap.release()
        r.write_csv(out,rows)
if __name__=='__main__':run()
