from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import sys,cv2 as cv,numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'motion_dense'))
import run_dense as b
videos=['Fire8','Fire7','Fire1','Fire2','fire23','fire22','fire20','fire28','fire26','fire29','Fire5']
def run(v):
    rows=b.read_csv(H.parent/'motion_threshold20/parts'/f'{v}.csv')
    cap=b.capture(b.source(b.VIDEOS,v))
    fps=int(float(rows[0]['fps']))
    assert fps==float(rows[0]['fps'])
    buf=deque(maxlen=fps*5+1)
    ref=b.capture(b.source(b.VIDEOS,v))
    out=[]
    for i,r in enumerate(rows):
        ok,img=cap.read()
        assert ok and i+1==int(r['frame_id'])
        g=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
        buf.append(g)
        if i==0 or i>20*fps:
            ok,img=ref.read()
            assert ok
            past=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
        assert not i or int(r['reference'])==max(1,i+1-20*fps)
        mask=cv.morphologyEx(cv.threshold(cv.absdiff(g,past),12,255,cv.THRESH_BINARY)[1],cv.MORPH_OPEN,np.ones((5,5),np.uint8))
        assert cv.countNonZero(mask)==int(r['sum5_12'])
        total=np.zeros_like(g,dtype=np.uint16)
        prev=g
        for j in range(0,len(buf)-1,fps):
            cur=buf[-1-min(len(buf)-1,j+fps)]
            total+=cv.absdiff(prev,cur)
            prev=cur
        a=cv.absdiff(g,prev)
        keep=(a>0)&(a.astype(np.uint16)*5>=4*total)&(mask>0)
        score=int(np.count_nonzero(keep))
        out.append(dict(video=v,frame=i+1,group=r['group'],gt=r['smoke_gt'],pixels=g.size,area=score,hybrid=int(i==0 or score*100000>=4*g.size)))
        if (i+1)%1000==0:print(v,i+1,flush=True)
    assert not cap.read()[0]
    cap.release()
    ref.release()
    if v not in videos[:4]:
        old=b.read_csv(H.parent/'motion_ratio_hybrid'/f'5s_{v}.csv')
        assert len(old)==len(out) and all(int(x['step80'])==z['area'] for x,z in zip(old,out))
    b.write_csv(H/f'{v}.csv',out)
    print('done',v,len(out),flush=True)
if __name__=='__main__':
    cv.setNumThreads(1)
    with ThreadPoolExecutor(5) as pool:list(pool.map(run,videos))
