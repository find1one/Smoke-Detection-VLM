from pathlib import Path
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2 as cv
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'motion_dense'))
import run_dense as b
levels=[0,1,2,3,5,8,10,15,20,30,40,50,60,70,80,90]
def run(v):
    rows=b.read_csv(H.parent/'motion_threshold20/parts'/f'{v}.csv')
    cap=b.capture(b.source(b.VIDEOS,v))
    fps=int(float(rows[0]['fps']))
    assert fps==float(rows[0]['fps'])
    buf=deque(maxlen=20*fps+1)
    out={3:[],5:[]}
    for i,row in enumerate(rows):
        ok,img=cap.read()
        assert ok and i+1==int(row['frame_id'])
        g=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
        if not i: totals={s:np.zeros_like(g,dtype=np.uint32) for s in out}
        else: inc=cv.absdiff(g,buf[-1])
        buf.append(g)
        assert not i or int(row['reference'])==max(1,i+1-20*fps)
        d=cv.absdiff(g,buf[0])
        mask=cv.morphologyEx(cv.threshold(d,12,255,cv.THRESH_BINARY)[1],cv.MORPH_OPEN,np.ones((5,5),np.uint8))
        coords=np.nonzero(mask)
        now=g[coords].astype(np.int32)
        assert len(now)==int(row['sum5_12'])
        for s,total in totals.items():
            lag=s*fps
            if i: total+=inc
            if i>lag: total-=cv.absdiff(buf[-lag-2],buf[-lag-1])
            k=min(i,lag)
            if i in (lag,lag+1,len(rows)-1):
                check=np.zeros_like(total)
                for j in range(k): check+=cv.absdiff(buf[-1-j],buf[-2-j])
                assert np.array_equal(check,total)
            a=abs(now-buf[-1-k][coords])
            r=dict(video=v,frame=i+1,y=row['smoke_gt'],pixels=g.size)
            for mode in ['dense','step']:
                if mode=='dense': den=total[coords]
                else:
                    last=now
                    den=np.zeros_like(a)
                    for j in range(0,k,fps):
                        cur=buf[-1-min(k,j+fps)][coords].astype(np.int32)
                        den+=abs(cur-last)
                        last=cur
                assert np.all(a<=den)
                counts=np.bincount(a*100//np.maximum(den,1),minlength=101)[::-1].cumsum()[::-1]
                for t in levels:r[f'{mode}{t}']=counts[t]
            out[s].append(r)
    assert not cap.read()[0]
    cap.release()
    for s,data in out.items():b.write_csv(H/f'{s}s_{v}.csv',data)
    print(v,len(rows),flush=True)
if __name__=='__main__':
    cv.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run,['fire23','fire22','fire20','fire28','fire26','fire29','Fire5']))
