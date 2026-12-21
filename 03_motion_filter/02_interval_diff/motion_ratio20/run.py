import sys
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import cv2 as cv, numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'motion_dense'))
import run_dense as b
levels=[0,1,2,3,5,8,10,15,20,30,40,50,60,70,80,90]
def run(v):
    rows=b.read_csv(H.parent/'motion_threshold20/parts'/f'{v}.csv')
    cap=b.capture(b.source(b.VIDEOS,v))
    lag=round(float(rows[0]['fps'])*20)
    buf=deque()
    out=[]
    for i,row in enumerate(rows):
        ok,img=cap.read()
        assert ok and i+1==int(row['frame_id'])
        g=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
        if not i: total=np.zeros_like(g,dtype=np.uint16)
        else: total+=cv.absdiff(g,buf[-1])
        buf.append(g)
        if len(buf)>lag+1:
            old=buf.popleft()
            total-=cv.absdiff(old,buf[0])
        assert not i or int(row['reference'])==max(1,i+1-lag)
        d=cv.absdiff(g,buf[0])
        mask=cv.morphologyEx(cv.threshold(d,12,255,cv.THRESH_BINARY)[1],cv.MORPH_OPEN,np.ones((5,5),np.uint8))
        coords=np.nonzero(mask)
        a=d[coords].astype(np.int32)
        assert len(a)==int(row['sum5_12'])
        den=total[coords]
        assert np.all(a<=den)
        r=dict(video=v,frame=i+1,y=row['smoke_gt'],pixels=g.size)
        for mode in ['dense','four']:
            if mode=='four':
                frames=[buf[round(j*(len(buf)-1)/4)][coords].astype(np.int16) for j in range(5)]
                den=sum(abs(x-y) for x,y in zip(frames,frames[1:]))
            assert np.all(a<=den)
            counts=np.bincount(a*100//den,minlength=101)[::-1].cumsum()[::-1]
            for t in levels:r[f'{mode}{t}']=counts[t]
        out.append(r)
    assert not cap.read()[0]
    cap.release()
    b.write_csv(H/f'{v}.csv',out)
    print(v,len(out),flush=True)
if __name__=='__main__':
    cv.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run,['fire23','fire22','fire20','fire28','fire26','fire29','Fire5']))
