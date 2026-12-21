import cv2 as c, numpy as np,pandas as pd,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque
sys.path.insert(0,'../motion_dense')
import run_dense as base
c.setNumThreads(1)
gt=pd.read_csv('../motion_threshold20/scores.csv',dtype={'smoke_gt':str})
def dark(im,k):
 b,g,r=c.split(im)
 return c.erode(c.min(c.min(b,g),r),np.ones((k,k),np.uint8))
def score(job):
 v,g=job
 cap=base.capture(base.source(base.VIDEOS,v))
 lag=round(g.fps.iloc[0]*20)
 hist=deque(maxlen=lag)
 out=[]
 for i,row in enumerate(g.itertuples(),1):
  ok,im=cap.read()
  assert ok and i==row.frame_id and im.size==3*row.pixels and (i==1 or row.reference==max(1,i-lag))
  a=dark(im,15)
  b=hist[0] if hist else a
  hist.append(a)
  rec={}
  for name,d in [('up',c.subtract(a,b)),('abs',c.absdiff(a,b))]:
   for t in (4,8,12,20):
    mask=c.threshold(d,t,255,c.THRESH_BINARY)[1]
    rec[name+str(t)]=c.countNonZero(c.morphologyEx(mask,c.MORPH_OPEN,np.ones((5,5),np.uint8)))
  out.append(rec)
 assert not cap.read()[0]
 cap.release()
 print(v,i,flush=True)
 return pd.concat([g.reset_index(drop=True),pd.DataFrame(out)],axis=1)
if __name__=='__main__':
 with ThreadPoolExecutor(3) as e:
  pd.concat(e.map(score,gt.groupby('video_id',sort=False))).to_csv('scores.csv',index=False)
