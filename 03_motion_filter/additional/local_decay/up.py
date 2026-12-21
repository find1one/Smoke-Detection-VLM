from pathlib import Path
import sys, cv2 as c, numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
from collections import deque
sys.path.insert(0,'../motion_dense')
import run_dense as base
c.setNumThreads(1)
gt=pd.read_csv('../motion_threshold20/scores.csv',dtype={'smoke_gt':str})
onsets={'Fire1':290,'Fire8':35,'fire20':281,'fire23':107,'fire28':781}
def features(a):
 h,w=a.shape
 assert not (w%8 or h%8)
 def avg(x):return c.resize(x,(w//8,h//8),interpolation=c.INTER_AREA)
 x=a.astype(np.float32)
 mu=avg(x)
 sd=np.sqrt(np.maximum(avg(c.multiply(x,x))-mu*mu,0))
 detail=avg(c.absdiff(c.Laplacian(x,c.CV_32F),0))
 return sd,detail
def score(job):
 v,g=job
 cap=base.capture(base.source(base.VIDEOS,v))
 lag=round(g.fps.iloc[0]*20)
 hist=deque(maxlen=lag)
 out=[]
 for i,row in enumerate(g.itertuples(),1):
  ok,im=cap.read()
  assert ok and i==row.frame_id and im.size==3*row.pixels and (i==1 or row.reference==max(1,i-lag))
  a=features(c.cvtColor(im,c.COLOR_BGR2GRAY))
  b=hist[0] if hist else a
  hist.append(a)
  rec={}
  for name,p,q in zip(['contrast','detail'],b,a):
   for t in (.25,.5,1,2,4):
    rec[name+str(t)]=64*np.count_nonzero(q-p>t)
   for r in (.1,.25,.5):
    rec[name+'rel'+str(r)]=64*np.count_nonzero((q-p>r*p)&(p>=2))
  out.append(rec)
 assert not cap.read()[0]
 cap.release()
 print(v,i,flush=True)
 res=pd.concat([g.reset_index(drop=True),pd.DataFrame(out)],axis=1)
 res.to_csv(v+'_up.csv',index=False)
 return res
if __name__=='__main__':
 with ThreadPoolExecutor(3) as e:
  pd.concat(e.map(score,gt[gt.group=='other7'].groupby('video_id',sort=False))).to_csv('up.csv',index=False)
