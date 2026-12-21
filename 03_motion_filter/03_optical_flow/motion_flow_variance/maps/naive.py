"""Generate baseline views at the exact endpoints of the optimized cases."""
from pathlib import Path
import sys,json
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from compute import cv,np,r,V
cv.ocl.setUseOpenCL(True)
assert cv.ocl.useOpenCL()
cv.setNumThreads(1)
cases=json.loads((P/'cases.js').read_text(encoding='utf8')[12:-1])
ref={(x['video_id'],int(x['frame_id'])):x for x in r.read_csv(r.HERE/'results/scores.csv')}
out={}
for v in V:
    selected={c['i']:c for c in cases if c['v']==v}
    needed=set(selected)|{i-1 for i in selected}
    cap=r.capture(r.source(r.VIDEOS,v))
    engine=cv.FarnebackOpticalFlow_create(*r.FLOW_ARGS)
    for i in range(1,max(needed)+1):
        assert cap.grab()
        if i not in needed:continue
        ok,f=cap.retrieve()
        assert ok
        if i in selected:
            c=selected[i];folder=P/f'{v}_{i}'
            b=ref[v,i]
            assert b['smoke_gt']==c['gt'] and np.array_equal(f,cv.imdecode(np.fromfile(folder/'end.png',np.uint8),1))
            a=cv.UMat(r.prepare(f));old=cv.UMat(r.prepare(prev))
            field=engine.calc(a,old,None)
            m=cv.magnitude(*cv.split(field))
            peak,clean=r.peak(cv.compare(m,r.FLOW_THRESHOLD,cv.CMP_GT).get())
            mag=m.get()
            u,w=cv.split(field.get())
            # Reverse sign only for the direction legend. The mask stays on the current frame.
            hsv=np.zeros_like(f)
            hsv[:,:,0]=(np.arctan2(-w,-u)*90/np.pi)%180
            hsv[:,:,1]=230
            hsv[:,:,2]=np.clip(mag*255/1.5,0,255)
            _,lab,stats,_=cv.connectedComponentsWithStats(clean,connectivity=8)
            valid=np.flatnonzero(stats[1:,4]*10000>=5*mag.size)+1
            assert peak==int(b['flow_px']) and int(len(valid)>0)==int(b['flow_keep'])
            layer=f.copy();layer[clean>0]=(231,135,172)
            layer[np.isin(lab,valid)]=(65,191,253)
            overlay=cv.addWeighted(f,.32,layer,.68,0)
            box=[]
            if peak:
                l,t,bw,bh=map(int,stats[1+np.argmax(stats[1:,4]),:4])
                box=[l,t,bw,bh]
                cv.rectangle(overlay,(max(0,l-2),max(0,t-2)),(min(f.shape[1]-1,l+bw+1),min(f.shape[0]-1,t+bh+1)),(255,255,40),2)
            for name,img in [('prev',prev),('flow',cv.cvtColor(hsv,cv.COLOR_HSV2BGR)),('mag',cv.applyColorMap(np.clip(mag*255/2,0,255).astype('uint8'),cv.COLORMAP_INFERNO)),('overlay',overlay)]:
                r.save_image(folder/('naive_'+name+'.png'),img)
            out[folder.name]=dict(video=v,frame=i,gt=c['gt'],peak=peak,area_pct=round(100*peak/mag.size,4),count=len(valid),box=box,naive=int(b['flow_keep']),optimized88=int(any(z[0]>8.8 for z in c['regions'])))
        prev=f
    cap.release()
assert len(out)==len(cases)==40
r.write_csv(P/'same_frame.csv',list(out.values()))
(P/'naive.js').write_text('const naive='+json.dumps(out)+';',encoding='utf8')
print('verified',len(out))
