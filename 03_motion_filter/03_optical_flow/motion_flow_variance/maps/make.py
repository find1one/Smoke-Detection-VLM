import sys,json,collections
from pathlib import Path
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from compute import cv,np,r,V
cv.setNumThreads(2);cv.ocl.setUseOpenCL(True);assert cv.ocl.useOpenCL()
truth,_,_=r.reference()
cases=[]
for v in V:
    rows=r.read_csv(P.parent/(v+'.csv'))
    regs=collections.defaultdict(list)
    for z in r.read_csv(P.parent/(v+'_regions.csv')):regs[int(z['frame'])].append(z)
    fps=int(rows[0]['fps']); on=truth[v].index('1')+1
    chosen={}
    def select(a,tag,quantiles):
        a=sorted(a,key=lambda x:float(x['score']))
        if a:
            for f in quantiles:chosen[int(a[round(f*(len(a)-1))]['frame'])]=tag
    reg=[x for x in rows if x['regular']=='1']
    neg=[x for x in reg if set(truth[v][int(x['frame'])-1-5*fps:int(x['frame'])])=={'0'}]
    select([x for x in neg if float(x['score'])>8.8],'无烟送检',[.5,.1,.9,1])
    select([x for x in neg if 0<float(x['score'])<=8.8],'无烟拦截',[.5])
    for k in range(5):chosen[on+k*fps]='起烟 +'+str(k)+' s'
    select([x for x in reg if x['gt']=='1' and 0<float(x['score'])<=8.8 and int(x['frame'])>on+5*fps],'有烟被方差拦截',[0,.7])
    select([x for x in reg if x['gt']=='1' and float(x['score'])==0],'有烟无候选',[.5])
    select([x for x in reg if x['gt']=='1' and float(x['score'])>15],'有烟送检',[.5])
    indexes={i:np.rint(np.linspace(i-5*fps,i,31)).astype(int) for i in chosen}
    need=set(np.concatenate(list(indexes.values())))
    cap=r.capture(r.source(r.VIDEOS,v));frames={}
    for i in range(1,max(need)+1):
        assert cap.grab()
        if i in need:frames[i]=cap.retrieve()[1]
    cap.release()
    eng=cv.FarnebackOpticalFlow_create(*r.FLOW_ARGS)
    for i,tag in chosen.items():
        ids=indexes[i]; f=frames[i]
        def gray(j):return cv.UMat(cv.cvtColor(frames[j],cv.COLOR_BGR2GRAY))
        prev=gray(ids[0]);x,y,q=np.zeros((3,*f.shape[:2]),float)
        for j in ids[1:]:
            cur=gray(j);u,w=cv.split(eng.calc(prev,cur,None).get());prev=cur
            x+=u;y+=w;q+=u*u+w*w
        mag=np.hypot(x,y);var=np.maximum(0,q/30-(x/30)**2-(y/30)**2)
        n,lab,stats,_=cv.connectedComponentsWithStats((mag>=4).astype('uint8'),connectivity=8)
        assert set((np.flatnonzero(stats[1:,4]*10000>=5*mag.size)+1).tolist())=={int(a['k']) for a in regs[i]}
        regions=[];mask=np.zeros_like(lab,np.uint8)
        for idx,a in enumerate(sorted(regs[i],key=lambda a:-float(a['ratio'])),1):
            k=int(a['k']);b=lab==k
            assert b.sum()==int(a['area']) and idx<255
            val=mag[b].mean()/(q[b].mean()/30-(x[b].mean()/30)**2-(y[b].mean()/30)**2)
            assert abs(val-float(a['ratio']))<1e-5
            mask[b]=idx
            regions.append([float(a[key]) for key in ('ratio','mag','var','area','left','top','width','height')])
        folder=P/(v+'_'+str(i));folder.mkdir(exist_ok=True)
        def save(name,img):r.save_image(folder/(name+'.png'),img)
        save('start',frames[ids[0]]);save('mid',frames[ids[15]]);save('end',f)
        hsv=np.zeros_like(f);hsv[:,:,0]=(np.arctan2(y,x)*90/np.pi)%180;hsv[:,:,1]=230;hsv[:,:,2]=np.clip(mag/12*255,0,255)
        save('flow',cv.cvtColor(hsv,cv.COLOR_HSV2BGR))
        save('mag',cv.applyColorMap(np.clip(mag*255/16,0,255).astype('uint8'),cv.COLORMAP_INFERNO))
        save('var',cv.applyColorMap(np.clip(var*255/2,0,255).astype('uint8'),cv.COLORMAP_VIRIDIS))
        save('mask',mask)
        overlay=f.copy()
        for idx,a in enumerate(regions,1):
            overlay[mask==idx]=(65,191,253) if a[0]>8.8 else (231,135,172)
        overlay=cv.addWeighted(f,.32,overlay,.68,0)
        if regions:
            l,t,bw,bh=map(int,regions[0][4:])
            cv.rectangle(overlay,(max(l-2,0),max(t-2,0)),(min(l+bw+1,f.shape[1]-1),min(t+bh+1,f.shape[0]-1)),(250,255,40),2)
        save('overlay',overlay)
        cases.append(dict(v=v,i=i,tag=tag,gt=truth[v][i-1],fps=fps,regions=regions))
    print(v,list(chosen),flush=True)
(P/'cases.js').write_text('const cases='+json.dumps(cases,ensure_ascii=False)+';',encoding='utf8')
