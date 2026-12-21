from contact import *
from PIL import ImageOps
import cv2 as cv,numpy as np
def font(n,b=False):return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',n)
def plate(items,file,title,width=360):
 W=width*4+100;H=round(width*.82);out=Image.new('RGB',(W,172+len(items)*(H+56)+60),'#101925')
 d=ImageDraw.Draw(out)
 def label(x,y,s,n=19,c='#e8eff6',b=False):d.text((x,y),s,font=font(n,b),fill=c)
 label(32,20,title,31,b=True)
 label(32,77,'5 秒向量累加    /    4 px    /    面积 ≥ 0.05%    /    方差比值 > 8.8    /    HSV 关闭',19,'#acbfd5')
 for j,s in enumerate(['窗口末帧','方向与幅度','累计幅度   0 – 16 px','区域筛选结果']):label(32+j*(width+12),126,s,21,b=True)
 for i,c in enumerate(items):
    p=Path(c['v']+'_'+str(c['i']));y=170+i*(H+56)
    for j,k in enumerate(['end','flow','mag','overlay']):
        im=Image.open(p/(k+'.png'));im=ImageOps.contain(im,(width,H))
        out.paste(im,(32+j*(width+12)+(width-im.width)//2,y+(H-im.height)//2))
    z=c['regions'];score=z[0][0] if z else 0
    label(32,y+H+9,f"{c['v']}    #{c['i']}     {c['tag']}",20,b=True)
    label(32+2*(width+12),y+H+9,f"最高分  {score:.2f}       通过  {sum(t[0]>8.8 for t in z)} / {len(z)}",19,'#8ce0dc')
 label(32,out.height-46,'方向图越亮位移越大，12 px 封顶。青框标最高分区域，橙色通过，紫色拦截。框不代表烟雾位置。',18,'#b6c6d9')
 out.save(file+'.jpg',quality=94,subsampling=0)
plate([a[i] for i in [0,13,31,36]],'overview','光流触发位置    /    无烟送检与早期样本')
for v in ['fire20','fire23','fire28']:
 b=[c for c in a if c['v']==v]
 for k,part in [('negative',b[:5]),('early',b[5:10]),('positive',b[10:])]:plate(part,v+'_'+k,v+'    /    '+dict(negative='无烟窗口',early='首次有烟后的前 5 秒',positive='有烟窗口对照')[k])
for name,cm in [('inferno',cv.COLORMAP_INFERNO),('viridis',cv.COLORMAP_VIRIDIS)]:
 cv.imwrite(name+'.png',cv.applyColorMap(np.arange(256,dtype=np.uint8)[None,:],cm))
Path('masks.js').write_text('const masks='+json.dumps([base64.b64encode((Path(c['v']+'_'+str(c['i']))/'mask.png').read_bytes()).decode() for c in a])+';')
