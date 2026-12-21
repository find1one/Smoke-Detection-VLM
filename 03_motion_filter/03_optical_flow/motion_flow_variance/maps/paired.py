from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps
import csv
P=Path(__file__).resolve().parent
rows=list(csv.DictReader((P/'same_frame.csv').open()))
def plate(ids,name):
    im=Image.new('RGB',(1450,155+330*len(ids)),'#101925')
    def write(x,y,s,size=21,col='#e8eff6'):
        ImageDraw.Draw(im).text((x,y),s,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill=col)
    write(24,14,'同帧光流复核    /    5 秒累加 · 方差比值 > 8.8 · HSV 关闭',26)
    for j,s in enumerate(['Naive   送检区域','优化版   筛选区域','Naive   光流方向','优化版   累计方向']):write(24+355*j,72,s,20,'#8ce0dc')
    for i,k in enumerate(ids):
        a=rows[k];p=P/(a['video']+'_'+a['frame']);y=110+330*i
        for j,f in enumerate(['naive_overlay','overlay','naive_flow','flow']):
            img=ImageOps.contain(Image.open(p/(f+'.png')),(340,278))
            im.paste(img,(24+355*j+(340-img.width)//2,y+(278-img.height)//2))
        write(24,y+284,p.name+'    '+('有烟' if a['gt']=='1' else '无烟')+'     /     Naive '+('送检' if int(a['naive']) else '跳过')+'     /     优化版 '+('送检' if int(a['optimized88']) else '跳过'),19)
    write(24,im.height-39,'青框分别标出最大块与最高分区域。橙色通过，紫色拦截。方向图亮度按各自门槛的倍数显示。',18,'#b5c7d9')
    im.save(P/name,quality=95,subsampling=0)
plate([next(i for i,a in enumerate(rows) if a['video']+'_'+a['frame']==key) for key in ['fire20_118','fire23_1597','fire28_781','fire28_4101']],'paired.jpg')
for v in ['fire20','fire23','fire28']:plate([i for i,a in enumerate(rows) if a['video']==v and 0<=int(a['frame'])-dict(fire20=281,fire23=107,fire28=781)[v]<5*dict(fire20=9,fire23=7,fire28=25)[v]],v+'_paired.jpg')

