import json,base64
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
def load():return json.loads(Path('cases.js').read_text(encoding='utf8')[12:-1])
a=load()
out=Image.new('RGB',(1000,8*176))
for j,c in enumerate(a):
 p=Path(c['v']+'_'+str(c['i']))
 img=Image.open(p/'overlay.png');img.thumbnail((198,150))
 x=j%5*200;y=j//5*176
 out.paste(img,(x,y));ImageDraw.Draw(out).text((x,y+151),p.name+' '+str(round(c['regions'][0][0],2) if c['regions'] else 0),fill='white')
out.save('contact.jpg',quality=92)
