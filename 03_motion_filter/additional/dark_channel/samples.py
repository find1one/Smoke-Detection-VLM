from run import *
onsets={'Fire1':290,'Fire8':35,'fire20':281,'fire23':107,'fire28':781}
def samples():
 board=[]
 for v,s in onsets.items():
  cap=base.capture(base.source(base.VIDEOS,v))
  f=round(cap.get(5))
  ids=[1,s,s+5*f-1,s+min(25*f,390)]
  line=[]
  for i in range(1,max(ids)+1):
   ok,a=cap.read()
   if i in ids:
    line.append(c.resize(a,(320,180)))
  board.append(np.hstack(line))
 c.imwrite('check.jpg',np.vstack(board))
if __name__=='__main__': samples()
