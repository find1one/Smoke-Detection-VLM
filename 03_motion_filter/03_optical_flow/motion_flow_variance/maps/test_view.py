from pathlib import Path
import tempfile,subprocess
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 html=Path('index.html').read_text(encoding='utf8').replace('<meta charset="utf-8">','<meta charset="utf-8"><base href="'+Path.cwd().as_uri()+'/">')
 test="""<script>
setTimeout(()=>{v.value='fire28';list();item.selectedIndex=5;load();setTimeout(()=>{const before=el('summary').textContent;lim.value='9';paint();document.title=before+' -> '+el('summary').textContent;lim.value='8.8';paint()},500)},500)
</script>"""
 (p/'test.html').write_text(html.replace('</html>',test+'</html>'),encoding='utf8')
 r=subprocess.run(['C:/Program Files/Google/Chrome/Application/chrome.exe','--headless','--disable-gpu','--no-first-run','--disable-background-networking','--user-data-dir='+str(p/'profile'),'--virtual-time-budget=4000','--window-size=1300,1080','--screenshot='+str(Path('check.png').resolve()),'--dump-dom',(p/'test.html').as_uri()],capture_output=True,timeout=25)
 print(r.returncode,r.stdout.decode('utf8').split('<title>')[-1][:70],r.stderr[-250:])
