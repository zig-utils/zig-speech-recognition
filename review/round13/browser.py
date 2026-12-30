"""Exercise the generated offline report with local headless Chromium."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

chrome = os.getenv('CHROME') or shutil.which('chromium') or '/Applications/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing'
source = Path(__file__).with_name('index.html').read_text()
checks = """
<script>
function check(test,context){if(!test) throw new Error(context)}
function setField(name,value) {
  el(name).value=value
  el(name).dispatchEvent(new Event('input',{bubbles:true}))
}
function countIs(n) {
  check(rows.filter(r=>!r.hidden).length===n,'results '+n)
  check(el('count').textContent===n+' of 261','counter '+n)
}
countIs(47)
setField('area','Bindings')
countIs(3)
el('reset').click()
countIs(261)
setField('status','Measured')
countIs(17)
setField('status','Implemented')
countIs(244)
setField('area','Release')
countIs(1)
el('reset').click()
setField('kind','Source')
countIs(29)
setField('query','descriptor')
check(!el('r105').hidden,'search')
el('reset').click()
setField('query','#89')
countIs(1)
el('expand').click()
check(el('r89').open,'expand')
el('fold').click()
check(!el('r89').open,'collapse')
location.hash='r33'
focusRank()
check(el('r33').open && !el('r33').hidden,'rank target')
el('expand').click()
countIs(261)
check(document.documentElement.scrollWidth<=innerWidth,'horizontal overflow')
document.body.dataset.passed='all'
</script>
"""
with TemporaryDirectory() as tmp:
    file = Path(tmp)/'report.html'
    file.write_text(source.replace('</html>', checks+'</html>'))
    for width in (390,1280):
        out = subprocess.run([chrome,'--headless','--disable-gpu','--no-first-run',
            '--disable-background-networking','--user-data-dir='+tmp+'/profile',
            f'--window-size={width},800','--dump-dom',file.as_uri()+'?priority=P1'],
            capture_output=True, timeout=60, check=True)
        assert b'data-passed="all"' in out.stdout, out.stderr[-600:]
        print('Report checks passed at width',width)

