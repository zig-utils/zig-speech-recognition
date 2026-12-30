from pathlib import Path
from html.parser import HTMLParser
import json,subprocess
class Reader(HTMLParser):
 def __init__(self):
  super().__init__()
  self.lines=[];self.buttons=[];self.active=False
 def handle_starttag(self,tag,items):
  attrs=dict(items)
  if tag=='article':
   self.lines.append({'dataset':{'srt':attrs['data-srt'],'text':attrs['data-text']},'textContent':''})
   self.active=True
  if tag=='button':self.buttons.append(attrs['onclick'])
 def handle_data(self,data):
  if self.active:self.lines[-1]['textContent']+=data
 def handle_endtag(self,tag):
  if tag=='article':self.active=False
p=Reader()
p.feed(Path('review/round5/text.txt').read_text().split('** html **')[1])
for term in ['estimated','hello, world','confidence','00:01']:
 print(term,'visible by DOM search', [i for i,l in enumerate(p.lines)if term in l['textContent'].lower()], 'in original', [i for i,l in enumerate(p.lines)if term in l['dataset']['text'].lower()],flush=True)
script='const vis=()=>'+json.dumps(p.lines)+';const dl=(name,data)=>console.log(name,data);'+p.buttons[-1]
subprocess.run(['bun','-e',script],check=True)
