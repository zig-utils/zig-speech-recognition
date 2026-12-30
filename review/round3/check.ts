import { Window } from 'happy-dom'
import assert from 'node:assert/strict'
const html=await Bun.file(import.meta.dir+'/index.html').text()
const window=new Window({ settings:{disableJavaScriptEvaluation:true} })
const doc=window.document
doc.write(html)
new Function('document',doc.querySelector('script')!.textContent)(doc)
const visible=()=>doc.querySelectorAll('details:not([hidden])').length
const click=(s:string)=>doc.querySelector<HTMLElement>(s)!.click()
const set=(s:string,value:string)=>{
 const el=doc.querySelector<HTMLInputElement>(s)!
 el.value=value
 el.dispatchEvent(new window.Event(s==='input'?'input':'change'))
}
assert.equal(visible(),120)
for(const [i,n] of [3,31,63,23].entries()) {
 click('[data-filter="P'+i+'"]')
 assert.equal(visible(),n)
}
click('#reset')
set('#evidence','Source')
assert.equal(visible(),86)
set('#evidence','Probe')
assert.equal(visible(),32)
set('input','ALAC')
assert.ok(visible()>=3)
set('#area','Lossless audio')
assert.equal(visible(),2)
click('#expand')
assert.equal(doc.querySelectorAll('details:not([hidden])[open]').length,0)
click('#expand')
assert.equal(doc.querySelectorAll('details:not([hidden])[open]').length,2)
click('#reset')
assert.equal(visible(),120)
console.log('All priority counts, evidence and text filters, combined search, expand, collapse and reset passed')
await window.happyDOM.close()
