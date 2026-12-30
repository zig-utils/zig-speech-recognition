import {strict as assert} from "node:assert";
const page=await Bun.file(new URL("index.html",import.meta.url)).text();
const source=page.split("<script>")[1].split("</script>")[0];
const details=[...page.matchAll(/<details data-tier="(P\d)" data-area="([^"]+)" data-type="(\w+)" id="(r\d+)" (open)?>([\s\S]*?)<\/details>/g)].map(([,tier,area,type,id,open,html])=>({id,dataset:{tier,area,type},tagName:'DETAILS',open:!!open,scrollIntoView(){},textContent:html.replace(/<[^>]*>/g," ")}));
const cards=[...page.matchAll(/data-filter="(P\d)"/g)].map(([,filter])=>({dataset:{filter},setAttribute(){}}));
const inputs={};
const doc={
    querySelector(key){return inputs[key]??={value:"",click(){this.onclick()}}},
    querySelectorAll(key){return key==="details"?details:cards},
    getElementById(id){return details.find(el=>el.id===id)}
};
const win={addEventListener(name,callback){this[name]=callback}},loc={hash:""};
new Function("document","window","location",source)(doc,win,loc);
const visible=()=>details.filter(el=>!el.hidden);
assert.equal(new Set(details.map(d=>d.id)).size,138);
assert.equal(visible().length,138);
assert.equal(cards.length,4);
for (const [i,card] of cards.entries()) {
    card.onclick();
    assert.equal(visible().length,[1,26,100,11][i]);
}
inputs["#reset"].click();
inputs["#evidence"].value="Probe";inputs["#evidence"].onchange();
assert.equal(visible().length,97);
inputs["#area"].value="Training";inputs["#area"].onchange();
assert.equal(visible().length,5);
inputs.input.value="finite coefficient";inputs.input.oninput();
assert.equal(visible().length,1);
inputs.input.value="unfindableword";inputs.input.oninput();
assert.ok(inputs["#expand"].disabled);
loc.hash="#r138";win.hashchange();
assert.equal(visible().length,138);assert.ok(details.at(-1).open);
inputs["#expand"].click();assert.ok(details.every(d=>d.open));
inputs["#expand"].click();assert.ok(details.every(d=>!d.open));
console.log("Report controls passed with a simulated DOM");
