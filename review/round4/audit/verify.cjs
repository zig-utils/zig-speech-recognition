const { chromium } = require(process.env.HOME+'/.bun/install/cache/playwright-core@1.66.1@@@1')
const { pathToFileURL }=require('node:url')
const assert=require('node:assert/strict')
;(async()=>{
const browser=await chromium.launch({executablePath:'/Applications/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing',headless:true})
try{
const page=await browser.newPage()
const errors=[];page.on('pageerror',e=>errors.push(String(e)))
await page.goto(pathToFileURL(__dirname+'/index.html').href)
const count=async n=>assert.equal(await page.locator('details:visible').count(),n)
await count(121)
await page.click('button[data-filter="P0"]');await count(2)
await page.selectOption('#area','CLI');await count(1)
await page.click('#reset');await count(121)
await page.selectOption('#evidence','Probe');await count(61)
await page.fill('input','encoder context');await count(1)
await page.click('#expand');assert.equal(await page.locator('details[open]:visible').count(),1)
await page.click('#reset')
await page.click('aside a');assert.equal(await page.locator('#r6').evaluate(e=>e.open),true)
for(const width of [390,1440]){
 await page.setViewportSize({width,height:900})
 assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
}
assert.deepEqual(errors,[])
console.log('Passed 121 entries, priority, area, evidence, text search, expand, reset, deep link, 390px and 1440px widths.')
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
