// Serve only the audited output with Python's standard static file server.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {mkdirSync, readFileSync} from 'node:fs';
import {join} from 'node:path';
import {chromium} from 'playwright-core';
import {inspect, output} from '../showcase/build.mjs';

inspect();
const doc = file => readFileSync(new URL('../../'+file,import.meta.url), 'utf8');
const readme = doc('README.md');
const evidence = doc('src/public_api/README.md');
const latency = [...evidence.matchAll(/^\| (19|70) \| ([12]) \| [0-9,]+ \| ([0-9.]+) \/ .*? \| ([0-9.]+) \/ /gm)];
assert.equal(latency.length,4);
const baseline = (section) => readme.split('### '+section)[1].split('###')[0]
  .split('\n').filter(line=>line.startsWith('| 123 |')).map(line=>line.split('|').slice(4,7));
const paired = readme.split('### 3. Aalto paired-probe confirmation')[1].split('###')[0]
  .split('\n').filter(line=>line.startsWith('| v1 | 123 |')).map(line=>{
    const fields = line.split('|');
    return [fields[4], fields[7], fields[8]];
  });
const rows = {cmu:baseline('2. CMU'), aalto:baseline('1. Aalto'), paired};
for (const section of Object.values(rows)) assert.equal(section.length,2);

const folder = process.argv[2];
if (folder) mkdirSync(folder, {recursive:true});
const server = spawn('python3', ['-u','-m','http.server','0','--bind','127.0.0.1','--directory',output],
  {stdio:['ignore','pipe','pipe']});
let browser;
try {
  const port = await new Promise((resolve,reject) => {
    server.once('error', reject);
    server.once('exit', () => reject(Error('Static server exited')));
    server.stdout.once('data', s => resolve(s.toString().match(/port (\d+)/)[1]));
  });
  const origin = 'http://127.0.0.1:'+port;
  browser = await chromium.launch({channel:'chrome'});
  console.log('Chrome', browser.version());
  const allowed = new Set(['/','/mark.svg','/site.js','/site.css','/cadence-demo.mp4']);
  for (const [name,width,height] of [['laptop',1710,985],['desktop',1440,950],['compact',1280,720],['narrow',821,850],['tablet',768,1024],['mobile',390,844],['small',320,720]]) {
    const page = await browser.newPage({viewport:{width,height},serviceWorkers:'block'});
    page.setDefaultTimeout(6000);
    const errors = [], requests = new Set();
    page.on('pageerror', e=>errors.push(e.message));
    page.on('console', m=>{if (['warning','error'].includes(m.type())) errors.push(m.text())});
    page.on('response', r=>{if (r.status()>=400) errors.push(String(r.status()))});
    await page.route('**/*', route=>{
      const req = route.request(), u = new URL(req.url());
      if (u.origin!==origin || !allowed.has(u.pathname) || u.search || req.method()!=='GET') {
        errors.push('Unexpected request: '+u.pathname);
        return route.abort();
      }
      requests.add(u.pathname);
      return route.continue();
    });
    await page.goto(origin);
    const snap = async suffix => {
      if (folder) await page.screenshot({path:join(folder,name+suffix+'.png'),fullPage:suffix==='-full'});
    };
    if (width>820) {
      const start=await page.locator('#system').boundingBox();
      assert(start.y >= height*.95);
    }
    await snap('');
    await snap('-full');
    assert.equal(await page.locator('.architectures figure').count(),2);
    assert.equal(await page.locator('.flow li').count(),4);
    assert.equal(await page.locator('nav a[href="#research"]').innerText(),'Evaluation');
    assert.equal(await page.locator('input,textarea,form,[contenteditable],iframe').count(),0);
    assert.equal(await page.locator('main section').count(),8);
    assert(await page.locator('#try').getByText(/intentionally disabled/).isVisible());
    await page.keyboard.press('Tab');
    assert(await page.locator('.skip:focus').count());
    await page.keyboard.press('Enter');
    assert(page.url().endsWith('#main'));
    await page.getByRole('button',{name:'With pauses'}).focus();
    await page.keyboard.press('Space');
    assert.match(await page.locator('#explain').innerText(),/\+50/);
    if (folder && ['desktop','tablet','mobile'].includes(name)) {
      for (const id of ['system','model']) {
        await page.locator('#'+id).evaluate(el=>el.scrollIntoView());
        await page.locator('#'+id).screenshot({path:join(folder,name+'-'+id+'.png')});
      }
      await page.evaluate(()=>scrollTo(0,0));
    }
    await page.locator('[data-trace="0"]').click();
    assert.match(await page.locator('#explain').innerText(),/−30/);
    for (const length of [19,70]) {
      await page.locator('[data-length="'+length+'"]').click();
      const expected = latency.filter(row=>Number(row[1])===length).flatMap(row=>[row[3]+' ms',row[4]+' ms']);
      assert.deepEqual(await page.locator('#latency strong').allTextContents(),expected);
    }
    for(const [key,value] of Object.entries({cmu:'6.1232%',aalto:'91.40%',paired:'47.00%'})){
      await page.locator('[data-protocol="'+key+'"]').click();
      const content=await page.locator('#measured').innerText();
      assert(content.includes(value));
      assert(content.includes(key==='paired'?'Local bundle':'Historical benchmark'));
      for (const metric of rows[key].flat()) assert(content.includes(metric.trim()));
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    }
    if (folder && name==='desktop') {
      await page.locator('.chart').screenshot({path:join(folder,'results.png')});
    }
    assert.equal(await page.locator('video').count(),1);
    assert(!requests.has('/cadence-demo.mp4'), 'Recording requested before play');
    await page.locator('.cover').click();
    await page.waitForFunction(()=>document.querySelector('video').currentTime>0);
    await page.locator('video').evaluate(el=>el.pause());
    if (folder && name==='desktop') {
      await page.locator('#demo').screenshot({path:join(folder,'demo.png')});
    }
    for (const detail of await page.locator("details").all()) {
      if (!await detail.evaluate(el => el.open)) await detail.locator("summary").click();
    }
    const outcomes = await page.locator('#changes strong').allTextContents();
    assert.deepEqual(outcomes,['174','65','405','356']);
    assert(readme.includes('| v1 | 123 | 70.55% | 76.02% | 98.9434% | 98.9962% | 174 | 65 |'));
    assert.equal(outcomes.reduce((total,n)=>total+Number(n),0),1000);
    if (folder && name==='desktop') {
      await page.locator('.breakdown').evaluate(el=>el.scrollIntoView());
      await page.locator('.breakdown').screenshot({path:join(folder,'changes.png')});
    }
    assert.equal(await page.locator('.timings li').count(),3);
    assert.deepEqual(await page.locator('#references p a').evaluateAll(links=>links.map(a=>a.href)),
      ['https://doi.org/10.1145/3173574.3174220', 'https://userinterfaces.aalto.fi/136Mkeystrokes/', 'https://doi.org/10.1109/DSN.2009.5270346', 'https://www.cs.cmu.edu/~keystroke/']);
    assert.deepEqual(await page.locator('.byline a').evaluateAll(links=>links.map(a=>a.href)),
      ['https://www.linkedin.com/in/richa-gupta-cse','https://github.com/Richa-2005']);
    for (const link of await page.locator('a[href^="#"]:not(.skip)').all()) {
      const target = await link.getAttribute('href');
      assert.equal(await page.locator(target).count(),1);
      await link.click();
      assert.equal(new URL(page.url()).hash,target);
      const header=await page.locator('header').boundingBox();
      assert(header.y>=0 && header.y<25);
      if (target!=='#top') assert((await page.locator(target).boundingBox()).y>=header.y+header.height);
      if (target==='#engineering' && name==='desktop') await snap('-engineering');
    }
    await page.evaluate(()=>window.scrollTo(0,document.body.scrollHeight));
    if (name==='desktop'||name==='mobile') await snap('-footer');
    const state=await page.evaluate(async()=>({
      overflow:document.documentElement.scrollWidth-innerWidth,
      stores:[localStorage.length, sessionStorage.length, (await indexedDB.databases()).length, (await caches.keys()).length],
      clipped:[...document.querySelectorAll('h1,h2,h3,button,nav,figure,.reading,code,summary')].filter(el=>el.scrollWidth>el.clientWidth+1 && el.clientWidth).map(el=>el.tagName),
      contrast:[...document.querySelectorAll('body *')].filter(el=>[...el.childNodes].some(n=>n.nodeType===3 && n.textContent.trim()) && el.getClientRects().length && !(el instanceof SVGElement)).flatMap(el=>{
        const luminance = rgb => rgb.match(/\d+/g).slice(0,3).map(x=>Number(x)/255)
          .map(n=>n<=.04045?n/12.92:((n+.055)/1.055)**2.4)
          .reduce((sum,c,i)=>sum+c*[.2126,.7152,.0722][i],0);
        let parent=el;
        while (parent.parentElement && getComputedStyle(parent).backgroundColor==='rgba(0, 0, 0, 0)') parent=parent.parentElement;
        const fg=luminance(getComputedStyle(el).color), bg=luminance(getComputedStyle(parent).backgroundColor);
        return (Math.max(fg,bg)+.05)/(Math.min(fg,bg)+.05)<4.5?[el.textContent.slice(0,32)]:[];
      })
    }));
    console.log(name, [...requests], state, errors);
    assert.deepEqual(state,{overflow:0,stores:[0,0,0,0],clipped:[],contrast:[]});
    assert.equal((await page.context().cookies()).length,0);
    assert.deepEqual(errors,[]);
    await page.close();
  }

  // Force the unavailable-media path without changing the production files.
  const page=await browser.newPage({viewport:{width:390,height:844}});
  page.setDefaultTimeout(6000);
  await page.route('**/cadence-demo.mp4', route=>route.abort());
  await page.goto(origin);
  await page.locator('.cover').click();
  await page.locator('#demo [role=status]').waitFor();
  assert(await page.locator('#demo ol').isVisible());
  console.log('Video fallback passed');
  await page.close();
} finally {
  server.kill();
  await browser?.close();
}
