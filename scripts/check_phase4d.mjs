import { chromium } from '../data/processed/running_posture/browser/node_modules/playwright-core/index.mjs';
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
import {readFileSync} from 'node:fs';

const browser=await chromium.launch({channel:'chrome',headless:true});
try {
  console.log(browser.version());
  for(const folder of ['phase4c/reviewer','phase4d/pilot']){
    const page=await browser.newPage({acceptDownloads:true});
    page.setDefaultTimeout(5000);
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto(pathToFileURL('data/processed/'+folder+'/index.html').href);
    await page.fill('#who','SOFTWARE_FIXTURE');
    await page.selectOption('#clip','B');
    await page.selectOption('#side','right');
    await page.click('#next');
    await page.waitForFunction(()=>ready && img.naturalWidth>0);
    await page.selectOption('#eventType','initial_contact');
    await page.selectOption('#pattern','level');
    await page.click('#photo',{position:{x:90,y:140}});
    const key=await page.evaluate(()=>window.document.querySelector('#clip').value+'/'+document.querySelector('#seek').value+'/right');
    const pending=page.waitForEvent('download');
    await page.click('#save');
    const file=await (await pending).path();
    const saved=JSON.parse(readFileSync(file));
    assert.ok(saved.rows[key].points.hip[0]>0);
    await page.reload();
    await page.setInputFiles('#load',file);
    await page.waitForFunction(()=>ready && document.querySelector('#who').value==='SOFTWARE_FIXTURE');
    assert.equal(await page.evaluate(()=>key()),key);
    assert.deepEqual(await page.evaluate(()=>current()),saved.rows[key]);
    assert.equal(await page.inputValue('#eventType'),'initial_contact');
    if(folder.includes('pilot')){
      await page.evaluate(()=>{document.querySelector('#seek').value=165;show()});
      assert.ok(await page.isDisabled('#eventType'));
    }
    assert.deepEqual(errors,[]);
    console.log(folder,'annotation, download, reload, resume passed');
    await page.close();
  }
} finally {await browser.close()}
