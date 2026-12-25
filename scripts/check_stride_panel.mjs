import { chromium } from '../data/processed/running_posture/browser/node_modules/playwright-core/index.mjs';
import {createServer} from '../frontend/node_modules/vite/dist/node/index.js';
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';

const server=await createServer({root:'frontend',server:{host:'127.0.0.1',port:5197,allowedHosts:['127.0.0.1']}});
await server.listen();
try {
  const browser=await chromium.launch({channel:'chrome',headless:true});
  try {
    for(const k of ['011ce0','a0071a']){
      const page=await browser.newPage();
      page.setDefaultTimeout(6000);
      const report=JSON.parse(readFileSync('data/processed/phase4d/'+k+'.json'));
      await page.goto('http://127.0.0.1:5197/');
      await page.evaluate(async result=>{
        const {default:React}=await import('/node_modules/.vite/deps/react.js');
        const {default:{createRoot}}=await import('/node_modules/.vite/deps/react-dom_client.js');
        const {default:Results}=await import('/src/components/PoseAnalysisResults.jsx');
        const target=document.createElement('div');
        document.body.replaceChildren(target);
        createRoot(target).render(React.createElement(Results,{result}));
      },report);
      const panel=page.locator('.stride-review');
      assert.match(await panel.innerText(),/Experimental/);
      if(k==='011ce0'){
        await panel.locator('summary').click();
        assert.equal(await panel.locator('tbody tr').count(),7);
        assert.match(await panel.innerText(),/155.6 steps/);
      }else assert.match(await panel.innerText(),/Insufficient evidence/);
      console.log(k,'passed');
      await page.close();
    }
  }finally{await browser.close()}
}finally{await server.close()}
