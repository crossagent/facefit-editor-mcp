// Native Chrome against the local-only test App shell and real stdio MCP.
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {spawn} from 'node:child_process';
import assert from 'node:assert/strict';
const [url,out,exe='C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe']=process.argv.slice(2);
const profile=fs.mkdtempSync(path.join(os.tmpdir(),'facefit-live-chrome-'));
const proc=spawn(exe,['--headless=new','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--no-first-run','--no-default-browser-check','--window-size=1500,1000','--remote-debugging-port=0','--user-data-dir='+profile,'about:blank'],{windowsHide:true,stdio:'ignore'});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
let ws;
try{
 let port;
 for(let i=0;i<100;i++){try{port=Number(fs.readFileSync(path.join(profile,'DevToolsActivePort'),'utf8').split('\n')[0]);if(port)break}catch{}await sleep(100)}
 assert.ok(port,'Chrome starts');
 const tab=(await(await fetch('http://127.0.0.1:'+port+'/json/list')).json()).find(x=>x.type==='page');
 ws=new WebSocket(tab.webSocketDebuggerUrl);await new Promise((r,j)=>{ws.onopen=r;ws.onerror=j});
 let seq=0,pending=new Map(),errors=[];
 ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id&&pending.has(m.id)){let [r,j]=pending.get(m.id);pending.delete(m.id);m.error?j(Error(m.error.message)):r(m.result)}else if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails.text+' '+(m.params.exceptionDetails.exception?.description||''))};
 const cdp=(method,params={},sessionId)=>new Promise((r,j)=>{const id=++seq;pending.set(id,[r,j]);ws.send(JSON.stringify({id,method,params,...(sessionId?{sessionId}:{})}))});
 const ev=async(expression,ctx)=>{const r=await cdp('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true,...(typeof ctx==='number'?{contextId:ctx}:{})},typeof ctx==='string'?ctx:undefined);if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);return r.result.value};
 async function wait(ex,ctx){for(let i=0;i<300;i++){try{const v=await ev(ex,ctx);if(v)return v}catch{}await sleep(100)}throw Error('Timed out '+ex)}
 await cdp('Page.enable');await cdp('Runtime.enable');await cdp('Page.navigate',{url});
 let ctx;
 for(let i=0;i<300;i++){
   const targets=(await cdp('Target.getTargets')).targetInfos;const f=targets.find(t=>t.type==='iframe'&&t.url===url+'app');
   if(f){ctx=(await cdp('Target.attachToTarget',{targetId:f.targetId,flatten:true})).sessionId;await cdp('Runtime.enable',{},ctx);break;}
   const tree=(await cdp('Page.getFrameTree')).frameTree;const fr=tree.childFrames?.find(t=>t.frame.url===url+'app');
   if(fr){ctx=(await cdp('Page.createIsolatedWorld',{frameId:fr.frame.id,worldName:'live-app-test'})).executionContextId;break;}
   await sleep(100);
 }
 assert.ok(ctx,'component frame found');
 await wait("!!document.querySelector('#refresh')&&!document.querySelector('#refresh').disabled",ctx);
 await ev("[...document.querySelectorAll('[data-stage]')].find(x=>x.dataset.stage==='2').click();true",ctx);
 await wait("document.querySelector('canvas')?.dataset.textureReady==='true'",ctx);
 let before=await ev("document.querySelector('canvas').toDataURL()",ctx);
 assert.ok(await ev("document.querySelector('#freeze').innerText.includes('v1 · 待验收')",ctx));
 const publish=await ev("fetch('/publish',{method:'POST'}).then(x=>x.ok)");
 assert.ok(publish,'Agent publishes candidate V2');
 await ev("document.querySelector('#refresh').click();true",ctx);
 await wait("document.querySelector('#freeze').innerText.includes('v2 · 待验收')&&document.querySelector('canvas')?.dataset.textureReady==='true'",ctx);
 assert.notEqual(before,await ev("document.querySelector('canvas').toDataURL()",ctx),'candidate pixels must change');
 await ev("document.querySelector('#message').value='synthetic live-feedback check';document.querySelector('#sendFeedback').click();true",ctx);
 await wait("document.querySelector('#toast').textContent.includes('审核记录已保存至 MCP')",ctx);
 assert.equal(errors.length,0,errors.join('\n'));
 const r={pass:true,new_version:'v2',texture_pixel_change:true,feedback_saved:true,fixture:'synthetic simulated shell + real stdio MCP',js_errors:errors};
 fs.writeFileSync(path.join(out,'live-mcp-browser-acceptance.json'),JSON.stringify(r,null,2));console.log(JSON.stringify(r));
}finally{if(ws&&ws.readyState===WebSocket.OPEN)ws.close();proc.kill();}
