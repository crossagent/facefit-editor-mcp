// Chrome acceptance for public-safe synthetic offline MCP resource.
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { spawn } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import assert from 'node:assert/strict';
const [html,output,chrome='C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe']=process.argv.slice(2);
if(!html||!output)throw Error('usage: node browser_acceptance.mjs HTML OUTPUT [Chrome.exe]');
fs.mkdirSync(output,{recursive:true});
const profile=fs.mkdtempSync(path.join(os.tmpdir(),'facefit-chrome-'));
const browser=spawn(chrome,['--headless=new','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--no-first-run','--no-default-browser-check','--remote-debugging-port=0','--window-size=1500,1000','--user-data-dir='+profile,'about:blank'],{windowsHide:true,stdio:'ignore'});
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
let ws;
try{
 let dev,port;
 for(let i=0;i<100;i++){try{dev=fs.readFileSync(path.join(profile,'DevToolsActivePort'),'utf8');port=Number(dev.split('\n')[0]);break}catch{}await sleep(100)}
 assert.ok(port,'Chrome startup');
 const tabs=await(await fetch('http://127.0.0.1:'+port+'/json/list')).json();
 ws=new WebSocket(tabs.find(x=>x.type==='page').webSocketDebuggerUrl);
 await new Promise((r,j)=>{ws.onopen=r;ws.onerror=j});
 let id=0,pending=new Map(),errors=[],events=[];
 ws.onmessage=e=>{let m=JSON.parse(e.data);if(m.id){const p=pending.get(m.id);if(p){pending.delete(m.id);m.error?p[1](Error(m.error.message)):p[0](m.result)}}else{events.push(m);if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails.text+' '+(m.params.exceptionDetails.exception?.description||''))}};
 const cdp=(method,params={},sessionId)=>new Promise((r,j)=>{let i=++id;pending.set(i,[r,j]);ws.send(JSON.stringify({id:i,method,params,...(sessionId?{sessionId}:{})}))});
 const evalJS=async(expression,contextId)=>{let r=await cdp('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true,...(typeof contextId==='number'?{contextId}:{})},typeof contextId==='string'?contextId:undefined);if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);return r.result.value};
 async function waitFor(expression,contextId){for(let i=0;i<100;i++){try{let v=await evalJS(expression,contextId);if(v)return v;}catch{}await sleep(100)}throw Error('Timed out '+expression)}
 async function shot(name){let r=await cdp('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});fs.writeFileSync(path.join(output,name+'.png'),Buffer.from(r.data,'base64'))}
 async function tapStage(i){await evalJS("[...document.querySelectorAll('[data-stage]')].find(b=>Number(b.dataset.stage)==="+i+")?.click();true");}
 await cdp('Page.enable');await cdp('Runtime.enable');
 await cdp('Emulation.setDeviceMetricsOverride',{width:1500,height:1000,deviceScaleFactor:1,mobile:false});
 await cdp('Page.navigate',{url:pathToFileURL(path.resolve(html)).href});
 await waitFor("!!document.querySelector('iframe')");
 let frame,cid;
 for(let i=0;i<60;i++){
   const tree=await cdp('Page.getFrameTree');
   if(tree.frameTree.childFrames?.length){frame=tree.frameTree.childFrames[0].frame.id;break}
   const targets=await cdp('Target.getTargets');
   const iframe=targets.targetInfos.find(x=>x.type==='iframe');
   if(iframe){cid=(await cdp('Target.attachToTarget',{targetId:iframe.targetId,flatten:true})).sessionId;await cdp('Runtime.enable',{},cid);break}
   await sleep(100)
 }
 if(frame){const world=await cdp('Page.createIsolatedWorld',{frameId:frame,worldName:'facefit-test'});cid=world.executionContextId;}
 assert.ok(cid,'stage 1 iframe');
 await waitFor("!!document.querySelector('#meshCanvas')&&document.querySelector('#meshCanvas').width>10",cid);
 const tiers=await evalJS("[...document.querySelectorAll('[data-tier]')].map(x=>x.textContent)",cid);
 assert.ok(tiers[0].includes('41')&&tiers[1].includes('351')&&tiers[2].includes('729'),'landmark tiers');
 await evalJS("document.querySelector('[data-tier=full]').click();document.querySelector('#projectionMode').value='recognition';document.querySelector('#projectionMode').dispatchEvent(new Event('change'));true",cid);
 const recog=await evalJS("({c:document.querySelector('.stage svg').querySelectorAll('circle').length,p:document.querySelector('.stage svg').querySelectorAll('path').length})",cid);
 await evalJS("document.querySelector('#projectionMode').value='model';document.querySelector('#projectionMode').dispatchEvent(new Event('change'));true",cid);
 const model=await evalJS("({c:document.querySelector('.stage svg').querySelectorAll('circle').length,p:document.querySelector('.stage svg').querySelectorAll('path').length})",cid);
 assert.ok(recog.c>0&&recog.p===0&&model.c===0&&model.p>0,'independent point layers');
 await evalJS("document.querySelector('[data-tier=compact]').click();document.querySelector('#projectionMode').value='deviation';document.querySelector('#projectionMode').dispatchEvent(new Event('change'));true",cid);
 await shot('01-geometry');
 await tapStage(2);await waitFor("document.querySelector('canvas')?.dataset.textureReady==='true'");
 assert.equal(await evalJS("document.querySelectorAll('.column').length"),2);
 assert.equal(await evalJS("document.querySelectorAll('.picture .roi').length"),2);
 assert.ok(await evalJS("document.body.innerText.includes('Blender 无光渲染')&&document.body.innerText.includes('无光材质 Canny / 原视频 Canny')"));
 const before=await evalJS("document.querySelector('canvas').toDataURL()");
 const r=await evalJS("(()=>{const r=document.querySelector('canvas').getBoundingClientRect();return {x:r.left+r.width/2,y:r.top+r.height/2}})()");
 await cdp('Input.dispatchMouseEvent',{type:'mousePressed',x:r.x,y:r.y,button:'left',buttons:1,clickCount:1});
 await cdp('Input.dispatchMouseEvent',{type:'mouseMoved',x:r.x+85,y:r.y+25,button:'left',buttons:1});
 await cdp('Input.dispatchMouseEvent',{type:'mouseReleased',x:r.x+85,y:r.y+25,button:'left',buttons:0,clickCount:1});
 await waitFor("Math.abs(Number(document.querySelector('canvas').dataset.yaw))>.2");
 const after=await evalJS("document.querySelector('canvas').toDataURL()");
 assert.notEqual(before,after,'free rotation visibly changes pixels');await shot('02-unlit-material');
 await tapStage(3);await waitFor("document.querySelector('canvas')?.dataset.textureReady==='true'");
 assert.notEqual(before,await evalJS("document.querySelector('canvas').toDataURL()"),'light preview visibly differs');
 assert.equal(await evalJS("document.querySelectorAll('.viewer svg,.viewer .roi').length"),0,'no mandatory point/line overlay');
 assert.equal(await evalJS("document.querySelectorAll('.light-column select').length"),2);
 await evalJS("document.querySelector('.light-column select').value='use';document.querySelector('.light-column select').dispatchEvent(new Event('change'));true");
 await shot('03-lighting');await tapStage(4);
 assert.ok(await evalJS("document.body.innerText.includes('最终调整 · 暂未开放')"));await shot('04-placeholder');
 assert.equal(errors.length,0,errors.join('\n'));
 const result={pass:true,stages:4,tiers,recognition:recog,model,rotation_changed:true,lighting_changed:true,js_errors:errors,fixture:'synthetic only; no visual production acceptance'};
 fs.writeFileSync(path.join(output,'browser-acceptance.json'),JSON.stringify(result,null,2));
 console.log(JSON.stringify(result));
}finally{
 if(ws&&ws.readyState===WebSocket.OPEN)ws.close();
 browser.kill();await sleep(200);
 // Profile intentionally retained in the OS temp directory for troubleshooting.
}
