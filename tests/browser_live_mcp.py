"""Local-only simulated MCP App shell connected to the actual stdio server.

This is an integration test of the browser bridge, not a claim about a particular
Codex client's host implementation. All inputs are synthetic.
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import uvicorn
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route
from production_fixture import production_fixture

HOST='''<!doctype html><meta charset=utf-8><title>Synthetic MCP App host test</title>
<style>body{margin:0}iframe{width:100vw;height:100vh;border:0}</style>
<iframe id="app" src="/app" sandbox="allow-scripts allow-downloads allow-modals"></iframe>
<script>
window.addEventListener('message', async e=>{
 const a=document.getElementById('app');if(e.source!==a.contentWindow||e.data?.jsonrpc!=='2.0')return;
 const msg=e.data;const send=payload=>a.contentWindow.postMessage({jsonrpc:'2.0',id:msg.id,...payload},'*');
 if(msg.method==='ui/initialize'){send({result:{protocolVersion:'2026-01-26',hostInfo:{name:'local synthetic test',version:'1'},hostCapabilities:{}}});return;}
 if(msg.method==='tools/call'){
  try{const r=await fetch('/rpc',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(msg.params)});if(!r.ok)throw Error('bridge request failed');send({result:await r.json()})}
  catch(err){send({error:{code:-32000,message:err.message}})}
 }
});
</script>'''


async def run(workspace:Path):
    v1=production_fixture(workspace,"v1")
    v2=production_fixture(workspace,"v2")
    params=StdioServerParameters(command=sys.executable,args=["-m","facefit_editor.editor_server","--workspace",str(workspace)])
    async with stdio_client(params) as (read,write):
        async with ClientSession(read,write) as session:
            await session.initialize()
            assert not (await session.call_tool("production_open",{"manifest":v1})).isError
            async def home(request):return HTMLResponse(HOST)
            async def app(request):
                r=await session.read_resource("ui://facefit-production/review.html")
                return HTMLResponse(r.contents[0].text)
            async def rpc(request):
                body=await request.json()
                if body.get("name") not in ("production_current","production_record_review","review_import_3d_targets"):
                    return JSONResponse({"error":"test bridge rejected unknown method"},status_code=400)
                r=await session.call_tool(body["name"],body.get("arguments") or {})
                return JSONResponse(r.model_dump(mode="json",by_alias=True))
            async def publish(request):
                r=await session.call_tool("production_open",{"manifest":v2})
                return JSONResponse(r.model_dump(mode="json",by_alias=True),status_code=500 if r.isError else 200)
            application=Starlette(routes=[Route("/",home),Route("/app",app),Route("/rpc",rpc,methods=["POST"]),Route("/publish",publish,methods=["POST"])])
            server=uvicorn.Server(uvicorn.Config(application,host="127.0.0.1",port=0,log_level="warning",lifespan="off"))
            task=asyncio.create_task(server.serve())
            try:
                for _ in range(100):
                    if server.started:break
                    await asyncio.sleep(.1)
                assert server.started
                port=server.servers[0].sockets[0].getsockname()[1]
                script=Path(__file__).with_name("browser_live_mcp.mjs")
                child=await asyncio.create_subprocess_exec("node",str(script),f"http://127.0.0.1:{port}/",str(workspace))
                assert await child.wait()==0,"Chrome bridge failed"
                records=[json.loads(p.read_text("utf8")) for p in (workspace/"production-reviews").glob("*.json")]
                assert len(records)==1 and records[0]["feedback"]=="synthetic live-feedback check" and records[0]["decision"]=="feedback",records
                print("LIVE_MCP_ACCEPTANCE_PASS actual stdio selection, embedded browser refresh, new texture, and immutable feedback")
            finally:
                server.should_exit=True
                await task


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("workspace",type=Path)
    asyncio.run(run(parser.parse_args().workspace))
