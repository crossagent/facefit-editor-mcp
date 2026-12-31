"""Process-local job control for FaceFit editor. All media and outputs stay under task workspace."""
from pathlib import Path
import json,os,re,sys,subprocess,uuid
from mcp.types import ToolAnnotations
ROOT=Path(__file__).resolve().parent.parent

def register(m,e,models,engine_python,gnm_source):
    jobs={}
    ro=ToolAnnotations(readOnlyHint=True,destructiveHint=False,openWorldHint=False)
    rw=ToolAnnotations(readOnlyHint=False,destructiveHint=False,openWorldHint=False)
    def run_path(run_id):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',run_id):raise ValueError('invalid run ID')
        return e.path('runs/'+run_id)
    def launch(action,run,args):
        if models is None:raise ValueError('start the MCP with --models pointing to official GNM assets')
        if any(j['run']==str(run) and j['process'].poll() is None for j in jobs.values()):raise ValueError('another solve is active for this run')
        j=uuid.uuid4().hex[:12];jd=e.path('jobs');jd.mkdir(exist_ok=True)
        log=jd/(j+'.log');env=os.environ.copy()
        local=[str(ROOT)]
        if gnm_source:local.append(str(gnm_source))
        if env.get('PYTHONPATH'):local.append(env['PYTHONPATH'])
        env['PYTHONPATH']=os.pathsep.join(local)
        argv=[str(engine_python),'-B','-m','facefit_editor.engine',action,'--run',str(run),'--models',str(models),*args]
        opts={'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {'start_new_session':True}
        with log.open('xb') as stream:proc=subprocess.Popen(argv,env=env,stdout=stream,stderr=subprocess.STDOUT,**opts)
        jobs[j]={'run':str(run),'action':action,'log':log,'process':proc}
        return {'job_id':j,'state':'running','action':action}
    def candidate(run_id,version):
        r=run_path(run_id)
        if version is None:version=json.loads((r/'latest.json').read_text('utf8'))['candidate']
        if not re.fullmatch(r'candidate-[0-9]{3,}',version):raise ValueError('invalid candidate ID')
        return e.path('runs/'+run_id+'/candidates/'+version)
    @m.tool(annotations=rw)
    def facefit_prepare(run_id:str,images:list[str],boxes:list[list[float]|None]|None=None)->dict:
        """Detect one person's face in 2–20 local workspace photos and cache official GLR/GMR observations. Optional EXIF-oriented original-image [left,top,right,bottom] boxes."""
        run=run_path(run_id)
        if run.exists():raise ValueError('run already exists')
        if not 2<=len(images)<=20 or len(set(images))!=len(images) or (boxes is not None and len(boxes)!=len(images)):raise ValueError('invalid image batch')
        manifest=[]
        for i,x in enumerate(images):
            p=e.path(x)
            if not p.is_file():raise ValueError('source is not a workspace image')
            manifest.append({'file':str(p),'box':boxes[i] if boxes else None})
        run.parent.mkdir(exist_ok=True);jd=e.path('jobs');jd.mkdir(exist_ok=True)
        f=jd/('manifest-'+uuid.uuid4().hex+'.json')
        with f.open('x',encoding='utf8') as out:json.dump(manifest,out)
        return launch('prepare',run,['--manifest',str(f)])
    @m.tool(annotations=rw)
    def facefit_fit(run_id:str)->dict:
        """Run the unchanged official 2000-step same-person Fitter on cached observations."""
        r=run_path(run_id)
        if not (r/'fit/landmarks.npz').exists():raise ValueError('prepare photos first')
        return launch('fit',r,[])
    @m.tool(annotations=rw)
    def facefit_refit(run_id:str,targets_file:str,previous_version:str,confirmed:bool=False)->dict:
        """Project approved 3D target intentions into new 2D constraints and run official Fitter; never change original photographs or original GLR observations."""
        if not confirmed:raise ValueError('human confirmation required before starting a new solve')
        r=run_path(run_id);p=candidate(run_id,previous_version);t=e.path(targets_file)
        if not t.is_file():raise ValueError('target file missing')
        return launch('refit',r,['--targets',str(t),'--previous',str(p)])
    @m.tool(annotations=ro)
    def facefit_job_status(job_id:str)->dict:
        """Poll a job started by this MCP process; includes last log lines."""
        j=jobs.get(job_id)
        if not j:raise ValueError('unknown job in this editor session')
        code=j['process'].poll();tail=j['log'].read_text('utf8',errors='replace').splitlines()[-12:] if j['log'].exists() else []
        return {'job_id':job_id,'state':'running' if code is None else 'complete' if code==0 else 'failed','exit_code':code,'log_tail':tail}
    @m.tool(annotations=ro)
    def facefit_list_candidates(run_id:str)->dict:
        """List actual immutable solver versions and metrics, not synthetic previews."""
        r=run_path(run_id)/'candidates'
        return {'candidates':[{'version':p.name,**json.loads((p/'result.json').read_text('utf8'))} for p in sorted(r.glob('candidate-*')) if (p/'result.json').is_file()]}
    @m.tool(annotations=rw)
    def facefit_open_candidate(run_id:str,version:str|None=None)->dict:
        """Open a real solved version. Left gray mesh and all photo projections update from cache."""
        p=candidate(run_id,version)/'review-3d-preview-data.json'
        return e.open(p.relative_to(e.workspace).as_posix())
    @m.tool(annotations=ro)
    def facefit_export_paths(run_id:str,version:str|None=None)->dict:
        """Get workspace-relative native neutral OBJ, identity/pose parameters, and immutable review evidence."""
        p=candidate(run_id,version)
        if not (p/'result.json').is_file():raise ValueError('candidate not complete')
        return {k:(p/f).relative_to(e.workspace).as_posix() for k,f in {'neutral_mesh':'neutral.obj','native_identity':'candidate.npz','posed_meshes':'posed.npz','metrics':'result.json','review':'review-3d-preview-data.json'}.items()}
