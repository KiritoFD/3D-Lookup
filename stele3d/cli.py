import argparse,json,os,hashlib
from pathlib import Path
from .adapter import Mock,Qwen,ActionScript,Interactive
from .agent import Survey,ARMS
from .active import ActiveMeshAgent,export_trajectory
from .assets import fetch,REGISTRY
from .engine import Engine
from .geometry import Mesh,sha_file
from .report import dump,export,html_report,atomic_text
from .retrieval import Corpus
from .synthetic import make
from .evaluate import evaluate
from .handoff import build as build_handoff, preview as preview_patch, check_native



def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))

def mesh_args(p):
    p.add_argument("--mesh",required=True)
    p.add_argument("--unit",default="model_unit",choices=["mm","m","model_unit"])
    p.add_argument("--scale",default=1.,type=float)

def outarg(p): p.add_argument("--out",required=True,type=Path)

def font_default():
    return os.environ.get("STELE_CJK_FONT","/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")

def main(argv=None):
    ap=argparse.ArgumentParser(prog="stele3d")
    sub=ap.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("fetch");p.add_argument("asset",choices=REGISTRY);p.add_argument("--unpack",action="store_true");outarg(p)
    p=sub.add_parser("synthetic");outarg(p);p.add_argument("--gt-out",required=True,type=Path)
    p.add_argument("--font",default=font_default());p.add_argument("--seed",type=int,default=42)
    p.add_argument("--rows",type=int,default=8);p.add_argument("--cols",type=int,default=8)
    p.add_argument("--challenge-curved",action="store_true");p.add_argument("--erase-glyphs",type=int,default=0);p.add_argument("--cover-fragment",action="store_true");p.add_argument("--erase-behind-cover",action="store_true");p.add_argument("--grid",type=int,default=512);p.add_argument("--depth",type=float,default=.65)
    p=sub.add_parser("inspect");mesh_args(p);outarg(p)
    p.add_argument("--resolution",type=int,default=448)
    p.add_argument("--texture",action="store_true")
    p.add_argument("--asset-source",type=Path,help="Optional hash-bound provenance JSON from fetch")
    p=sub.add_parser("run");mesh_args(p);outarg(p)
    p.add_argument("--interactive",action="store_true",help="Read one human-chosen action JSON per line");p.add_argument("--mock",action="store_true");p.add_argument("--actions",type=Path,help="Local, scripted mock actions (JSONL); requires --mock");p.add_argument("--endpoint",default="http://127.0.0.1:8000/v1")
    p.add_argument("--model",default="stele-qwen");p.add_argument("--model-revision",default="unspecified")
    p.add_argument("--director",choices=["auto","bounded","legacy"],default="auto");p.add_argument("--slot-limit",type=int,default=4)
    p.add_argument("--with-texture",action="store_true",help="Bounded survey: allow original texture to assist glyph reading")
    p.add_argument("--texture-slot-zoom",choices=["off","raw","contrast"],default="off",
                   help="Experimental B6 reread of only localized unread slots")
    p.add_argument("--no-surface-dedup",action="store_true",help="Bounded survey: disable opposite-surface screening for matched baselines")
    p.add_argument("--delivery",choices=["focused","legacy"],default="focused");p.add_argument("--native-tools",action="store_true");p.add_argument("--allow-remote",action="store_true")
    p.add_argument("--timeout",type=float,default=120);p.add_argument("--output-tokens",type=int,default=2800)
    p.add_argument("--arm",default="B6",choices=sorted(ARMS))
    p.add_argument("--max-calls",type=int,default=160);p.add_argument("--max-seconds",type=float,default=2400)
    p.add_argument("--max-pixels",type=int,default=100000000);p.add_argument("--max-tokens",type=int,default=0,
                  help="Optional server prompt token cumulative budget; check after each billed turn")
    p.add_argument("--max-images-turn",type=int,default=12);p.add_argument("--overview-res",type=int,default=256)
    p.add_argument("--tiles",type=int,default=2);p.add_argument("--min-res",type=int,default=192)
    p.add_argument("--fixed-res",type=int,default=640);p.add_argument("--atlas-res",type=int,default=1536)
    p.add_argument("--corpus",type=Path);p.add_argument("--retrieval",choices=["R0","R1","R2"],default="R0")
    p.add_argument("--no-text-retrieval",action="store_true")
    p.add_argument("--corpus-asset-id",help="Canonical corpus alias for this physical object; required for R2")
    p.add_argument("--retrieval-endpoint",help="Explicit http(s) retrieval endpoint; responses are recorded with endpoint and timestamp")
    p.add_argument("--oracle-gt",type=Path)
    p.add_argument("--stop-after",type=int,help="Testing: checkpoint after this many completed actions (same output resumes)")
    p.add_argument("--agent",choices=["classic","active"],default="classic",
                   help="classic bounded/legacy loop, or the Active Mesh Evidence Agent V2")
    p.add_argument("--reasoning-effort",choices=["off","low","high","xhigh"],default="off")
    p.add_argument("--active-font",type=Path,default=None,help="CJK font for host-rendered hypothesis masks")
    p.add_argument("--active-goal",default=None,help="Task statement the active agent must pursue")
    p=sub.add_parser("replay");p.add_argument("--run",required=True,type=Path);outarg(p)
    p=sub.add_parser("evaluate");p.add_argument("--run",required=True,type=Path);p.add_argument("--gt",required=True,type=Path);p.add_argument("--damage-gt",type=Path);p.add_argument("--out",type=Path)
    p=sub.add_parser("handoff");mesh_args(p);p.add_argument("--run",required=True,type=Path);outarg(p)
    p=sub.add_parser("repair-preview");p.add_argument("--packet",required=True,type=Path)
    p.add_argument("--job",required=True);outarg(p)
    p=sub.add_parser("repair-check");p.add_argument("--packet",required=True,type=Path)
    p.add_argument("--job",required=True);p.add_argument("--candidate",required=True,type=Path)
    a=ap.parse_args(argv)
    if a.cmd=="repair-check":
        print(json.dumps(check_native(a.packet,a.job,a.candidate),ensure_ascii=False));return
    if a.cmd=="handoff":
        result=build_handoff(Mesh(a.mesh,a.unit,a.scale),a.run,a.out)
        print(json.dumps({"jobs":[{k:j[k] for k in ("job_id","action","proposal_samples","native_patch")} for j in result["jobs"]],
                          "mesh_write_authorized":False},ensure_ascii=False));return
    if a.cmd=="repair-preview":
        print(json.dumps(preview_patch(a.packet,a.job,a.out),ensure_ascii=False));return
    if a.cmd=="fetch": print(fetch(a.asset,a.out,a.unpack));return
    if a.cmd=="synthetic": print(make(a.out,a.gt_out,a.font,a.seed,a.rows,a.cols,a.grid,a.depth,a.challenge_curved,a.erase_glyphs,a.cover_fragment,a.erase_behind_cover));return
    if a.cmd=="evaluate":
        row=evaluate(read(a.run/"survey.json"),read(a.gt),damage_gt=a.damage_gt,run_dir=a.run)
        if a.out:dump(a.out,row)
        print(json.dumps(row,ensure_ascii=False,indent=2));return
    if a.cmd=="replay":
        if a.out.resolve().parent!=a.run.resolve():
            ap.error("Place replay HTML inside run directory so evidence links resolve")
        trace=[json.loads(x) for x in (a.run/"trace.jsonl").read_text(encoding="utf-8").splitlines()]
        atomic_text(a.out,html_report(read(a.run/"survey.json"),trace));print(a.out);return
    m=Mesh(a.mesh,a.unit,a.scale)
    if a.cmd=="inspect":
        if not 64<=a.resolution<=1536: ap.error("resolution must be 64–1536")
        e=Engine(m,a.out); man=m.manifest()
        if a.asset_source:
            source=read(a.asset_source)
            if source.get("sha256")!=m.hash: ap.error("Provenance SHA does not match input")
            man["source"]=source
        modes=["neutral","height","normal_rgb","rubbing","relief_local","validity"]+(["texture"] if a.texture else [])
        obs=[]
        for p in m.bounds:
            obs.append(e.render("audit_"+p,p,res=a.resolution,modes=modes))
            for az in (0,90,180,270):
                obs.append(e.render(f"audit_{p}_light{az}",p,res=a.resolution,modes=["raking_light"],azimuth=az))
        dump(a.out/"asset_manifest.json",{**man,"observations":obs,"geometry_quality_status":"manual_assessment_required"})
        doc={**man,"completion_status":"asset_inspection","coverage":{"classified":0,"required":0},
             "unresolved_regions":[],"evidence":obs,"glyphs":[]}
        atomic_text(a.out/"asset.html",html_report(doc,[]))
        print(a.out/"asset.html");return
    if not (0<=a.slot_limit<=8 and 1<=a.tiles<=8 and 1<=a.max_images_turn<=12 and 64<=a.overview_res<=1024 and
            64<=a.min_res<=1024 and a.min_res<=a.fixed_res<=1536 and a.min_res<=a.atlas_res<=3072 and
            1<=a.max_calls<=10000 and 1<=a.max_seconds<=86400 and a.max_pixels>=1 and a.max_tokens>=0
            and 1<=a.timeout<=600 and 64<=a.output_tokens<=12000):
        ap.error("Invalid run budgets/resolutions")
    if a.arm=="B0" and a.tiles!=2: ap.error("B0 uses a single full face")
    if a.retrieval!="R0" and ((a.arm!="B7" and a.agent!="active") or not a.corpus or a.no_text_retrieval):
        ap.error("R1/R2 require B7 or --agent active, plus an approved --corpus")
    if a.retrieval=="R2" and not a.corpus_asset_id: ap.error("R2 requires --corpus-asset-id")
    if (a.arm=="B8")!=bool(a.oracle_gt):
        ap.error("Only B8 accepts/requires explicit --oracle-gt")
    corpus=None
    if a.retrieval_endpoint:
        from .retrieval import HttpCorpus
        corpus=HttpCorpus(a.retrieval_endpoint,a.allow_remote,a.timeout)
    elif a.retrieval!="R0":
        corpus=Corpus(a.corpus,a.retrieval,a.corpus_asset_id or m.manifest()["asset_id"])
    oracle=None
    if a.oracle_gt:
        gt=read(a.oracle_gt)
        if gt.get("mesh_sha256")!=m.hash or gt.get("unit")!=m.unit:
            ap.error("Oracle GT must match source SHA/unit")
        oracle=[{k:item[k] for k in ("panel","world_rect")} for item in gt["glyphs"]]
        if any(x["panel"]!="front" for x in oracle):ap.error("B8 oracle currently supports canonical front only")
    directed=a.agent=="classic" and (a.director=="bounded" or (a.director=="auto" and a.arm=="B6" and not (a.mock or a.interactive)))
    if directed and (a.arm!="B6" or a.max_images_turn<3):
        ap.error("Bounded director requires B6 and at least three images per turn")
    if not directed and (a.with_texture or a.no_surface_dedup or a.texture_slot_zoom!="off"):
        ap.error("Texture and surface-dedup switches require the bounded director")
    if a.texture_slot_zoom!="off" and not a.with_texture: ap.error("Texture slot zoom requires --with-texture")
    if a.mock and a.interactive: ap.error("--mock and --interactive are mutually exclusive")
    if a.actions and not a.mock: ap.error("--actions requires --mock")
    active_system=None
    if a.agent=="active":
        from .active.runtime import SYSTEM as active_system
    adapter=(Interactive() if a.interactive else (ActionScript(a.actions) if a.actions else Mock()) if a.mock else
             Qwen(a.endpoint,a.model,a.native_tools,a.allow_remote,a.timeout,a.output_tokens,
                  reasoning_effort=a.reasoning_effort,system_prompt=active_system))
    source_digest=hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        source_digest.update(f.name.encode()+bytes.fromhex(sha_file(f)))
    settings={"model":adapter.model,"model_revision":a.model_revision,"arm":a.arm,
        "tool_source_sha256":source_digest.hexdigest(),"mock":a.mock,"actions_sha256":sha_file(a.actions) if a.actions else None,"native_tools":a.native_tools,
        "server_fingerprint":None if a.mock or a.interactive else hashlib.sha256(a.endpoint.encode()).hexdigest(),
        "max_calls":a.max_calls,"max_seconds":a.max_seconds,"max_pixels":a.max_pixels,"max_tokens":a.max_tokens,
        "max_images_turn":a.max_images_turn,"overview_resolution":a.overview_res,"tiles":a.tiles,
        "min_resolution":a.min_res,"fixed_resolution":a.fixed_res,"atlas_resolution":a.atlas_res,
        "retrieval":a.retrieval,"corpus_sha256":sha_file(a.corpus) if a.corpus and corpus else None,
        "retrieval_provider":getattr(corpus,"provider",None),
        "retrieval_endpoint":getattr(corpus,"endpoint",None),
        "corpus_asset_id":a.corpus_asset_id,"oracle_sha256":sha_file(a.oracle_gt) if oracle else None,
        "delivery":a.delivery,"parser":"native" if a.native_tools else "json","timeout":a.timeout,"output_tokens":a.output_tokens,
        "agent":a.agent,"reasoning_effort":a.reasoning_effort,"active_goal":a.active_goal}
    if directed: settings.update(director="bounded",slot_limit=a.slot_limit,with_texture=a.with_texture,
                                 surface_dedup=not a.no_surface_dedup,texture_slot_zoom=a.texture_slot_zoom)
    survey=Survey(m,a.out,adapter,settings,corpus,oracle)
    if survey.state["status"]=="paused_transport":survey.state["status"]="running"
    if a.agent=="active":
        agent=ActiveMeshAgent(survey,font_path=a.active_font or font_default())
        s=agent.run(a.stop_after)
        trace=survey.ledger.trace()
        export_trajectory(a.out,m,s,trace)
    else:
        s=survey.run(a.stop_after)
        trace=survey.ledger.trace()
    rep=export(a.out,m,s,trace)
    print(json.dumps({"report":str(a.out/"report.html"),"status":rep["completion_status"],"coverage":rep["coverage"],"stats":rep["stats"]},
                     ensure_ascii=False))
    if s["status"]=="paused_transport":raise SystemExit(2)


if __name__=="__main__": main()
