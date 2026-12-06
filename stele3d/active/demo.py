"""Build a self-contained HTML player for recorded active-agent trajectories."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

from PIL import Image

from ..report import atomic_text


def _image_uri(path: Path) -> str:
    with Image.open(path) as source:
        source.thumbnail((720, 720))
        buffer = io.BytesIO()
        source.convert("RGB").save(buffer, format="JPEG", quality=72, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def build_demo(run_dirs, output_path, title="Stele3D · Active Mesh Evidence Agent"):
    trajectories = []
    for run_dir in run_dirs:
        run = Path(run_dir)
        doc = json.loads((run / "active_trajectory.json").read_text(encoding="utf-8"))
        evidence = doc.get("scene_memory", {}).get("evidence", {})
        images = {}
        for step in doc["steps"]:
            for observation in step.get("observations", []):
                vid, mode = observation.get("view_id"), observation.get("mode")
                if not vid or mode == "proposal" or f"{vid}:{mode}" in images:
                    continue
                meta = evidence.get(vid)
                if not meta or mode not in meta.get("modes", []):
                    continue
                rel = None
                for view in doc.get("scene_memory", {}).get("evidence", {}).values():
                    if view.get("id") == vid:
                        rel = view.get("images", {}).get(mode)
                if rel is None:
                    # The compact memory stores hashes, not paths; recover from the run's survey manifest.
                    survey = json.loads((run / "survey.json").read_text(encoding="utf-8"))
                    match = next((v for v in survey.get("evidence", []) if v["id"] == vid), None)
                    rel = match["images"].get(mode) if match else None
                if rel and (run / rel).is_file():
                    images[f"{vid}:{mode}"] = _image_uri(run / rel)
            result = step.get("result") or {}
            vid = result.get("view_id")
            if vid and vid in evidence:
                survey = json.loads((run / "survey.json").read_text(encoding="utf-8"))
                match = next((v for v in survey.get("evidence", []) if v["id"] == vid), None)
                if match:
                    for mode, rel in match["images"].items():
                        key = f"{vid}:{mode}"
                        if key not in images and (run / rel).is_file():
                            images[key] = _image_uri(run / rel)
        for step in doc["steps"]:
            step["images"] = [
                {"src": images[f"{o['view_id']}:{o['mode']}"],
                 "caption": f"{o['view_id']} \u00b7 {o['mode']} \u00b7 {o.get('pixels', 0):,}px"}
                for o in step.get("observations", [])
                if f"{o.get('view_id')}:{o.get('mode')}" in images
            ]
        trajectories.append({"name": run.name, "data": doc, "images": images})
    payload = json.dumps(trajectories, ensure_ascii=False, separators=(",", ":"))
    html = _TEMPLATE.replace("__TITLE__", title).replace("__PAYLOAD__", payload)
    atomic_text(output_path, html)


_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#11100f;--panel:#191614;--panel2:#211d19;--ink:#f1ebe1;--muted:#a69d8f;--line:#ffffff14;--gold:#d3a15c;--green:#79c79b;--red:#e38b7b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif}header{padding:22px 28px;border-bottom:1px solid var(--line);background:linear-gradient(120deg,#251d14,#161311 60%)}h1{margin:0;font-size:22px;letter-spacing:.02em}.sub{color:var(--muted);margin-top:4px}.wrap{display:grid;grid-template-columns:290px 1fr;align-items:start}.side{border-right:1px solid var(--line);padding:18px;background:#141210}.traj{width:100%;text-align:left;padding:12px;border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:10px;margin-bottom:10px;cursor:pointer}.traj.active{border-color:#d3a15c88;background:#2a2118}.traj b{display:block}.traj small{color:var(--muted)}.tag{display:inline-block;margin-top:4px;padding:1px 7px;border-radius:99px;font-size:10px;letter-spacing:.03em}.tag.real{background:#79c79b22;color:#8fd7b0}.tag.script{background:#e3a27b22;color:#e8b394}.timeline{max-height:520px;overflow:auto;margin-top:16px;padding-right:4px}.step{padding:9px 10px;border-left:2px solid transparent;color:var(--muted);cursor:pointer;border-radius:0 7px 7px 0}.step.active{background:#ffffff08;border-left-color:var(--gold);color:var(--ink)}.step .tool{font-weight:600;color:#e7c795}.main{padding:24px;min-width:0}.grid{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(300px,.8fr);gap:18px}.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden}.card h2{margin:0;padding:12px 14px;border-bottom:1px solid var(--line);font-size:14px}.imgs{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px;padding:12px}.imgs figure{margin:0}.imgs img{width:100%;max-height:360px;object-fit:contain;background:#0c0b0a;border-radius:7px}.imgs figcaption{color:var(--muted);font-size:11px;padding-top:4px;text-align:center}.json{max-height:520px;overflow:auto;padding:12px;white-space:pre-wrap;word-break:break-word;font:12px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;color:#d8cfc2}.badge{display:inline-block;padding:2px 8px;border-radius:99px;background:#d3a15c1f;color:#e7c795;font-size:11px}.stats{display:flex;gap:18px;flex-wrap:wrap;color:var(--muted);padding:12px 14px;border-top:1px solid var(--line)}.stats b{color:var(--ink)}.glyphs{display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding:10px 14px;border-top:1px solid var(--line)}.glabel{color:var(--muted);font-size:11px;margin-right:6px}.glyph{display:inline-grid;place-items:center;width:30px;height:30px;border:1px solid #ffffff1f;border-radius:6px;background:#ffffff08;font-size:17px;font-family:"Noto Serif SC","Songti SC",serif}.glyph.muted{color:#6f675d}.empty{color:var(--muted);padding:30px;text-align:center}button{font:inherit}@media(max-width:900px){.wrap{grid-template-columns:1fr}.side{border-right:0;border-bottom:1px solid var(--line)}.timeline{max-height:220px}.grid{grid-template-columns:1fr}}
</style></head><body>
<header><h1>__TITLE__</h1><div class="sub">原生 Mesh 几何查询 · 证据与假说分离 · 单文件离线演示；绿色=真实模型调用，橙色=脚本动作配真实几何计算</div></header>
<div class="wrap"><aside class="side"><div id="trajectories"></div><div class="timeline" id="timeline"></div></aside><main class="main" id="main"></main></div>
<script>
const TRAJS=__PAYLOAD__;
let ti=0,si=0;
function esc(v){return String(v===undefined||v===null?"":v).replace(/[&<>"']/g,function(c){return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c];});}
function renderTrajs(){
  var box=document.getElementById("trajectories");
  box.innerHTML=TRAJS.map(function(t,i){
    var cls="traj"+(i===ti?" active":"");
    var tag=t.data.scripted?"script":"real";
    var label=t.data.scripted?"脚本动作 / 真实几何":"真实模型调用";
    return '<button class="'+cls+'" onclick="pickTraj('+i+')"><b>'+esc(t.name)+'</b>'+
      '<small>'+esc(t.data.status)+' \u00b7 '+t.data.stats.steps+' steps \u00b7 '+t.data.stats.images_sent+' images</small>'+
      '<span class="tag '+tag+'">'+label+'</span></button>';
  }).join("");
}
function glyphStrip(d){
  var g=(d.scene_memory&&d.scene_memory.glyphs)||{};
  var rows=Object.keys(g).map(function(k){return g[k];});
  if(!rows.length){return "";}
  var cells=rows.map(function(r){
    var ch=r.observed_text||"\u25a1";
    var cls=r.observed_text?"":" muted";
    return '<span class="glyph'+cls+'" title="'+esc(r.glyph_id)+' bbox '+esc(JSON.stringify(r.bbox_1000))+'">'+esc(ch)+'</span>';
  }).join("");
  return '<div class="glyphs"><span class="glabel">\u5df2\u767b\u8bb0 '+rows.length+' \u5b57\u4f4d</span>'+cells+'</div>';
}
function pickTraj(i){ti=i;si=0;renderTrajs();render();}
function pickStep(i){si=i;render();}
function render(){
  var t=TRAJS[ti],d=t.data,st=d.steps[si];
  document.getElementById("timeline").innerHTML=d.steps.map(function(x,i){
    var cls="step"+(i===si?" active":"");
    var hint=x.purpose||(x.args&&x.args.region_id)||(x.result&&x.result.error)||"";
    return '<div class="'+cls+'" onclick="pickStep('+i+')"><span class="tool">'+
      String(i+1).padStart(2,"0")+' \u00b7 '+esc(x.tool||"invalid")+'</span><br>'+esc(String(hint).slice(0,70))+'</div>';
  }).join("");
  var imgs=st.images||[];
  var gallery=imgs.length?imgs.map(function(it){return '<figure><img src="'+it.src+'" alt="evidence"><figcaption>'+esc(it.caption)+'</figcaption></figure>';}).join(""):'<div class="empty">\u672c\u8f6e\u65e0\u56fe\u50cf\uff1b\u51e0\u4f55\u67e5\u8be2\u7ed3\u679c\u89c1\u53f3\u4fa7\u3002</div>';
  var payload={action:{tool:st.tool,args:st.args,purpose:st.purpose},result:st.result,recommended_actions:st.recommended_actions,usage:st.usage};
  document.getElementById("main").innerHTML=
    '<div class="card"><h2>'+esc(d.asset.mesh_sha256.slice(0,12))+' \u00b7 '+esc(d.status)+
      ' <span class="badge">'+esc(d.model)+'</span> <span class="badge">'+esc(d.agent_version)+'</span></h2>'+
      '<div class="json" style="max-height:110px;border-top:1px solid var(--line)">'+esc(d.goal||"\uff08\u65e0\u663e\u5f0f\u4efb\u52a1\u9648\u8ff0\uff09")+'</div>'+
      glyphStrip(d)+
      '<div class="stats"><span>Steps <b>'+d.stats.steps+'</b></span><span>Images <b>'+d.stats.images_sent+'</b></span>'+
      '<span>Pixels <b>'+d.stats.pixels_sent.toLocaleString()+'</b></span>'+
      '<span>Elapsed <b>'+d.stats.elapsed_seconds.toFixed(1)+'s</b></span>'+
      '<span>Invalid <b>'+d.stats.invalid_or_repeated+'</b></span></div></div>'+
    '<div class="grid" style="margin-top:18px"><section class="card"><h2>Step '+(si+1)+' \u00b7 '+esc(st.tool||"invalid")+'</h2>'+
      '<div class="imgs">'+gallery+'</div></section>'+
      '<section class="card"><h2>Action / Result</h2><div class="json">'+esc(JSON.stringify(payload,null,2))+'</div></section></div>';
}
renderTrajs();render();
</script></body></html>"""
