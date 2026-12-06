import html,json
from pathlib import Path
from .agent import ordered_glyphs
from .hypothesis_evidence import public_glyph


def atomic_text(path,content):
    p=Path(path)
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(content,encoding="utf-8")
    tmp.replace(p)


def dump(path,doc):
    atomic_text(path,json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def public_report(mesh,s,trace):
    report={**mesh.manifest(),"completion_status":s["status"],"layout":s["layout"],
             "contract":s["contract"],"glyphs":[public_glyph(g) for g in ordered_glyphs(s)],
             "regions":list(s["regions"].values()),"evidence":list(s["views"].values()),
             "damage_candidates":list(s.get("damage",{}).values()),"reviews":list(s.get("reviews",{}).values()),"source_documents":list(s["docs"].values()),"profiles":list(s["profiles"].values()),"groove_measurements":list(s.get("grooves",{}).values()),
             "stats":{"steps":s["steps"],"images_sent":s["images_sent"],"pixels_sent":s["pixels_sent"],
                      "usage":s["usage"],"elapsed_seconds":s["elapsed"],
                      "invalid_or_repeated":sum("error" in a["result"] for a in trace)}}
    if "surface_identity" in s:
        report["surface_identity"]=s["surface_identity"]
        report["surface_checks"]=s.get("surface_checks",{})
        report["stats"]["opposite_probe_pixels"]=sum(x["raster_pixels"] for x in report["surface_checks"].values())
    if "director" in s:
        report["director"]=s["director"]
        report["layout_spans"]=[g for g in s["glyphs"].values() if g.get("layout_span")]
    if "scene_memory" in s:
        report["agent_version"]=s.get("agent_version")
        report["scene_memory"]=s["scene_memory"]
        report["hypotheses"]=list(s.get("hypotheses",{}).values())
        report["verifications"]=list(s.get("verifications",{}).values())
    required=[r for r in report["regions"] if r["required"]]
    report["coverage"]={"required":len(required),"classified":sum(r["status"]!="unseen" for r in required),
          "unseen":[r["id"] for r in required if r["status"]=="unseen"],
          "unresolved":[r["id"] for r in required if r["status"]=="unresolved"],
          "note":"Classification coverage is not readability or complete surface: candidate faces seen by six axis-aligned views only."}
    if "director" in s:
        report["coverage"]["resolved_required"]=sum(r["status"] in {"text","non_text"} for r in required)
        report["coverage"]["non_independent_regions"]=[r["id"] for r in required if r["status"]=="surface_alias"]
        report["coverage"]["independent_or_unresolved_required"]=len(required)-len(report["coverage"]["non_independent_regions"])
    report["unresolved_regions"]=report["coverage"]["unseen"]+report["coverage"]["unresolved"]
    return report


def html_report(report,trace):
    H=lambda x:html.escape(str(x),quote=True)
    assets=[]
    for ev in report["evidence"]:
        for mode,p in ev["images"].items():
            assets.append(f'<figure><img loading="lazy" src="{H(p)}" alt="{H(mode)}"><figcaption>{H(ev["id"])} · {H(ev["panel"])} · {H(mode)}</figcaption></figure>')
    for g in report.get("groove_measurements",[]):
        p=g["overlay"]["path"]
        assets.append(f'<figure><img loading="lazy" src="{H(p)}" alt="groove proposal"><figcaption>{H(g["id"])} · 提议，不是真值</figcaption></figure>')
    records=[]
    for g in report["glyphs"]:
        tx=g["observed_text"] or "□"
        cand=", ".join(c["text"] for c in g["inferred_candidates"])
        records.append(f'<tr><td>{H(g["id"])}</td><td>{H(tx)}</td><td>{H(cand)}</td><td>{H(g["confidence_class"])}</td><td>{H(g["damage_status"])}</td><td>{H(", ".join(g["evidence_ids"]))}</td></tr>')
    damage=[]
    for a in report.get("damage_candidates",[]):
        damage.append(f'<tr><td>{H(a["id"])}</td><td>{H(a["damage_status"])}</td><td>{H(a["panel"])}</td>'
                      f'<td>{H(", ".join(a["evidence_ids"]))}</td><td>{H(a["note"])}</td></tr>')
    reviews=[]
    for r in report.get("reviews",[]):
        reviews.append(f'<li>{H(r["id"])} · {H(r["status"])} · {H(r["question"])} · {H(r.get("note",""))}</li>')
    log=[]
    for e in trace:
        tool=(e.get("action") or {}).get("tool","invalid") if isinstance(e.get("action"),dict) else "invalid"
        log.append(f'<details><summary>{e["step"]} · {H(e["actor"])} · {H(tool)} · {e["latency_seconds"]:.2f}s</summary><pre>{H(json.dumps(e,ensure_ascii=False,indent=2))}</pre></details>')
    return """<!doctype html><html lang="zh"><meta charset="utf-8"><title>Stele3D survey</title>
<style>body{max-width:1180px;margin:2rem auto;padding:1rem;background:#181a1d;color:#f4f3ed;font:16px system-ui} a{color:#85cee8}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:12px}figure{margin:0;}img{width:100%;height:160px;object-fit:contain;background:#222}
td,th{padding:6px 12px;border-bottom:1px solid #666;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer}</style>""" + (
        f'<h1>Stele3D 调查</h1><p>资产 {H(report["asset_id"])} · {H(report["completion_status"])} · {H(report["unit"])}</p>'
        f'<p>已分类区域 {report["coverage"]["classified"]}/{report["coverage"]["required"]}，未读区域 {len(report["unresolved_regions"])}。已调查不等于可识读。</p>'
        f'<p><a href="survey.json">调查 JSON</a> · <a href="trace.jsonl">逐次动作</a></p>'
        '<h2>逐字记录</h2><table><tr><th>ID</th><th>实读</th><th>推断候选</th><th>类别</th><th>损伤候选</th><th>证据</th></tr>'+
        "".join(records)+'</table><h2>独立损伤候选</h2><table><tr><th>ID</th><th>类别</th><th>面</th><th>证据</th><th>备注</th></tr>'+''.join(damage)+'</table><h2>待复查与已复查</h2><ul>'+''.join(reviews)+'</ul><h2>原网格的观测</h2><div class="gallery">'+''.join(assets)+
        '</div><h2>调用回放</h2>'+''.join(log)+'</html>')


def export(out,mesh,s,trace):
    out=Path(out)
    report=public_report(mesh,s,trace)
    dump(out/"survey.json",report)
    atomic_text(out/"trace.jsonl","".join(json.dumps(x,ensure_ascii=False)+"\n" for x in trace))
    atomic_text(out/"report.html",html_report(report,trace))
    return report
