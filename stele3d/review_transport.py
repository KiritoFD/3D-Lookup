"""Stateless paired verifier requests and host-side exact-wire receipts."""
import base64
from hashlib import sha256
import json
from pathlib import Path
from uuid import UUID, uuid4

from .review_lock import eligible_from_bundle

ARMS=("blind","draft_shown")
SCHEMA="stele3d-flash-verifier-wire-v1"
OUTPUT_RULE='只返回一个 JSON 对象：{"text":"一个字"}，看不清则 {"text":null}。不要按上下文补字。'


def sha(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def body_for(reader,row,model):
    if not isinstance(model,str) or "flash" not in model.lower() or "27b" in model.lower():
        raise ValueError("Use a Flash model, not 27B")
    text=row["instruction"]+"\n"+OUTPUT_RULE
    if "initial_hypothesis" in row:
        text+="\n"+row["hypothesis_warning"]+"\n首读："+row["initial_hypothesis"]
    content=[{"type":"text","text":text}]
    root=Path(reader).resolve()
    for image in row["images"]:
        path=(root/image["file"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Image escaped reader directory")
        raw=path.read_bytes()
        if sha(raw)!=image["sha256"]:
            raise ValueError("Reader bytes changed before serialization")
        content.append({"type":"text","text":image["mode"]})
        content.append({"type":"image_url","image_url":{"url":"data:image/png;base64,"+
                        base64.b64encode(raw).decode("ascii")}})
    return json.dumps({"model":model,"messages":[{"role":"user","content":content}],
                       "max_tokens":128,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}},
                      ensure_ascii=False,separators=(",",":"),sort_keys=True).encode()


def decision_from_raw(raw,initial):
    response=json.loads(raw)
    choice,=response["choices"]
    if choice.get("finish_reason")!="stop":
        raise ValueError("Incomplete verifier response")
    result=json.loads(choice["message"]["content"])
    if not isinstance(result,dict) or set(result)!={"text"}:
        raise ValueError("Unexpected verifier output")
    value=result["text"]
    if value is not None and (not isinstance(value,str) or len(value)!=1 or value.isspace()):
        raise ValueError("Expected one character or null")
    for k in ("model","id"):
        if not isinstance(response.get(k),str) or not response[k].strip():
            raise ValueError("Verifier response missing model or provider response ID")
    return ({"action":"withhold"} if value is None else {"action":"keep"} if value==initial else
            {"action":"replace","text":value}),response["model"],response["id"]


def load_reader(bundle,arm):
    return {r["id"]:r for r in read(Path(bundle)/"reader"/(arm+".json"))["rows"]}


def images(row):
    return [x["sha256"] for x in row["images"]]


def layout(bundle):
    f=Path(bundle)/"audit.json"
    raw=f.read_bytes()
    return sha(raw),{r["id"]:r for r in json.loads(raw)["samples"] if r["status"]=="paired"}


def execute(bundle,drafts,manifest_hash,draft_hash,out,model,send):
    bundle,out=Path(bundle),Path(out)
    audit_hash,plan=layout(bundle)
    rows={arm:load_reader(bundle,arm) for arm in ARMS}
    reports={}
    for arm in ARMS:
        report={"arm":arm,"verifier_audit_sha256":audit_hash,"draft_sha256":draft_hash,
                "receipts":[{"id":k,"image_sha256":images(row)} for k,row in rows[arm].items()]}
        eligible_from_bundle(bundle,drafts,report,manifest_hash,draft_hash)
        reports[arm]={**report,"schema":SCHEMA,"run_id":str(uuid4()),"requested_model":model,"receipts":[],
                      "cases":[{"id":k,"decisions":{}} for k in drafts]}
    if not plan:
        raise ValueError("No eligible paired verifier calls")
    bodies={arm:{k:body_for(bundle/"reader",rows[arm][k],model) for k in plan} for arm in ARMS}
    out.mkdir(parents=True,exist_ok=False)
    cases={arm:{c["id"]:c["decisions"] for c in rep["cases"]} for arm,rep in reports.items()}
    for k in sorted(plan):
        # Freeze a reproducible arm order per sample without making either call stateful.
        order=ARMS if int(sha((audit_hash+k).encode()),16)%2==0 else ARMS[::-1]
        for arm in order:
            request_id=str(uuid4())
            body=bodies[arm][k]
            stub={"id":k,"arm":arm,"request_id":request_id,"image_sha256":images(rows[arm][k]),
                  "body_sha256":sha(body)}
            (out/(request_id+".request.json")).write_text(json.dumps(stub,ensure_ascii=False)+"\n")
            raw=send(body,request_id)
            (out/(request_id+".response.json")).write_bytes(raw)
            s=plan[k]
            rule,resolved,provider=decision_from_raw(raw,rows["draft_shown"][k]["initial_hypothesis"])
            reports[arm]["receipts"].append({**stub,"response_sha256":sha(raw),"resolved_model":resolved,
                                            "provider_response_id":provider})
            cases[arm][s["case"]][s["glyph_id"]]=rule
    validate_wire_pair(bundle,drafts,reports,manifest_hash,draft_hash,out)
    for arm,r in reports.items():
        (out/(arm+".json")).write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return reports


def validate_wire_pair(bundle,drafts,reports,manifest_hash,draft_hash,out):
    if set(reports)!=set(ARMS):
        raise ValueError("Expected both verifier arms")
    _,plan=layout(bundle)
    runs=set(); requests=set(); providers=set(); resolved_models=set(); requested_models=set()
    expected=None
    for arm in ARMS:
        report=reports[arm]; model=report["requested_model"]; run=report["run_id"]
        if report["schema"]!=SCHEMA or arm!=report["arm"] or str(UUID(run))!=run or run in runs:
            raise ValueError("Missing or duplicate independent arm identity")
        runs.add(run)
        requested_models.add(model)
        expected=eligible_from_bundle(bundle,drafts,report,manifest_hash,draft_hash)
        rows=load_reader(bundle,arm)
        initial=load_reader(bundle,"draft_shown")
        decisions={k:{} for k in drafts}
        for r in report["receipts"]:
            k=r["id"]; req=r["request_id"]
            if r["arm"]!=arm or str(UUID(req))!=req or req in requests:
                raise ValueError("Wrong arm or duplicate request ID")
            requests.add(req)
            fields=("id","arm","request_id","image_sha256","body_sha256")
            stub=read(Path(out)/(req+".request.json"))
            if stub!={key:r[key] for key in fields} or r["body_sha256"]!=sha(body_for(Path(bundle)/"reader",rows[k],model)):
                raise ValueError("Request digest differs from the exact serialized arm")
            raw=(Path(out)/(req+".response.json")).read_bytes()
            if r["response_sha256"]!=sha(raw):
                raise ValueError("Raw response hash mismatch")
            rule,resolved,provider=decision_from_raw(raw,initial[k]["initial_hypothesis"])
            if (r["resolved_model"],r["provider_response_id"])!=(resolved,provider) or provider in providers:
                raise ValueError("Resolved model or unique provider response ID mismatch")
            if "flash" not in resolved.lower() or "27b" in resolved.lower():
                raise ValueError("Provider did not attest a Flash model")
            providers.add(provider); resolved_models.add(resolved)
            s=plan[k]
            decisions[s["case"]][s["glyph_id"]]=rule
        if len(report["cases"])!=len(drafts) or {c["id"]:c["decisions"] for c in report["cases"]}!=decisions:
            raise ValueError("Review decisions differ from verified raw responses")
    if len(requested_models)!=1 or len(resolved_models)!=1:
        raise ValueError("Arms did not use a common requested and resolved model")
    return expected
