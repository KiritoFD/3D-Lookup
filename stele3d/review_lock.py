"""Bind offline scoring to the sealed reference, prepared paired slots, and call receipts."""
from hashlib import sha256
import json
from pathlib import Path
from PIL import Image

from .geometry import sha_file

MODES=("texture","relief_local")
INSTRUCTION="只看当前框中的一个字。不能明确区分时返回 null。纹理是外观，不是刻槽深度。"
DRAFT_WARNING="首读是待核对的假设。若画面与首读不符，以画面为先。"


def read(path):
    return Path(path).read_text(encoding="utf-8")


def checked_reference(path,lock,manifest_hash):
    raw=Path(path).read_bytes()
    if (lock["reference_sha256"]!=sha256(raw).hexdigest() or
        lock["input_manifest_sha256"]!=manifest_hash):
        raise ValueError("Reference or input manifest differs from the committed holdout lock")
    return json.loads(raw)


def eligible_from_bundle(bundle,drafts,review,manifest_hash,draft_hash):
    bundle=Path(bundle)
    audit_path=bundle/"audit.json"
    audit_bytes=audit_path.read_bytes()
    audit=json.loads(audit_bytes)
    arm=review["arm"]
    if (arm not in {"blind","draft_shown"} or audit["draft_sha256"]!=draft_hash or
        review["draft_sha256"]!=draft_hash or audit["input_manifest_sha256"]!=manifest_hash or
        review["verifier_audit_sha256"]!=sha256(audit_bytes).hexdigest()):
        raise ValueError("Review not bound to this verifier package and draft")
    limit=audit["limit_per_case"]
    if type(limit) is not int or not 1<=limit<=3:
        raise ValueError("Verifier exceeds preregistered cap")
    planned={}
    for case,rows in drafts.items():
        def stable(g):
            return sha256(json.dumps([manifest_hash,case,g["id"]],ensure_ascii=False).encode()).hexdigest()
        candidates=[g for g in rows["glyphs"] if g["observed_text"] is not None]
        if len({g["id"] for g in candidates})!=len(candidates):
            raise ValueError("Duplicate initial claim")
        for i,g in enumerate(sorted(candidates,key=stable)[:limit],1):
            planned[f"{case}_{i}"]=(case,g)
    prepared={}
    for s in audit["samples"]:
        key=s["id"]
        if key not in planned or key in prepared:
            raise ValueError("Unexpected or duplicate prepared sample")
        case,g=planned[key]
        if (s["case"],s["glyph_id"])!=(case,g["id"]) or s["status"] not in {"paired","ineligible_source_hits"}:
            raise ValueError("Sample does not match selected draft glyph")
        if s["status"]=="paired" and s["bbox_1000"]!=g["bbox_1000"]:
            raise ValueError("Sample moved its draft glyph")
        prepared[key]=s
    if set(prepared)!=set(planned):
        raise ValueError("Verifier package omitted planned samples")
    paired={key:s for key,s in prepared.items() if s["status"]=="paired"}
    if (audit["paired_queries_per_arm"],audit["pixels_per_arm"])!=(len(paired),len(paired)*2*256**2):
        raise ValueError("Preparation budget mismatch")
    reader=(bundle/"reader").resolve()
    for name in ("blind","draft_shown"):
        samples=json.loads(read(reader/(name+".json")))["rows"]
        if len(samples)!=len(paired) or {s["id"] for s in samples}!=set(paired):
            raise ValueError("Reader bundles do not cover the same paired samples")
        for s in samples:
            k=s["id"]
            keys={"id","instruction","images"}
            if name=="draft_shown": keys|={"initial_hypothesis","hypothesis_warning"}
            if (set(s)!=keys or s["instruction"]!=INSTRUCTION or s["images"]!=paired[k]["images"] or
                (name=="draft_shown" and (s["initial_hypothesis"]!=planned[k][1]["observed_text"] or
                                         s["hypothesis_warning"]!=DRAFT_WARNING))):
                raise ValueError("Reader bundle changed paired evidence or revealed an unexpected draft")
    for s in paired.values():
        images=s["images"]
        if tuple(x["mode"] for x in images)!=MODES:
            raise ValueError("Unexpected paired evidence modes")
        for x in images:
            path=(reader/x["file"]).resolve()
            if (x["pixels"]!=256**2 or not path.is_relative_to(reader) or
                not path.is_file() or sha_file(path)!=x["sha256"]):
                raise ValueError("Paired image hash, path or budget mismatch")
            with Image.open(path) as view:
                if view.size!=(256,256): raise ValueError("Paired image dimensions changed")
    receipts={}
    for receipt in review["receipts"]:
        k=receipt["id"]
        if k not in paired or k in receipts or receipt["image_sha256"]!=[x["sha256"] for x in paired[k]["images"]]:
            raise ValueError("Receipt does not attest the paired image bytes")
        receipts[k]=receipt
    if set(receipts)!=set(paired):
        raise ValueError("Incomplete verifier receipts; do not score a selective subset")
    eligible={case:set() for case in drafts}
    for key in paired:
        case,g=planned[key]
        eligible[case].add(g["id"])
    return eligible
