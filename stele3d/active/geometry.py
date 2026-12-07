"""Native, read-only mesh queries for the active evidence agent."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, label
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..geometry import Camera, local_relief, surface_base
from ..hypothesis_evidence import crop_pixels
from ..hypothesis_verify import verify_candidate_glyph
from ..active_view import nominate


def _digest_ids(ids: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def _region_view(survey, region_id: str, modes=("neutral",), resolution: int = 512):
    state = survey.state
    region = survey.region(region_id)
    candidates = [
        view for view in state["views"].values()
        if view.get("region_id") == region_id and view["panel"] == region["panel"]
        and all(mode in view["images"] for mode in modes)
    ]
    if candidates:
        return max(candidates, key=lambda view: max(view["camera"]["width"], view["camera"]["height"]))
    ident = f"geo_{region_id}_{state['steps'] + 1:04}"
    view = survey.engine.render(
        ident, region["panel"], region["rect"], resolution, modes,
        center_depth=float(np.median(survey.mesh.vertices[:, 2])) if region["panel"] in {"front", "back"} else None,
    )
    view["region_id"] = region_id
    view["delivery_status"] = "host_geometry_only"
    state["views"][ident] = view
    return view


def _region_faces(survey, region_id: str, resolution: int = 512):
    state = survey.state
    region = survey.region(region_id)
    ref = f"evidence/{region_id}_native_faces.npz"
    path = survey.out / ref
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            return data["face_id"], ref, str(data["digest"])
    view = _region_view(survey, region_id, ("neutral",), resolution)
    _, faces, barycentric, _ = survey.engine.raw(view)
    ids = np.unique(faces[faces >= 0]).astype(np.int64)
    if not len(ids):
        raise ValueError("Region has no measured source faces")
    digest = _digest_ids(ids)
    np.savez_compressed(path, face_id=ids, digest=np.asarray(digest))
    return ids, ref, digest


def _rect_pixels(view, rect, frame):
    camera = Camera(**view["camera"])
    corners = np.array([[rect[0], rect[3], 0.0], [rect[2], rect[1], 0.0]])
    projected = camera.project(corners @ frame)[:, :2]
    x0, y0 = np.floor(projected.min(0) * [camera.width, camera.height]).astype(int)
    x1, y1 = np.ceil(projected.max(0) * [camera.width, camera.height]).astype(int)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(camera.width, x1), min(camera.height, y1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Region projects outside the observation")
    return np.s_[y0:y1, x0:x1]


def query_region(survey, args):
    region = survey.region(args["region_id"])
    ids, ref, digest = _region_faces(survey, region["id"])
    children = [r["id"] for r in survey.state["regions"].values() if r.get("parent_region") == region["id"]]
    evidence = [vid for vid, view in survey.state["views"].items() if view.get("region_id") == region["id"]]
    rect = np.asarray(region["rect"], dtype=float)
    return {
        "region_id": region["id"], "unit": survey.mesh.unit,
        "panel": region["panel"], "world_bbox": [round(v, 4) for v in rect.tolist()],
        "status": region["status"], "source_face_count": int(len(ids)),
        "source_face_ids_sha256": digest, "source_face_ids_ref": ref,
        "child_regions": children, "evidence_ids": evidence,
        "validity": "measured_native_faces" if len(ids) else "no_measured_support",
        "next": "query_surface 取表面属性，query_topology 取边界，measure_relief 取刻深。",
    }


def _face_geometry(mesh, ids):
    triangles = mesh.vertices[mesh.faces[ids]]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(normals, axis=1) * 0.5
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    return triangles, normals, areas


def query_surface(survey, args):
    ids, ref, digest = _region_faces(survey, args["region_id"])
    triangles, normals, areas = _face_geometry(survey.mesh, ids)
    total_area = float(areas.sum())
    normal_spread = float(np.mean(1.0 - np.abs(normals @ np.median(normals, axis=0))))
    edge_lengths = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
    roughness = float(np.std(edge_lengths) / max(np.mean(edge_lengths), 1e-20))
    density = float(len(ids) / max(total_area, 1e-20))
    readout = "表面法线较一致" if normal_spread < 0.08 else "表面法线变化明显，可能存在曲面或损伤"
    return {
        "region_id": args["region_id"], "unit": survey.mesh.unit,
        "native_face_count": int(len(ids)), "source_face_ids_sha256": digest, "source_face_ids_ref": ref,
        "surface_area": round(total_area, 4), "normal_variation": round(normal_spread, 5),
        "edge_roughness": round(roughness, 5), "face_density_per_area": round(density, 4),
        "median_edge_length": round(float(np.median(edge_lengths)), 6),
        "readout": readout, "interpretation_limit": "标量几何摘要不能直接区分刻字、自然起伏或扫描噪声。",
        "validity": "measured_native_faces",
        "next": "normal_variation>0.15 时改查 query_topology 或换视角；否则可用 measure_relief 定量刻深。",
    }


def query_topology(survey, args):
    ids, ref, digest = _region_faces(survey, args["region_id"])
    faces = survey.mesh.faces[ids]
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[counts == 1]
    nonmanifold = unique[counts > 2]
    vertices, inverse = np.unique(faces.ravel(), return_inverse=True)
    tri = inverse.reshape(-1, 3)
    rows = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2]])
    cols = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0]])
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(vertices), len(vertices))).tocsr()
    components, _ = connected_components(graph, directed=False)
    return {
        "region_id": args["region_id"], "unit": survey.mesh.unit,
        "native_face_count": int(len(ids)), "vertex_count": int(len(vertices)),
        "boundary_edge_count": int(len(boundary)), "nonmanifold_edge_count": int(len(nonmanifold)),
        "connected_components": int(components), "source_face_ids_sha256": digest,
        "source_face_ids_ref": ref,
        "readout": "区域存在开放边界" if len(boundary) else "区域边界面均为二面相邻",
        "interpretation_limit": "边界可能来自 ROI 裁剪、真实孔洞或网格拓扑，不能直接判定损伤成因。",
        "validity": "measured_native_topology",
        "next": "开放边界多时先确认是否 ROI 裁剪造成，再考虑 register_damage missing_surface。",
    }


def measure_relief(survey, args):
    region = survey.region(args["region_id"])
    view = survey.view(args["view_id"]) if args.get("view_id") else _region_view(
        survey, region["id"], ("relief_local",), 512
    )
    if view["panel"] != region["panel"]:
        raise ValueError("Relief view and region panels differ")
    z, _, _, base = survey.engine.raw(view)
    sl = _rect_pixels(view, region["rect"], survey.mesh.frames[view["panel"]])
    with np.load(survey.out / view["raw"], allow_pickle=False) as data:
        local = data["local_relief"] if "local_relief" in data else local_relief(z, surface_base(z))
    values = local[sl]
    valid = values[np.isfinite(values)]
    if len(valid) < 32:
        raise ValueError("Insufficient measured relief samples")
    median = float(np.median(valid))
    mad = float(np.median(np.abs(valid - median)) * 1.4826)
    threshold = median + max(3.0 * mad, 1e-12)
    mask = np.isfinite(values) & (values > threshold)
    labeled, count = label(mask)
    if count:
        sizes = np.bincount(labeled.ravel()); sizes[0] = 0
        largest = int(sizes.argmax())
        continuity = float(sizes[largest] / max(int(mask.sum()), 1))
        width = float(distance_transform_edt(labeled == largest).max() * 2.0) if (labeled == largest).any() else 0.0
    else:
        continuity, width = 0.0, 0.0
    yy, xx = np.nonzero(mask)
    direction = None
    if len(xx) >= 8:
        _, _, vh = np.linalg.svd(np.c_[xx - xx.mean(), yy - yy.mean()], full_matrices=False)
        direction = float(np.degrees(np.arctan2(vh[0, 1], vh[0, 0])))
    pitch = max(Camera(**view["camera"]).pitch)
    to_mm = 1000.0 if survey.mesh.unit == "m" else 1.0
    depth = float(np.percentile(valid, 95) - np.percentile(valid, 5))
    return {
        "region_id": region["id"], "view_id": view["id"],
        "unit": survey.mesh.unit, "groove_depth": round(depth * to_mm, 4),
        "groove_width_estimate": round(width * pitch * to_mm, 4),
        "continuity_ratio": round(continuity, 4),
        "direction_deg": None if direction is None else round(direction, 2),
        "readout": "检测到连续局部凹槽" if continuity >= 0.55 else "局部凹槽不连续或不足以确认",
        "interpretation_limit": "凹槽不等于人工刻字或裂纹；需结合截面、拓扑与其他视角。",
        "validity": "measured_relief" if len(valid) >= 32 else "insufficient_samples",
        "evidence_id": f"geo_relief_{region['id']}_{view['id']}",
        "next": ("连续性足够：用 propose_hypothesis 提出候选字，再 verify_hypothesis 反证。"
                 if continuity >= 0.55 else
                 "连续性不足：该字位应作为磨平/不成立处理，register_findings 记 null 或换区域，不要重复量测。"),
    }


def query_visibility(survey, args):
    region = survey.region(args["region_id"])
    refs = [
        view for view in survey.state["views"].values()
        if view["panel"] == region["panel"] and view.get("delivery_status") != "host_geometry_only"
    ][-6:]
    if not refs:
        refs = [_region_view(survey, region["id"], ("neutral",), 256)]
    result = nominate(survey.engine, region["panel"], region["rect"], refs, args.get("top_k", 3))
    return {
        "region_id": region["id"], "mesh_sha256": survey.mesh.hash, "unit": survey.mesh.unit,
        "candidates": result["candidates"], "preview_strategy": result["preview_strategy"],
        "readout": "候选视角按几何新颖度排序，不构成语义证据。",
        "validity": "geometry_only_preview",
    }


def compare_regions(survey, args):
    a = survey.region(args["region_id_a"])
    b = survey.region(args["region_id_b"])
    if a["panel"] != b["panel"]:
        return {"same_panel": False, "visual_similarity": None, "face_overlap": 0.0,
                "validity": "different_panels"}
    va = _region_view(survey, a["id"], ("rubbing",), 512)
    vb = _region_view(survey, b["id"], ("rubbing",), 512)
    ia = np.asarray(Image.open(survey.out / va["images"]["rubbing"]).convert("L"), dtype=float)
    ib = np.asarray(Image.open(survey.out / vb["images"]["rubbing"]).convert("L"), dtype=float)
    ia = np.asarray(Image.fromarray(ia.astype(np.uint8)).resize((256, 256)), dtype=float).ravel()
    ib = np.asarray(Image.fromarray(ib.astype(np.uint8)).resize((256, 256)), dtype=float).ravel()
    similarity = float(np.corrcoef(ia, ib)[0, 1]) if np.std(ia) and np.std(ib) else 0.0
    fa = set(_region_faces(survey, a["id"])[0].tolist())
    fb = set(_region_faces(survey, b["id"])[0].tolist())
    overlap = len(fa & fb) / max(len(fa | fb), 1)
    return {
        "region_id_a": a["id"], "region_id_b": b["id"], "same_panel": True,
        "visual_similarity": similarity, "face_overlap": overlap,
        "view_id_a": va["id"], "view_id_b": vb["id"], "unit": survey.mesh.unit,
        "validity": "measured_render_and_native_faces",
    }


def propose_hypothesis(survey, args):
    ident = f"hyp_{len(survey.state.get('hypotheses', {})) + 1:04}"
    row = {
        "id": ident, "region_id": args["region_id"], "candidate_texts": args["candidate_texts"],
        "question": args["question"], "status": "open", "created_step": survey.state["steps"] + 1,
    }
    survey.state.setdefault("hypotheses", {})[ident] = row
    return {"hypothesis_id": ident, **row}


def verify_hypothesis(survey, args):
    gid = args.get("glyph_id")
    if gid is None:
        hid = args.get("hypothesis_id")
        hyp = survey.state.get("hypotheses", {}).get(hid)
        if hyp is None:
            raise ValueError(f"UNKNOWN_HYPOTHESIS: {hid}; use an id returned by propose_hypothesis")
        gid = next((row["id"] for row in survey.state["glyphs"].values()
                    if row["region_id"] == hyp["region_id"] and row["observed_text"] is None), None)
        if gid is None:
            raise ValueError(f"HYPOTHESIS_HAS_NO_GLYPH: region {hyp['region_id']} has no unread glyph slot")
    if gid not in survey.state["glyphs"]:
        if gid in survey.state.get("hypotheses", {}):
            raise ValueError(f"UNKNOWN_GLYPH: {gid} is a hypothesis id; pass it as hypothesis_id instead")
        raise ValueError(f"UNKNOWN_GLYPH: {gid}; use an id from scene_memory.glyphs")
    glyph = survey.state["glyphs"][gid]
    source_ids = args.get("source_ids", [])
    missing = [sid for sid in source_ids if sid not in survey.state["docs"]]
    if missing:
        raise ValueError(f"UNRETURNED_SOURCE: {missing}; only ids returned by search_text may be cited")
    view = survey.view(args["view_id"])
    if not view["aligned"] or view["panel"] != glyph["panel"]:
        return {"status": "unverified", "reason": "aligned same-panel view required"}
    box = crop_pixels(survey.mesh, view, glyph["canonical_rect"])
    x0, y0, x1, y1 = box
    if min(x1 - x0, y1 - y0) < 16:
        return {"status": "unverified", "reason": "slot_under_resolved"}
    with np.load(survey.out / view["raw"], allow_pickle=False) as data:
        z = data["z"][y0:y1, x0:x1]
    if survey.mesh.unit not in {"mm", "m"}:
        return {"status": "unverified", "reason": "units_not_declared"}
    to_mm = 1000.0 if survey.mesh.unit == "m" else 1.0
    relief = np.maximum(0.0, local_relief(z * to_mm, surface_base(z * to_mm)))
    font_path = getattr(survey, "active_font", None)
    if font_path is None or not Path(font_path).is_file():
        return {"status": "unverified", "reason": "cjk_font_unavailable"}
    mask_image = Image.new("L", (x1 - x0, y1 - y0), 0)
    font = ImageFont.truetype(str(font_path), size=max(12, int(min(mask_image.size) * 0.82)))
    draw = ImageDraw.Draw(mask_image)
    bbox = draw.textbbox((0, 0), args["candidate_text"], font=font)
    draw.text(((mask_image.width - bbox[2] + bbox[0]) / 2, (mask_image.height - bbox[3] + bbox[1]) / 2),
              args["candidate_text"], font=font, fill=255)
    mask = np.asarray(mask_image) > 32
    result = verify_candidate_glyph(relief, np.isfinite(z), mask, stroke_threshold=None,
                                    positive_depth=True, registration_radius=2, scales=(0.9, 1.0, 1.1), tolerance_px=2)
    record = {
        "id": f"verify_{len(survey.state.get('verifications', {})) + 1:04}",
        "glyph_id": glyph["id"], "candidate_text": args["candidate_text"], "view_id": view["id"],
        "source_ids": source_ids,
        "source_titles": [survey.state["docs"][sid].get("title") or survey.state["docs"][sid]["edition"]
                          for sid in source_ids],
        "template_source": "host_rendered_candidate_not_ground_truth", "metrics": result,
        "observed_text_unchanged": glyph["observed_text"], "repair_authorized": False,
    }
    survey.state.setdefault("verifications", {})[record["id"]] = record
    return {**record, "status": "host_scored_diagnostic"}


def execute_plan(survey, args):
    handlers = {
        "query_region": query_region, "query_surface": query_surface, "query_topology": query_topology,
        "measure_relief": measure_relief, "query_visibility": query_visibility, "compare_regions": compare_regions,
    }
    results = []
    for item in args["items"]:
        tool = item["tool"]
        if tool in handlers:
            result = handlers[tool](survey, item["args"])
        elif tool == "profile":
            result = survey.dispatch("profile", item["args"])
        elif tool == "compare":
            result = survey.dispatch("compare", item["args"])
        elif tool == "suggest_views":
            result = survey.dispatch("suggest_views", item["args"])
        else:
            raise ValueError("Unsupported plan tool")
        results.append({"tool": tool, "args": item["args"], "result": result})
    return {"plan_results": results, "validity": "deterministic_read_only_plan"}


def dispatch(survey, tool, args):
    handlers = {
        "query_region": query_region, "query_surface": query_surface, "query_topology": query_topology,
        "measure_relief": measure_relief, "query_visibility": query_visibility, "compare_regions": compare_regions,
        "propose_hypothesis": propose_hypothesis, "verify_hypothesis": verify_hypothesis,
        "execute_plan": execute_plan,
    }
    if tool == "trace_stroke":
        return survey.dispatch("trace_groove", args)
    return handlers[tool](survey, args)
