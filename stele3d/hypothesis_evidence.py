"""Evidence gate between untrusted proposal actions and diagnostic relief scores."""
from hashlib import sha256
from io import BytesIO
import json
import numpy as np

from .engine import inside
from .geometry import Camera, local_relief, local_relief_window_px, sha_file, surface_base
from .hypothesis_verify import MIN_CARVED_PIXELS, verify_candidate_glyph


class ReliefTemplates:
    """Host-only aligned template registry for controlled evaluation.

    Each row binds mesh/view/slot digests, candidate, pixel crop, reference
    and explicit threshold in mm. Use view_evidence_id for a pre-registered
    receipt reusable across different turn IDs, or view_id for legacy replays. Masks are snapshotted, never read from
    model input or derived from the relief being scored.
    """

    def __init__(self, rows=()):
        self._rows = {}
        self.receipts = []
        thresholds = {}
        for entry in rows:
            row = dict(entry)
            selector = row.get("view_evidence_id")
            if selector is not None:
                if ("view_id" in row or not isinstance(selector, str) or
                        len(selector) != 64 or any(c not in "0123456789abcdef" for c in selector)):
                    raise ValueError("INVALID_RELIEF_TEMPLATE_SELECTOR")
                key = (row["glyph_id"], "receipt", selector, row["candidate_text"])
            else:
                key = (row["glyph_id"], "view", row["view_id"], row["candidate_text"])
            mask = np.asarray(row.pop("mask"))
            box = row["crop_xyxy"]
            if (key in self._rows or len(box) != 4 or
                    any(type(i) is not int for i in box) or
                    mask.shape != (box[3]-box[1], box[2]-box[0]) or
                    mask.ndim != 2 or mask.dtype != bool or not mask.any() or mask.all() or
                    not 0 < float(row["threshold_mm"]) <= 100 or
                    not isinstance(row["reference"], str) or not row["reference"].strip()):
                raise ValueError("INVALID_RELIEF_TEMPLATE")
            row = {**row, "crop_xyxy": list(box), "threshold_mm": float(row["threshold_mm"]),
                   "template_sha256": sha256(mask.tobytes()).hexdigest()}
            # All candidate/view rows for one glyph in a replay hold the
            # physical threshold fixed. Sensitivity sweeps are new runs.
            scope = (row["mesh_sha256"], row["glyph_id"])
            floor = thresholds.setdefault(scope, row["threshold_mm"])
            if floor != row["threshold_mm"]:
                raise ValueError("INCONSISTENT_GLYPH_THRESHOLD")
            self._rows[key] = row, mask.copy()
            self.receipts.append(row)

    def for_view(self, glyph_id, view, candidate):
        # Runtime IDs are still used for delivery and audit, not for the
        # identity of prospectively bound full-slot relief in a replay.
        identity = relief_evidence_id(view)
        return (self._rows.get((glyph_id, "receipt", identity, candidate)) or
                self._rows.get((glyph_id, "view", view["id"], candidate)))


def camera_digest(view):
    return sha256(json.dumps(view["camera"],sort_keys=True,separators=(",", ":")).encode()).hexdigest()


def relief_evidence_id(view):
    """Exact relief receipt; excludes turn ID, file paths and other modes."""
    fields = {"schema": "aligned-relief-receipt-v1", "mesh": view["mesh_sha256"],
              "camera": camera_digest(view), "panel": view["panel"],
              "rect": view["canonical_rect"], "aligned": view["aligned"],
              "raw": view["raw_sha256"], "relief": view["image_sha256"]["relief_local"]}
    return sha256(json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def crop_pixels(mesh, view, rect):
    cam = Camera(**view["camera"])
    corners = np.array([[rect[0],rect[3],0.], [rect[2],rect[1],0.]])
    p = cam.project(corners @ mesh.frames[cam.panel])[:, :2]
    return np.clip(np.ceil(p.ravel()*[cam.width,cam.height,cam.width,cam.height]-.5).astype(int),
                   0,[cam.width,cam.height]*2).tolist()


def read_bound(path, digest, keys):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("HYPOTHESIS_EVIDENCE_DIGEST_MISMATCH")
    with np.load(BytesIO(data), allow_pickle=False) as arrays:
        return [arrays[k] for k in keys]


def score_evidence(survey, glyph, view, candidate):
    state = survey.state
    mesh = survey.mesh
    rect = glyph["canonical_rect"]
    def hold(reason):
        return {"status": "unverified", "reason": reason}

    if (glyph.get("layout_span") or not view["aligned"] or
            view["panel"] != glyph["panel"] or not inside(rect, view["canonical_rect"])):
        return hold("view_does_not_cover_aligned_slot")
    if ("relief_local" not in state["seen_modes"].get(view["id"], []) or
            "relief_local" not in view["images"]):
        return hold("relief_not_delivered")
    if sha_file(survey.out/view["images"]["relief_local"]) != view["image_sha256"]["relief_local"]:
        raise ValueError("HYPOTHESIS_EVIDENCE_DIGEST_MISMATCH")
    if view["mesh_sha256"] != mesh.hash:
        raise ValueError("HYPOTHESIS_MESH_MISMATCH")
    box = crop_pixels(mesh,view,rect)
    x0,y0,x1,y1 = box
    if min(x1-x0,y1-y0) < 16 or max(x1-x0,y1-y0) > 512:
        return hold("slot_outside_supported_raster_size")
    z,faces = read_bound(survey.out/view["raw"],view["raw_sha256"],("z","face_id"))
    sl = np.s_[y0:y1,x0:x1]
    z,faces = z[sl],faces[sl]
    if np.any(mesh.synthetic_hit_mask(faces)):
        return hold("publisher_synthetic_in_slot")
    if not ((faces>=0) & np.isfinite(z)).all():
        return hold("incomplete_slot_observation")
    survey.assert_independent(view,sl)
    (ids,) = read_bound(survey.out/glyph["face_mask"],glyph["face_mask_sha256"],("unique_face_id",))
    face_overlap = float(np.isin(faces,ids).mean())
    if face_overlap < .90:
        return hold("native_faces_do_not_match_slot")
    if mesh.unit not in {"mm","m"}:
        return hold("slot_units_not_declared")
    approved = survey.hypothesis_templates.for_view(glyph["id"],view,candidate)
    if approved is None:
        return hold("no_host_bound_template")
    template,mask = approved
    if (template["mesh_sha256"] != mesh.hash or template["view_raw_sha256"] != view["raw_sha256"] or
            template["glyph_faces_sha256"] != glyph["face_mask_sha256"] or template["crop_xyxy"] != box or
            template["camera_sha256"] != camera_digest(view)):
        return hold("template_evidence_binding_mismatch")

    # A new fit on just the eligible native crop avoids tagged faces or
    # missing depths outside the crop influencing a fit made for display.
    to_mm = 1000. if mesh.unit == "m" else 1.
    z_mm = z*to_mm
    pitch_mm = [float(p)*to_mm for p in Camera(**view["camera"]).pitch]
    cell_mm2 = pitch_mm[0]*pitch_mm[1]
    window_px = local_relief_window_px(z.shape)
    relief = np.maximum(0.,local_relief(z_mm,surface_base(z_mm)))
    registration_px = tolerance_px = 1
    result = verify_candidate_glyph(relief,np.ones_like(mask),mask,
        abraded_mask=np.zeros_like(mask), stroke_threshold=template["threshold_mm"],
        positive_depth=True,registration_radius=registration_px,scales=(1.,),tolerance_px=tolerance_px)
    return {"status":"host_scored_diagnostic","diagnostic_metrics":result,
            "evidence":{"view_evidence_id":relief_evidence_id(view),"mesh_sha256":mesh.hash,"view_raw_sha256":view["raw_sha256"],
                        "glyph_faces_sha256":glyph["face_mask_sha256"],"crop_xyxy":box,
                        "view_camera_sha256":camera_digest(view),
                        "delivered_relief_sha256":view["image_sha256"]["relief_local"],
                        "source_mesh_hit_samples":int(faces.size),"native_face_overlap_fraction":face_overlap,
                        "source_face_provenance":mesh.face_provenance["status"],
                        "unique_source_faces_in_slot":int(np.unique(faces).size),
                        "legacy_sampling":{"pitch_mm":pitch_mm,
                            "closing_window_px":window_px,
                            "closing_footprint_mm":[window_px*p for p in pitch_mm],
                            "registration_max_mm_per_axis":[registration_px*p for p in pitch_mm],
                            "match_tolerance_mm_per_axis":[tolerance_px*p for p in pitch_mm],
                            "minimum_sampled_carved_mm2":MIN_CARVED_PIXELS*cell_mm2,
                            "retained_sampled_carved_mm2":result["observable_carved_pixels"]*cell_mm2,
                            "depitted_sampled_mm2":result["depitted_pixels"]*cell_mm2},
                        "template_sha256":template["template_sha256"],"template_reference":template["reference"],
                        "threshold_mm":template["threshold_mm"],"threshold_unit":"mm",
                        "calibrated_physical_damage":False}}


def public_glyph(glyph):
    """Old self-reported verification is audit history, not proof."""
    if "verified_hypotheses" not in glyph:
        return glyph
    row = dict(glyph)
    history = row.pop("verified_hypotheses")
    row["legacy_unverified_hypotheses"] = [
        {"status":"unverified","model_claim":claim,"reason":"legacy_no_host_evidence"}
        for claim in history]
    return row
