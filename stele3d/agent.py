"""Bounded single-agent session. SQLite is the source of truth for recovery."""
import copy,json,sqlite3,time,math,re
from datetime import datetime,timezone
from urllib.error import HTTPError
from collections import Counter
from pathlib import Path
import numpy as np
from .engine import Engine,inside,intersect
from .geometry import sha_file,pixel_slice,Camera
from .policy import validate,DAMAGE
from .retrieval import compact
from .groove import trace_groove
from .hypothesis_evidence import ReliefTemplates, score_evidence
from .active_view import nominate, GEOMETRIC_MODES
from . import director, surface_identity
from dataclasses import asdict
from PIL import Image, ImageDraw
from .proposals import grid_gaps, narrow_grooves

ARMS={"B0","B1","B2","B3","B4","B5","B6","B7","B8","B9"}


class Ledger:
    def __init__(self,out,contract):
        self.out=Path(out)
        self.out.mkdir(exist_ok=True,parents=True)
        self.lock=sqlite3.connect(self.out/"writer.sqlite",timeout=.1)
        try: self.lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as e: raise ValueError("Run directory already has an active writer") from e
        self.db=sqlite3.connect(self.out/"ledger.sqlite")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, body TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS actions (step INTEGER PRIMARY KEY, body TEXT NOT NULL)")
        row=self.db.execute("SELECT body FROM state WHERE id=1").fetchone()
        if row:
            self.state=json.loads(row[0])
            if self.state["contract"]!=contract:
                raise ValueError("Run contract changed; use a fresh --out or restore original settings.")
        else:
            self.state={"contract":contract,"regions":{},"views":{},"glyphs":{},"profiles":{},"grooves":{},"docs":{},
                "layout":{},"damage":{},"reviews":{},"requests":[],"steps":0,"pixels_sent":0,"images_sent":0,"usage":{},
                "elapsed":0.,"seen_views":[],"seen_modes":{},"last_seen_step":{},"status":"running","last":None,"overview":[],"atlas":{},"stalls":0}
        self.db.commit()

    def commit(self,event=None):
        with self.db:
            if event: self.db.execute("INSERT INTO actions VALUES (?,?)",(event["step"],json.dumps(event,ensure_ascii=False)))
            self.db.execute("INSERT OR REPLACE INTO state VALUES (1,?)",(json.dumps(self.state,ensure_ascii=False,allow_nan=False),))

    def trace(self):
        return [json.loads(v) for v, in self.db.execute("SELECT body FROM actions ORDER BY step")]


def rect_iou(a,b):
    i=intersect(a,b); area=lambda q:max(0,q[2]-q[0])*max(0,q[3]-q[1])
    return area(i)/max(area(a)+area(b)-area(i),1e-15)


class Survey:
    def __init__(self,mesh,out,adapter,settings,corpus=None,oracle=None,*,hypothesis_templates=()):
        self.mesh=mesh; self.engine=Engine(mesh,out); self.out=Path(out)
        self.adapter=adapter; self.settings=settings; self.corpus=corpus
        self.arm=settings["arm"]; self.oracle=oracle
        self.hypothesis_templates=ReliefTemplates(hypothesis_templates)
        if self.hypothesis_templates.receipts:
            settings={**settings,"relief_template_receipts":self.hypothesis_templates.receipts}
        self.ledger=Ledger(out,{"mesh_sha256":mesh.hash,"mesh_dependencies":mesh.dependencies,"unit":mesh.unit,"scale":mesh.scale,**settings})
        self.state=self.ledger.state
        self._surface_check=None

    def boot(self):
        if self.state["overview"]:
            for v in list(self.state["views"].values())+list(self.state["atlas"].values()):
                for f,d in [(v["raw"],v["raw_sha256"])]+[(v["images"][m],h) for m,h in v["image_sha256"].items()]:
                    if not (self.out/f).is_file() or sha_file(self.out/f)!=d:
                        raise ValueError("Resume evidence missing or changed: "+f)
                original=v.get("original_color_display")
                if original and (not (self.out/original["path"]).is_file() or
                                 sha_file(self.out/original["path"])!=original["sha256"]):
                    raise ValueError("Resume original color display missing or changed")
                for mode,info in v.get("unmasked_display",{}).items():
                    if not (self.out/info["path"]).is_file() or sha_file(self.out/info["path"])!=info["sha256"]:
                        raise ValueError("Resume unmasked display missing or changed: "+mode)
            for check in self.state.get("surface_checks",{}).values():
                f=self.out/check["opposite_raw"]
                if not f.is_file() or sha_file(f)!=check["opposite_raw_sha256"]:
                    raise ValueError("Resume opposite-surface proof missing or changed")
            for g in self.state["grooves"].values():
                o=g["overlay"]
                if not (self.out/o["path"]).is_file() or sha_file(self.out/o["path"])!=o["sha256"]:
                    raise ValueError("Resume groove overlay missing or changed")
            return
        s=self.state
        panels=["front"] if self.arm=="B0" else list(self.mesh.bounds)
        for panel in panels:
            name="overview_"+panel
            res=self.settings["overview_resolution"]
            with_texture=(self.settings.get("with_texture",False) if self.settings.get("director")=="bounded"
                          else self.arm in {"B6","B7","B8","B9"})
            modes=("neutral","texture") if with_texture and self.has_texture() else ("neutral",)
            ev=self.engine.render(name,panel,res=res,modes=modes)
            s["views"][name]=ev; s["overview"].append(name)
            cam=Camera(**ev["camera"])
            _, fid, _, _ = self.engine.raw(ev)
            n=1 if self.arm=="B0" else self.settings["tiles"]
            for j in range(n):
                for i in range(n):
                    bb=[round(i*1000/n),round(j*1000/n),round((i+1)*1000/n),round((j+1)*1000/n)]
                    sl,_=pixel_slice(cam,bb)
                    if not (fid[sl]>=0).any(): continue
                    x0,y0,x1,y1=[q/1000 for q in bb]
                    frame=self.mesh.frames[panel]
                    lo,hi=cam.unproject([x0,x1],[y1,y0],[0,0])@frame[:2].T
                    rid=f"{panel}_{j+1}_{i+1}"
                    s["regions"][rid]={"id":rid,"panel":panel,"rect":[*lo.tolist(),*hi.tolist()],
                                    "status":"unseen","required":True,"view_id":None}
            if self.arm=="B3" and ev["hit_fraction"]>0:
                s["atlas"][panel]=self.engine.render("atlas_"+panel,panel,res=self.settings["atlas_resolution"],
                                               modes=("neutral","rubbing"))
        if self.arm=="B8":
            if not self.oracle: raise ValueError("B8 requires explicit --oracle-gt (ROI only)")
            delta=self.mesh.center[:2]*self.mesh.scale
            for reg in self.oracle:
                r=np.asarray(reg["world_rect"])*self.mesh.scale-np.tile(delta,2)
                rid=f"oracle_{len(s['regions'])+1}"
                s["regions"][rid]={"id":rid,"panel":reg["panel"],"rect":r.tolist(),"status":"unseen",
                                   "required":True,"view_id":None}
            s["regions"]={k:v for k,v in s["regions"].items() if k.startswith("oracle_")}
        if not s["regions"]: raise ValueError("No area is visible in initial coverage grid")
        if self.settings.get("director")=="bounded" and self.settings.get("surface_dedup",True):
            s["surface_identity"]=surface_identity.classify(self.mesh,self.engine,
                                                              s["views"]["overview_front"],s["views"]["overview_back"])
            owner=s["surface_identity"]["owner_panel"]
            if owner:
                # Treat the outward-wound view as the primary, even if the imported object faces -Z.
                s["regions"]={r["id"]:r for r in sorted(s["regions"].values(),key=lambda r:r["panel"]!=owner)}
        self.ledger.commit()

    def has_texture(self):
        return any(p[-1] is not None for p in self.mesh.parts)

    def surface_masks(self,ev):
        identity=self.state.get("surface_identity",{})
        if ev["panel"]!=identity.get("shadow_panel"):
            return None
        vid=ev["id"]
        records=self.state.setdefault("surface_checks",{})
        if vid in records and self._surface_check and self._surface_check[0]==vid:
            return self._surface_check[1]
        z,f,*_=self.engine.raw(ev)
        if vid in records:
            rec=records[vid]
            path=self.out/rec["opposite_raw"]
            if sha_file(path)!=rec["opposite_raw_sha256"]:
                raise ValueError("Opposite-surface proof hash mismatch")
            with np.load(path,allow_pickle=False) as data:
                oz,of=data["z"],data["face_id"]
        else:
            camera=surface_identity.opposite_camera(Camera(**ev["camera"]))
            oz,of,ob=self.mesh.raster(camera)
            path=self.out/f"evidence/{vid}_opposite_probe.npz"
            np.savez_compressed(path,z=oz,face_id=of,barycentric_12=ob)
            records[vid]={"source_view_id":vid,"source_raw_sha256":ev["raw_sha256"],
                          "opposite_raw":str(path.relative_to(self.out)),"opposite_raw_sha256":sha_file(path),
                          "opposite_camera":asdict(camera),"delivery_status":"host_only",
                          "raster_pixels":camera.height*camera.width}
        masks=surface_identity.evidence(z,f,np.fliplr(oz),np.fliplr(of),self.mesh.span)
        self._surface_check=(vid,masks)
        return masks

    def screen_reverse_display(self,ev,masks=None):
        """Suppress already observed front-surface pixels in model images, not in ray evidence."""
        if "unmasked_display" in ev: return
        masks=self.surface_masks(ev) if masks is None else masks
        if masks is None: return
        excluded=masks["source"]|masks["coincident_ambiguous"]
        if not excluded.any(): return
        source={}
        for mode,filename in ev["images"].items():
            source[mode]={"path":filename,"sha256":ev["image_sha256"][mode]}
            with Image.open(self.out/filename) as im:
                rgb=np.array(im.convert("RGB"))
            rgb[excluded]=(111,118,132)  # slate mask is not the validity map's no-ray class
            dest=f"evidence/{ev['id']}_{mode}_screened.png"
            Image.fromarray(rgb).save(self.out/dest)
            ev["images"][mode]=dest
            ev["image_sha256"][mode]=sha_file(self.out/dest)
        ev["unmasked_display"]=source
        ev["opposite_excluded_pixels"]=int(excluded.sum())
        ev["display_legend"]["opposite_screen"]="slate pixels are coincident with opposite rays, not missing surface"

    def finish_prime(self,region,ev,result):
        d=director.init(self.state)
        rid=region["id"]; vid=ev["id"]
        d["primed"][rid]=vid
        masks=self.surface_masks(ev)
        if masks is not None:
            cam=Camera(**ev["camera"]); frame=self.mesh.frames[cam.panel]
            uv=np.asarray(region["rect"]).reshape(2,2)@frame[:2]
            lo,hi=cam.project(uv)[:,:2].min(0),cam.project(uv)[:,:2].max(0)
            xx=(np.arange(cam.width)+.5)/cam.width; yy=(np.arange(cam.height)+.5)/cam.height
            core=((yy>=lo[1])&(yy<=hi[1]))[:,None]&((xx>=lo[0])&(xx<=hi[0]))[None,:]
            c=surface_identity.counts(masks,core)
            region["opposite_support"]=c
            result["opposite_support"]=c
            if surface_identity.alias_only(c):
                region.update(status="surface_alias",view_id=vid)
                result.update(status="surface_alias",owner_panel=self.state["surface_identity"]["owner_panel"])
            else:
                self.screen_reverse_display(ev,masks)
                result["opposite_excluded_pixels"]=ev.get("opposite_excluded_pixels",0)
        return result

    def assert_independent(self,ev,selection):
        masks=self.surface_masks(ev)
        if masks is None: return
        c=surface_identity.counts(masks,selection)
        if not surface_identity.permits_claim(c):
            raise ValueError("OPPOSITE_SURFACE_ALIAS: refine the box onto the distinct measured reverse surface, or mark unresolved")

    def pending(self):
        return [r for r in self.state["regions"].values() if r["required"] and r["status"]=="unseen"]

    def view(self,ident):
        try: return self.state["views"][ident]
        except KeyError as e: raise ValueError("UNKNOWN_VIEW") from e

    def region(self,ident):
        try: return self.state["regions"][ident]
        except KeyError as e: raise ValueError("UNKNOWN_REGION") from e

    def observe(self,a):
        mode=a.get("modes",["neutral"])
        region=a.get("region_id")
        view=a.get("view_id")
        padding=a.get("padding",0.)
        if region is not None:
            reg=self.region(region)
            panel,rect=reg["panel"],reg["rect"]
            d=(np.array(rect[2:])-rect[:2])*padding
            rect=intersect(np.array(rect)+np.r_[-d,d],self.mesh.bounds[panel])
        else:
            ev=self.view(view); panel=ev["panel"]
            rect,*_=self.engine.locate(ev,a["bbox_1000"],padding)
        yaw,pitch=a.get("yaw_deg",0),a.get("pitch_deg",0)
        az,el=a.get("azimuth_deg",40),a.get("elevation_deg",22)
        res=a.get("resolution",512)
        if self.arm in {"B1","B4"} and (mode!=["neutral"] or yaw or pitch):
            raise ValueError("Arm permits frontal neutral only")
        if self.arm=="B3" and (set(mode)-{"neutral","rubbing"} or yaw or pitch):
            raise ValueError("Arm permits only neutral/rubbing crops from fixed atlas")
        if self.arm=="B5" and set(mode)-{"neutral","raking_light"}:
            raise ValueError("Arm permits only neutral/relighting")
        key=[panel,[round(float(x),7) for x in rect],res if self.arm!="B3" else None,sorted(mode),
             yaw,pitch,az if "raking_light" in mode else None,el if "raking_light" in mode else None]
        if key in self.state["requests"]: raise ValueError("DUPLICATE_REQUEST")
        ident=f"v{self.state['steps']+1:04}"
        meta=self.engine.render(ident,panel,rect,res,mode,yaw,pitch,az,el,parent=view,
                                static_atlas=self.state["atlas"].get(panel) if self.arm=="B3" else None)
        if meta["hit_fraction"]<=0: raise ValueError("EMPTY_HIT")
        if region is None:
            region=f"region_{ident}"
            self.state["regions"][region]={"id":region,"panel":panel,"rect":rect,"status":"unseen",
                                           "required":False,"view_id":ident}
        meta["region_id"]=region
        self.state["views"][ident]=meta
        self.state["requests"].append(key)
        return {"view_id":ident,"region_id":region,"hit_fraction":meta["hit_fraction"],
                "pixel_pitch":meta["pixel_pitch"],"unit":self.mesh.unit,
                **({"publisher_synthetic_hit_samples":meta["publisher_synthetic_hit_samples"]}
                   if "publisher_synthetic_hit_samples" in meta else {})}

    def register(self,a):
        s=self.state; reg=self.region(a["region_id"]); ev=self.view(a["view_id"])
        if not ev["aligned"] or ev["panel"]!=reg["panel"] or not inside(reg["rect"],ev["canonical_rect"]):
            raise ValueError("Coverage requires a frontal view containing the entire named region")
        cam=Camera(**ev["camera"])
        r=reg["rect"]; er=ev["canonical_rect"]; w,h=np.subtract(er[2:],er[:2])
        x0=(r[0]-er[0])/w; x1=(r[2]-er[0])/w
        y0=(er[3]-r[3])/h; y1=(er[3]-r[1])/h
        y,x=np.indices((cam.height,cam.width))
        area=((x+.5)/cam.width>=x0)&((x+.5)/cam.width<=x1)&((y+.5)/cam.height>=y0)&((y+.5)/cam.height<=y1)
        f=self.engine.raw(ev)[1]
        if not ((f>=0)&area).any():
            raise ValueError("No measured surface inside the named region")
        local_length=max((x1-x0)*cam.width,(y1-y0)*cam.height)
        if self.arm!="B0" and local_length+1e-6<self.settings["min_resolution"]:
            raise ValueError("Region under-resolved; request a closer frontal image")
        status=a["status"]
        direction=a.get("direction","unknown")
        if direction!="unknown":
            s["layout"][reg["panel"]]=direction
        ids=[]
        new_glyphs=[]
        for g in a.get("glyphs",[]):
            gev=self.view(g["glyph_view_id"]) if g.get("glyph_view_id") else ev
            if gev["panel"]!=ev["panel"] or (gev is not ev and not GEOMETRIC_MODES.intersection(s["seen_modes"].get(gev["id"],[]))):
                raise ValueError("Glyph view must be a delivered geometric observation of the same panel")
            rect,faces,bary,box3d=self.engine.locate(gev,g["bbox_1000"])
            if not inside(rect,reg["rect"]) or rect_iou(rect,reg["rect"])<=0:
                raise ValueError("Glyph must be contained in surveyed region")
            tx=g.get("observed_text")
            self.assert_independent(gev,pixel_slice(Camera(**gev["camera"]),g["bbox_1000"])[0])
            if tx and not len(faces): raise ValueError("Observed glyph needs a direct surface hit")
            if tx and not re.fullmatch(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]",tx):
                raise ValueError("Expected one CJK ideograph")
            candidates=g.get("candidates",[])
            aids=self.support_views(gev,rect,g.get("support_view_ids",[]))
            if any(x not in s["docs"] for c in candidates for x in c.get("source_ids",[])):
                raise ValueError("Unreturned source ID")
            if g.get("glyph_id"):
                gid=g["glyph_id"]; old=s["glyphs"].get(gid)
                if not old or old["panel"]!=reg["panel"] or rect_iou(rect,old["canonical_rect"])<.25:
                    raise ValueError("Unknown or spatially mismatched glyph update; glyph_id is host-assigned — "
                                     "omit glyph_id when registering a new glyph")
            else:
                dup=[k for k,v in s["glyphs"].items() if v["panel"]==reg["panel"] and rect_iou(rect,v["canonical_rect"])>.65]
                if dup: raise ValueError("Overlapping glyph; update existing glyph_id "+dup[0])
                gid=f"g_{len(s['glyphs'])+len(new_glyphs)+1:05}"
            if gid in ids or any(rect_iou(rect,o["canonical_rect"])>.65 for o,p,b in new_glyphs):
                raise ValueError("Overlapping or repeated glyph in batch")
            # File names are host-generated, not an output path controlled by the model.
            face_path=f"evidence/{gid}_v{self.state['steps']+1:04}_faces.npz"
            minxy=np.asarray(rect[:2]); maxxy=np.asarray(rect[2:])
            poly=[minxy.tolist(),[maxxy[0],minxy[1]],maxxy.tolist(),[minxy[0],maxxy[1]]]
            row={"id":gid,"glyph_id":gid,"panel":reg["panel"],"region_id":reg["id"],"canonical_rect":rect,
                 "panel_polygon":poly,"xyz_hit_bounds":box3d,"bbox_1000":g["bbox_1000"],
                 "observed_text":tx,"confidence_class":g.get("confidence_class","unknown"),
                 "inferred_candidates":candidates,"uncertainty_reason":g.get("uncertainty_reason"),"damage_status":g.get("damage_status","unknown"),
                 "evidence_ids":list(dict.fromkeys([gev["id"]]+aids)),"coverage_view_id":ev["id"],"order_hint":g.get("order_hint"),"face_mask":face_path,
                 "restoration_target":{"text_candidates":list(dict.fromkeys(([tx] if tx else [])+[c["text"] for c in candidates])),
                                       "needs_verification":True,"not_a_modification_mask":True}}
            new_glyphs.append((row,faces,bary)); ids.append(gid)
        for row,faces,bary in new_glyphs:
            unique,counts=np.unique(faces,return_counts=True)
            np.savez_compressed(self.out/row["face_mask"],face_id=faces,barycentric_12=bary,
                               unique_face_id=unique,hit_count=counts)
            row["face_mask_sha256"]=sha_file(self.out/row["face_mask"])
            s["glyphs"][row["id"]]=row
        reg.update(status=status,view_id=ev["id"])
        return {"region_id":reg["id"],"status":status,"glyphs":ids,"classified_not_necessarily_legible":True}

    def support_views(self,reference,rect,view_ids):
        ids=list(dict.fromkeys(view_ids))
        for vid in ids:
            v=self.view(vid)
            if vid not in self.state["seen_views"] or v["panel"]!=reference["panel"] or rect_iou(rect,v["canonical_rect"])<=0:
                raise ValueError("Supporting view not delivered or doesn't visit the same panel area")
        return ids

    def register_damage(self,a):
        s=self.state
        ev=self.view(a["view_id"])
        if ev["id"] not in s["seen_views"]:
            raise ValueError("Primary damage view was not delivered")
        geometric=GEOMETRIC_MODES
        if not geometric.intersection(s["seen_modes"].get(ev["id"],[])):
            raise ValueError("Texture alone does not establish three-dimensional damage")
        staged=[]
        for item in a["items"]:
            geom,faces,bary=self.engine.damage_geometry(ev,item["polygon_1000"])
            typ=item["damage_status"]
            if ev["panel"]==s.get("surface_identity",{}).get("shadow_panel"):
                if typ=="missing_surface":
                    raise ValueError("OPPOSITE_SURFACE_ALIAS: no independent void verdict on an alias-screened mixed surface")
                cam=Camera(**ev["camera"])
                xy=np.asarray(item["polygon_1000"],float)*[cam.width/1000.,cam.height/1000.]-.5
                bitmap=Image.new("L",(cam.width,cam.height))
                ImageDraw.Draw(bitmap).polygon([tuple(p) for p in xy],fill=1)
                self.assert_independent(ev,np.asarray(bitmap,dtype=bool))
            if typ=="missing_surface":
                if "validity" not in s["seen_modes"].get(ev["id"],[]):
                    raise ValueError("Missing surface requires the validity map as primary evidence")
                if geom["enclosed_miss_count"]<max(3,geom["pixel_count"]*.08):
                    raise ValueError("No enclosed absent-surface support inside this polygon")
            elif not len(faces):
                raise ValueError("Damage candidate needs a measured hit except for missing surface")
            supports=self.support_views(ev,geom["canonical_rect"],item.get("support_view_ids",[]))
            profile_ids=list(dict.fromkeys(item.get("support_profile_ids",[])))
            for pid in profile_ids:
                p=s["profiles"].get(pid)
                if not p or self.view(p["view_id"])["panel"]!=ev["panel"] or p.get("panel_rect") is None or rect_iou(geom["canonical_rect"],p["panel_rect"])<=0:
                    raise ValueError("Unknown or spatially mismatched supporting profile")
            gid=item.get("groove_id")
            if gid:
                g=s["grooves"].get(gid)
                if not g or g["view_id"]!=ev["id"] or g["suggested_polygon_1000"]!=item["polygon_1000"]:
                    raise ValueError("Unknown groove or edited polygon; don't link edits to exact groove output")
            ident=item.get("damage_id")
            if ident:
                prev=s["damage"].get(ident)
                if not prev or prev["panel"]!=ev["panel"] or rect_iou(prev["canonical_rect"],geom["canonical_rect"])<.15:
                    raise ValueError("Unknown or mismatched damage update")
            else:
                dups=[d["id"] for d in s["damage"].values() if d["panel"]==ev["panel"] and
                       d["damage_status"]==typ and rect_iou(d["canonical_rect"],geom["canonical_rect"])>.60]
                if dups: raise ValueError("Duplicate damage; use damage_id "+dups[0])
                ident=f"d_{len(s['damage'])+len(staged)+1:04}"
            if ident in [d["id"] for d,*_ in staged]:
                raise ValueError("Duplicate damage ID in batch")
            mask=f"evidence/{ident}_at{self.state['steps']+1:04}_faces.npz"
            row={"id":ident,"panel":ev["panel"],"damage_status":typ,"evidence_ids":list(dict.fromkeys([ev["id"]]+supports)),
                 "geometry_status":"enclosed_absent_surface_in_view" if typ=="missing_surface" else "candidate_not_causal_diagnosis",
                 "face_mask":mask,"polygon_1000":item["polygon_1000"],"note":item.get("note",""),"support_profile_ids":profile_ids,"groove_id":gid,**geom}
            staged.append((row,faces,bary))
        for row,faces,bary in staged:
            unique,n=np.unique(faces,return_counts=True)
            np.savez_compressed(self.out/row["face_mask"],face_id=faces,barycentric_12=bary,unique_face_id=unique,hit_count=n)
            row["face_mask_sha256"]=sha_file(self.out/row["face_mask"])
            s["damage"][row["id"]]=row
        return {"damage_ids":[r["id"] for r,*_ in staged],"view_id":ev["id"]}

    def open_review(self,a):
        s=self.state
        ev=self.view(a["view_id"])
        if ev["id"] not in s["seen_views"]: raise ValueError("Review start view was not delivered")
        rect,*_=self.engine.locate(ev,a["bbox_1000"])
        if any(r["status"]=="open" and r["kind"]==a["kind"] and r["panel"]==ev["panel"] and
               rect_iou(r["rect"],rect)>.70 for r in s["reviews"].values()):
            raise ValueError("Similar review already open")
        if sum(r["status"]=="open" for r in s["reviews"].values())>=12:
            raise ValueError("Too many open reviews")
        ident=f"review_{len(s['reviews'])+1:03}"
        # A review is also a queryable region, not a new global coverage tile.
        s["regions"][ident]={"id":ident,"panel":ev["panel"],"rect":rect,"required":False,"status":"unseen","view_id":ev["id"]}
        s["reviews"][ident]={"id":ident,"panel":ev["panel"],"rect":rect,"kind":a["kind"],
                "question":a["question"],"start_view_id":ev["id"],"initial_modes":list(s["seen_modes"][ev["id"]]),
                "opened_step":s["steps"]+1,"status":"open"}
        return {"review_id":ident,"region_id":ident,"panel":ev["panel"],"question":a["question"]}

    def close_review(self,a):
        s=self.state
        row=s["reviews"].get(a["review_id"])
        if not row or row["status"]!="open": raise ValueError("Unknown or closed review")
        ev=self.view(a["view_id"]); start=self.view(row["start_view_id"])
        modes=set(s["seen_modes"].get(ev["id"],[]))
        if (ev["id"]==start["id"] or ev["panel"]!=row["panel"] or not modes or
                s["last_seen_step"].get(ev["id"],0)<=row["opened_step"] or not inside(row["rect"],ev["canonical_rect"])):
            raise ValueError("Review needs a newly delivered view containing the target")
        better=max(ev["pixel_pitch"]) <= .8*max(start["pixel_pitch"])
        changed=set(row["initial_modes"]) != modes and bool(modes- set(row["initial_modes"]))
        angled=not np.allclose(ev["camera"]["normal"],start["camera"]["normal"],atol=.04)
        new_light="raking_light" in modes and ev["light"]!=start["light"]
        if not (better or changed or angled or new_light):
            raise ValueError("Review needs finer sampling, a different mode, angle, or lighting")
        row.update(status=a["decision"],note=a["note"],close_view_id=ev["id"],closed_step=s["steps"]+1)
        return {"review_id":row["id"],"status":row["status"],"view_id":ev["id"]}

    def suggest_views(self,a):
        if self.arm not in {"B5","B6","B7","B8"}:
            raise ValueError("View planning not available in this arm")
        reg=self.region(a["region_id"])
        s=self.state
        refs=[v for vid,v in reversed(s["views"].items())
              if v["panel"]==reg["panel"] and rect_iou(v["canonical_rect"],reg["rect"])>0 and
              GEOMETRIC_MODES.intersection(s["seen_modes"].get(vid,[]))][:6]
        key=["suggest_views",reg["id"],[v["id"] for v in refs]]
        if key in s["requests"]: raise ValueError("DUPLICATE_REQUEST")
        s["requests"].append(key)
        return {**nominate(self.engine,reg["panel"],reg["rect"],refs,a.get("top_k",3)),
                "region_id":reg["id"]}

    def director_host(self,job):
        kind,key=job; s=self.state; d=director.init(s)
        if kind=="prime":
            r=self.region(key)
            with_texture=self.settings.get("with_texture",False) and self.has_texture()
            preferred=self.state.get("surface_identity",{}).get("owner_panel") or "front"
            if r["panel"] in {"front",preferred}:
                args={"region_id":key,"resolution":max(768,self.settings["min_resolution"]),
                      "modes":["relief_local","texture" if with_texture else "rubbing","validity"]}
                answer=self.observe(args)
                return self.finish_prime(r,self.view(answer["view_id"]),answer)
            overview=self.view("overview_"+r["panel"])
            cam=Camera(**overview["camera"])
            # A 6×256 side image can be rejected by a VLM gateway. Widen the real camera
            # window, not the raster pixels, so coordinate/evidence checks still agree.
            region_rect=np.asarray(r["rect"]); spans=region_rect[2:]-region_rect[:2]
            if min(cam.width,cam.height)<32 or min(spans)<max(spans)/8:
                margins=np.maximum(0,max(spans)/6-spans)/2
                rect=(region_rect+np.r_[-margins,margins]).tolist()
                ident=f"v{s['steps']+1:04}"
                ev=self.engine.render(ident,r["panel"],rect,max(384,self.settings["min_resolution"]),("neutral",))
                ev.update(region_id=key,provenance="padded_camera_window")
                s["views"][ident]=ev
                return self.finish_prime(r,ev,{"region_id":key,"view_id":ident,"padded_camera_window":True})
            if (max(cam.width,cam.height)/self.settings["tiles"]>=self.settings["min_resolution"]
                and r["panel"]!=self.state.get("surface_identity",{}).get("shadow_panel")):
                return self.finish_prime(r,overview,{"region_id":key,"view_id":overview["id"],"reused_overview":True})
            answer=self.observe({"region_id":key,"resolution":max(320,self.settings["min_resolution"]),
                                 "modes":["texture" if with_texture else "neutral","relief_local","validity"]})
            return self.finish_prime(r,self.view(answer["view_id"]),answer)
        if kind=="prepare_grid":
            ref=self.view(d["primed"][key])
            glyphs=[g for g in s["glyphs"].values() if g["region_id"]==key]
            direction=s["layout"].get(ref["panel"],"unknown")
            boxes=grid_gaps(glyphs) if direction.startswith(("vertical_","horizontal_")) else []
            jobs=[]
            for g in glyphs:
                span=g.get("layout_bbox_1000",g["bbox_1000"])
                covered=sum(inside(box,span,eps=4) for box in boxes)
                if g["observed_text"] is None and covered>=2:
                    g["layout_span"]=True
            for index,box in enumerate(boxes,1):
                candidate=f"gap{s['steps']+1:04}_{index}"
                rect,*_=self.engine.locate(ref,box)
                ev=self.engine.render(candidate,ref["panel"],rect,420,("relief_local","rubbing","validity"),parent=ref["id"])
                ev["provenance"]="grid_gap_query"
                self.screen_reverse_display(ev)
                s["views"][ev["id"]]=ev
                jobs.append({"id":candidate,"region_id":key,"view_id":ev["id"],"bbox_1000":box,"status":"ready"})
            d["grid"][key]=jobs
            return {"region_id":key,"grid_candidates":[j["id"] for j in jobs]}
        if kind=="prepare_fractures":
            ref=self.view(d["primed"][key])
            glyphs=[g for g in s["glyphs"].values() if g["region_id"]==key]
            mined=narrow_grooves(self.engine,ref,glyphs,limit=min(2,self.settings["max_images_turn"]-2))
            jobs=[]
            for index,g in enumerate(mined,1):
                ident=f"hostgroove{s['steps']+1:04}_{index}"
                g.update(id=ident,view_id=ref["id"],overlay=self.engine.groove_overlay(ref,g["suggested_polygon_1000"],ident))
                s["grooves"][ident]=g
                jobs.append({"id":ident,"status":"ready"})
            d["fractures"][key]=jobs
            return {"region_id":key,"fracture_candidates":[j["id"] for j in jobs]}
        if kind=="prepare_slots":
            glyphs=[{**g,"territory":self.region(key)["rect"]} for g in s["glyphs"].values()
                    if g["region_id"]==key and g["observed_text"] is None and not g.get("layout_span") and g["id"] not in d["slot_jobs"]]
            glyphs=glyphs[:self.settings["slot_limit"]-len(d["slot_jobs"])]
            ref=self.view(d["primed"][key])
            made,processed=director.slot_views(self.engine,ref,glyphs,s["steps"]+1)
            for g in glyphs:
                gid=g["id"]; views=made.get(gid,[])
                variant=self.settings.get("texture_slot_zoom","off")
                if (not views and self.settings.get("with_texture",False)
                    and variant in {"raw","contrast"} and self.has_texture()):
                    zoom=director.texture_slot(self.engine,ref,g,s["steps"]+1,variant)
                    if zoom:
                        views=[zoom]
                        processed+=zoom["camera"]["width"]*zoom["camera"]["height"]
                for v in views:
                    self.screen_reverse_display(v)
                    s["views"][v["id"]]=v
                d["slot_jobs"][gid]={"status":"ready" if views else "no_measured_support","views":[v["id"] for v in views]}
            return {"region_id":key,"slot_views":{g["id"]:d["slot_jobs"][g["id"]]["views"] for g in glyphs},
                    "internal_render_pixels":processed}
        if kind=="finish":
            out=self.dispatch("finish",{"summary":"已处理有界调查队列；未读和未核实项目保留。"},host=True)
            if (d["skipped"] or d["damage_unresolved"] or any(g["status"]=="unresolved" for group in d["grid"].values() for g in group) or
                any(g["observed_text"] is None and not g.get("layout_span") for g in s["glyphs"].values()) or
                any(r["required"] and r["status"]=="unresolved" for r in s["regions"].values())):
                s["status"]="surveyed_with_unresolved"
                out["status"]=s["status"]
            return out
        # Circuit breaker: record the unresolved outcome, never fabricate a successful assessment.
        d["skipped"].append({"phase":kind,"key":key,"reason":"two failed or nonterminal model actions"})
        if kind=="survey": self.region(key).update(status="unresolved",view_id=d["primed"][key])
        if kind=="slot": d["slot_jobs"][key]["status"]="unresolved"
        if kind=="gap":
            gap=next(x for v in d["grid"].values() for x in v if x["id"]==key)
            gap["status"]="unresolved"
        if kind=="fracture":
            for item in d["fractures"][key]:
                if item["status"]=="ready": item["status"]="unresolved"
        if kind=="damage":
            d["damage_done"].append(key)
            d["damage_unresolved"][key]="phase exhausted"
        return {"skipped_phase":kind,"key":key,"status":"unresolved"}

    def directed_dispatch(self,job,tool,args,host):
        kind,key=job
        s=self.state; d=director.init(s)
        if host:
            if tool!="director_host" or (args["kind"],args["key"])!=job: raise ValueError("invalid host phase")
            return self.director_host(job)
        allowed={"survey":{"register_findings"},"slot":{"read_slot"},"gap":{"assess_gap"},"fracture":{"register_damage","skip_damage"},"damage":{"register_damage","trace_groove","skip_damage"}}
        if tool not in allowed.get(kind,[]): raise ValueError("PHASE_ACTION_REQUIRED: "+", ".join(sorted(allowed.get(kind,[]))))
        if kind=="survey":
            if args["region_id"]!=key or args["view_id"]!=d["primed"][key]: raise ValueError("PHASE_REGION_OR_VIEW_MISMATCH")
            if args["status"]=="text" and not args.get("glyphs"): raise ValueError("Register localized glyphs or mark unresolved")
            if any("glyph_id" in g or "glyph_view_id" in g for g in args.get("glyphs",[])): raise ValueError("Survey must use the current view")
            return self.dispatch(tool,args,host=False)
        if kind=="gap":
            gap=next(x for v in d["grid"].values() for x in v if x["id"]==key)
            if args["candidate_id"]!=key or args["view_id"]!=gap["view_id"] or gap["view_id"] not in s["seen_views"]:
                raise ValueError("GRID_CANDIDATE_MISMATCH")
            gap["status"]=args["decision"]
            gap["reason"]=args["reason"]
            if args["decision"]=="reject":
                return {"candidate_id":key,"status":"rejected"}
            # Preserve an unconfirmed grid location as a candidate, not a glyph observation.
            if args["observed_text"] is None:
                rid=gap["region_id"]; ref=self.view(d["primed"][rid])
                gate=director.foreground_base(self.engine,ref,[{"bbox_1000":gap["bbox_1000"]}])
                if gate is None:
                    return {"candidate_id":key,"status":"unresolved_no_separated_foreground"}
            rid=gap["region_id"]
            res=self.register({"region_id":rid,"view_id":d["primed"][rid],"status":"text","glyphs":[
                {"glyph_view_id":gap["view_id"],"bbox_1000":[0,0,1000,1000],"observed_text":args["observed_text"],
                 "confidence_class":"observed_partial" if args["observed_text"] else "unknown","uncertainty_reason":args["reason"]}]})
            g=s["glyphs"][res["glyphs"][0]]
            g["layout_bbox_1000"]=gap["bbox_1000"]
            g["layout_candidate_id"]=key
            gap["status"]="queued_oblique" if args["observed_text"] is None else "confirmed"
            return {**res,"candidate_id":key,"status":gap["status"]}
        if kind=="fracture":
            offers=d["fractures"][key]
            if tool=="skip_damage":
                for v in offers:
                    if v["status"]=="ready": v["status"]="not_confirmed"
                return {"fracture_review":"no_confirmed_fracture","reason":args["reason"]}
            ready={v["id"] for v in offers if v["status"]=="ready"}
            if (args["view_id"]!=d["primed"][key] or any(
                i["damage_status"]!="suspected_crack" or i.get("groove_id") not in ready for i in args["items"])):
                raise ValueError("FRACTURE_NEEDS_OFFERED_GEOMETRIC_GROOVE")
            res=self.dispatch(tool,args,host=False)
            for v in offers:
                if v["id"] in ready:
                    v["status"]="confirmed" if any(i["groove_id"]==v["id"] for i in args["items"]) else "not_confirmed"
            return res
        if kind=="damage":
            if tool=="skip_damage":
                d["damage_done"].append(key)
                d["damage_unresolved"][key]=args["reason"]
                return {"damage_review":"unresolved","reason":args["reason"]}
            if args["view_id"]!=d["primed"][key]: raise ValueError("PHASE_VIEW_MISMATCH")
            if tool=="register_damage":
                for item in args["items"]:
                    if item["damage_status"]=="suspected_crack" and not item.get("groove_id"):
                        raise ValueError("CRACK_NEEDS_TRACE_GROOVE: use measured narrow proposal, not an arbitrary polygon")
            ans=self.dispatch(tool,args,host=False)
            if tool=="register_damage": d["damage_done"].append(key)
            return ans
        g=s["glyphs"][key]; slot=d["slot_jobs"][key]
        if args["glyph_id"]!=key or args["view_id"] not in slot["views"] or args["view_id"] not in s["seen_views"]:
            raise ValueError("SLOT_EVIDENCE_MISMATCH")
        if args["observed_text"] is None:
            slot["status"]="unresolved"; slot["reason"]=args["reason"]
            return {"slot_id":key,"status":"unresolved"}
        primary=args["view_id"]
        result=self.register({"region_id":g["region_id"],"view_id":g["coverage_view_id"],"status":"text",
            "glyphs":[{"glyph_id":key,"glyph_view_id":primary,"bbox_1000":[0,0,1000,1000],
                       "observed_text":args["observed_text"],"confidence_class":"observed_partial","uncertainty_reason":args["reason"]}]})
        # Stable letter identity/ordering follows the located original cell, not a partially visible oblique footprint.
        s["glyphs"][key]["layout_rect"]=g.get("layout_rect",g["canonical_rect"])
        s["glyphs"][key]["layout_bbox_1000"]=g.get("layout_bbox_1000",g["bbox_1000"])
        if "layout_candidate_id" in g:
            s["glyphs"][key]["layout_candidate_id"]=g["layout_candidate_id"]
            gap=next(x for records in d["grid"].values() for x in records if x["id"]==g["layout_candidate_id"])
            gap["status"]="confirmed_oblique"
        slot["status"]="resolved"
        return {**result,"slot_id":key,"status":"resolved","evidence_view_id":primary}

    def dispatch(self,t,a,host=False):
        s=self.state
        if t=="inspect":
            if self.arm=="B0": raise ValueError("B0 permits one initial front observation only")
            if self.arm in {"B1","B2","B8","B9"} and not host:
                raise ValueError("Fixed arm: use the host-selected region and evidence; model zoom is disabled")
            return self.observe(a)
        if t=="register_findings":
            if a["view_id"] not in s["seen_views"]: raise ValueError("Observation not yet delivered to the model")
            return self.register(a)
        if t=="suggest_views": return self.suggest_views(a)
        if t=="open_review": return self.open_review(a)
        if t=="close_review": return self.close_review(a)
        if t=="register_damage":
            if self.arm not in {"B6","B7","B8"}: raise ValueError("Arm forbids independent geometry damage mapping")
            return self.register_damage(a)
        if t=="recall":
            ev=self.view(a["view_id"])
            mode=a.get("mode")
            if mode is not None and mode not in ev["images"]: raise ValueError("Mode not stored in that view")
            return {"recall_id":ev["id"],"mode":mode}
        if t=="trace_groove":
            if self.arm not in {"B6","B7","B8"}: raise ValueError("Arm forbids geometry groove tracing")
            ev=self.view(a["view_id"])
            if not ev["aligned"] or "relief_local" not in s["seen_modes"].get(ev["id"],[]):
                raise ValueError("Obtain and view aligned relief_local first")
            with np.load(self.out/ev["raw"],allow_pickle=False) as f:
                local=f["local_relief"]
            radius=max(3,round(max(local.shape)*a.get("half_width_1000",14)/1000))
            key=[t,ev["id"],a["polyline"],radius]
            if key in s["requests"]: raise ValueError("DUPLICATE_REQUEST")
            g=trace_groove(local,a["polyline"],radius)
            ident=f"groove{self.state['steps']+1:04}"
            g.update(id=ident,view_id=ev["id"],overlay=self.engine.groove_overlay(ev,g["suggested_polygon_1000"],ident))
            s["grooves"][ident]=g
            s["requests"].append(key)
            return {"groove_id":ident,**g}
        if t=="profile":
            if self.arm not in {"B6","B7","B8"}: raise ValueError("Arm forbids geometry profiles")
            ev=self.view(a["view_id"])
            key=[t,ev["id"],a["polyline"],a.get("samples",128)]
            if key in s["requests"]: raise ValueError("DUPLICATE_REQUEST")
            p=self.engine.profile(ev,a["polyline"],a.get("samples",128))
            ident=f"p{self.state['steps']+1:04}"; p["id"]=ident
            cam=Camera(**ev["camera"])
            axy=np.asarray(a["polyline"])/1000
            xy=cam.unproject(axy[:,0],axy[:,1],np.zeros(len(axy)))@self.mesh.frames[cam.panel][:2].T
            d=max(cam.pitch)
            p["panel_rect"]=[*(xy.min(0)-d),*(xy.max(0)+d)] if ev["aligned"] else None
            s["profiles"][ident]=p
            s["requests"].append(key)
            (self.out/"evidence"/f"{ident}.json").write_text(json.dumps(p,ensure_ascii=False,indent=2),encoding="utf-8")
            ds=[x for x in p["derived_base_minus_surface"] if x is not None]
            return {"profile_id":ident,"view_id":ev["id"],"unit":p["unit"],"hit_fraction":p["hit_fraction"],
                    "derived_base_minus_surface_range":[min(ds),max(ds)] if ds else None,
                    "sample_count":len(p["distance"]),"profile_samples":list(zip(p["distance"],p["depth_axis_toward_camera"],p["derived_base_minus_surface"]))[::max(1,len(p["distance"])//40)],
                    "note":p["note"]}
        if t=="compare":
            first=self.view(a["view_id_a"]); second=self.view(a["view_id_b"])
            return {"compare_ids":[first["id"],second["id"]],"same_panel":first["panel"]==second["panel"],
                    "rect_iou":rect_iou(first["canonical_rect"],second["canonical_rect"]) if first["panel"]==second["panel"] else None}
        if t=="search_text":
            active=self.settings.get("agent")=="active"
            if not self.corpus or (self.arm!="B7" and not active):
                raise ValueError("Text retrieval disabled")
            q=compact(a["query"])
            minimum=1 if active else 2
            if len(q)<minimum:
                raise ValueError(f"Query must contain at least {minimum} character(s)")
            if not active:
                seq="".join(g["observed_text"] or "□" for g in ordered_glyphs(s))
                if q not in seq: raise ValueError("Only contiguous registered observed text may be queried")
            else:
                grounded=q in "".join(g["observed_text"] or "□" for g in ordered_glyphs(s)) or any(
                    q in compact("".join(h["candidate_texts"])) or compact("".join(h["candidate_texts"])) in q
                    for h in s.get("hypotheses",{}).values())
                if not grounded:
                    raise ValueError("Query must be grounded in registered text or an open hypothesis")
            top=a.get("top_k",4)
            docs=self.corpus.search(q,top)
            now=datetime.now(timezone.utc).isoformat()
            for doc in docs:
                doc["retrieved_at"]=now
            s["docs"].update((x["id"],x) for x in docs)
            record={"step":s["steps"]+1,"query":q,"top_k":top,"doc_ids":[x["id"] for x in docs],
                    "provider":self.corpus.provider,"endpoint":getattr(self.corpus,"endpoint",None),
                    "retrieved_at":now,"grounding":"open_hypothesis_or_registered_text"}
            s.setdefault("retrievals",[]).append(record)
            return {"documents":docs,"retrieval":record,
                    **({"next":"语料无命中：换另一个候选字，或直接用 verify_hypothesis 做几何反证。"}
                       if not docs else
                       {"next":"可引用这些 id 到 verify_hypothesis 的 source_ids，或作为候选来源登记。"}),
                    "note":"文献只是候选来源，不是视觉观测；引用必须使用返回的 id。"}
        if t=="verify_hypothesis":
            gid=a["glyph_id"]
            if gid not in s["glyphs"]: raise ValueError("UNKNOWN_GLYPH")
            ev=self.view(a["view_id"])
            if ev["id"] not in s["seen_views"]: raise ValueError("Verification view not delivered")
            g=s["glyphs"][gid]
            if any(sid not in s["docs"] for sid in a.get("source_ids",[])):
                raise ValueError("Unreturned source ID")
            claim={k:a[k] for k in ("verdict","residue_recall","intact_stone_conflict","abraded_fraction","note") if k in a}
            result=score_evidence(self,g,ev,a["candidate_text"])
            record={**result,"candidate_text":a["candidate_text"],"view_id":ev["id"],
                    "source_ids":a.get("source_ids",[]),"model_claim":claim,
                    "preserves_observed_text_boundary":True,"repair_authorized":False}
            g.setdefault("hypothesis_proposals",[]).append(record)
            return {"glyph_id":gid,**result,"candidate_text":a["candidate_text"],
                    "observed_text_unchanged":g["observed_text"],"repair_authorized":False}
        if t=="finish":
            if self.pending():
                raise ValueError(f"PREMATURE_FINISH: {len(self.pending())} required regions remain")
            open_ids=[k for k,v in s["reviews"].items() if v["status"]=="open"]
            if open_ids: raise ValueError("PREMATURE_FINISH: open reviews: "+", ".join(open_ids))
            s["status"]="surveyed"
            s["summary"]=a.get("summary","")
            return {"status":"surveyed","n_damage_candidates":len(s["damage"]),"unresolved":sum(r["status"]=="unresolved" for r in s["regions"].values())}
        raise AssertionError(t)

    def fixed_action(self,pending):
        if self.arm not in {"B1","B2","B8","B9"} or not pending: return None
        reg=pending[0]["id"]
        if any(v.get("region_id")==reg for v in self.state["views"].values()): return None
        if self.arm=="B9":
            view=self.state["views"].get("overview_"+pending[0]["panel"])
            return {"tool":"inspect","args":{"region_id":reg,"resolution":self.settings["fixed_resolution"],
                    "modes":["rubbing","raking_light"] if view and view["hit_fraction"]>.4 else ["neutral","normal_rgb"]}}
        mode=["neutral"] if self.arm=="B1" else ["rubbing","normal_rgb","raking_light"]
        return {"tool":"inspect","args":{"region_id":reg,"resolution":self.settings["fixed_resolution"],"modes":mode}}

    def context(self):
        s=self.state
        views=[x for k,x in s["views"].items() if k not in s["overview"]][-7:]
        imgs=[]
        overview=s["overview"]
        prev=(s["last"] or {}).get("result",{})
        pending=self.pending()
        next_overview="overview_"+pending[0]["panel"] if pending else None
        def modes(vid):
            return [(vid,m,p) for m,p in s["views"][vid]["images"].items()]
        if s["steps"]==0:
            # All neutral views before any texture, so the cap cannot silently prefer one face.
            priority=[item for m in ("neutral","texture") for v in overview for item in modes(v) if item[1]==m]
        elif self.settings.get("delivery")=="legacy":
            plan=[next_overview,prev.get("view_id"),*prev.get("compare_ids",[]),views[-1]["id"] if views else None]
            priority=[it for vid in dict.fromkeys(reversed(plan)) if vid in s["views"] for it in modes(vid)]
        elif "recall_id" in prev:
            priority=[x for x in modes(prev["recall_id"]) if not prev["mode"] or x[1]==prev["mode"]]
        elif "compare_ids" in prev:
            picks=[modes(v) for v in prev["compare_ids"]]
            priority=[xs[i] for i in range(max(map(len,picks))) for xs in picks if i<len(xs)]
        elif "region_id" in prev and "status" in prev:
            # After registration only the next face matters. Old evidence stays
            # addressable with recall, instead of pushing megapixels every turn.
            priority=modes(next_overview) if next_overview else []
        elif "profile_id" in prev or "damage_ids" in prev or "groove_id" in prev:
            priority=[]  # result JSON carries the finding; recover images explicitly as needed.
        elif "view_id" in prev and prev["view_id"] in s["views"]:
            priority=modes(prev["view_id"])
        elif "error" in prev and views:
            priority=modes(views[-1]["id"])
        else:
            priority=modes(next_overview) if next_overview else []
        for vid,mode,path in priority:
            ev=s["views"][vid]
            imgs.append((f"Evidence {vid} panel={ev['panel']} mode={mode} size={ev['camera']['width']}x{ev['camera']['height']}",
                         self.out/path,ev["camera"]["width"]*ev["camera"]["height"],vid))
        if prev.get("groove_id") in s["grooves"]:
            g=s["grooves"][prev["groove_id"]]
            x=g["overlay"]
            # Keep separate from the original evidence-mode visibility ledger.
            imgs.insert(0,(f"Groove proposal {g['id']} on {g['view_id']} · green is a suggestion, not observed material",
                         self.out/x["path"],x["width"]*x["height"],None))
        imgs=imgs[:self.settings["max_images_turn"]]
        info={"steps":s["steps"],"arm":self.arm,"unit":self.mesh.unit,
                "open_reviews":[x for x in s["reviews"].values() if x["status"]=="open"],
                "pending":self.pending()[:16],"n_pending":len(self.pending()),"total_regions":sum(r["required"] for r in s["regions"].values()),
                "recent_views":views,"available_modes": sorted({mode for v in s["views"].values() for mode in v["images"]}),"overview_ids":overview,"atlas_resolution":self.settings["atlas_resolution"] if self.arm=="B3" else None,
                "min_resolution":self.settings["min_resolution"],"mock_resolution":max(320,self.settings["min_resolution"]),
                "last":(s["last"] or {}).get("result"),"remaining_calls":self.settings["max_calls"]-s["steps"],
                "new_documents_allowed":bool(self.corpus),"damage_candidates":list(s["damage"].values())[-12:],"recent_glyphs":[{k:g[k] for k in ("id","panel","region_id","observed_text","canonical_rect")}
                                for g in list(s["glyphs"].values())[-25:]]}
        if self.mesh.synthetic_faces is not None:
            visible={vid:s["views"][vid]["publisher_synthetic_hit_samples"] for _,_,_,vid in imgs
                     if vid in s["views"] and "publisher_synthetic_hit_samples" in s["views"][vid]}
            info["publisher_fill_provenance"]={"visible_view_flagged_hit_samples":visible,
                "meaning":"A publisher-tagged synthetic hit is not an independent scan hit. Unmarked does not prove raw measurement."}
        return info,imgs

    def run(self,stop_after=None):
        self.boot()
        s=self.state; cfg=self.settings
        origin=time.monotonic(); prior=s["elapsed"]
        while s["status"]=="running":
            if stop_after is not None and s["steps"]>=stop_after: break
            if s["steps"]>=cfg["max_calls"] or s["pixels_sent"]>=cfg["max_pixels"] or (cfg["max_tokens"] and s["usage"].get("prompt_tokens",0)>=cfg["max_tokens"]) or time.monotonic()-origin+prior>=cfg["max_seconds"]:
                s["status"]="partial_budget_exhausted"; break
            use_director=cfg.get("director")=="bounded"
            job=director.next_job(self) if use_director else None
            fixed=director.fixed(self,job) if use_director else self.fixed_action(self.pending())
            if use_director:
                ctx,images=({},[])
                if fixed is None:
                    ctx, pairs=director.model_frame(self,job)
                    for vid,mode in pairs[:cfg["max_images_turn"]]:
                        ev=self.view(vid); cam=ev["camera"]
                        images.append((f"Evidence {vid} panel={ev['panel']} mode={mode} size={cam['width']}x{cam['height']}",
                                       self.out/ev["images"][mode],cam["width"]*cam["height"],vid))
                    if job[0]=="fracture":
                        for choice in director.init(s)["fractures"][job[1]]:
                            if choice["status"]!="ready" or len(images)>=cfg["max_images_turn"]: continue
                            g=s["grooves"][choice["id"]]["overlay"]
                            images.append((f"Groove proposal {choice['id']}; green is diagnostic only",self.out/g["path"],g["width"]*g["height"],None))
                    if job[0]=="damage" and (s["last"] or {}).get("result",{}).get("groove_id") in s["grooves"] and len(images)<cfg["max_images_turn"]:
                        g=s["grooves"][s["last"]["result"]["groove_id"]]["overlay"]
                        images.append(("Groove proposal, green is a diagnostic geometry candidate",self.out/g["path"],g["width"]*g["height"],None))
            else: ctx,images=self.context()
            pixels=sum(i[2] for i in images)
            action=None; reply={}; result={}; is_model=False
            pending_or_review=self.pending() or [x for x in s["reviews"].values() if x["status"]=="open"]
            if not use_director and fixed is None and s["stalls"]>=3 and pending_or_review and self.arm not in {"B0","B1","B2","B8","B9"}:
                # Make progress after repeated invalid/redundant responses. No inferred classification.
                r=pending_or_review[0]["id"]
                suggested=(["relief_local","raking_light"] if r.startswith("review_") and self.arm in {"B6","B7"}
                           else ["neutral"])
                options=(384,576,768,1024)
                for res in options:
                    if not any(v.get("region_id")==r and max(v["camera"]["width"],v["camera"]["height"])==res
                               for v in s["views"].values()):
                        fixed={"tool":"inspect","args":{"region_id":r,"resolution":res,"modes":suggested}}; break
            if fixed is None and s["pixels_sent"]+pixels>cfg["max_pixels"]:
                s["status"]="partial_budget_exhausted"; break
            started=time.monotonic()
            try:
                if fixed is not None: action=fixed
                else:
                    is_model=True
                    s["pixels_sent"]+=pixels; s["images_sent"]+=len(images)
                    action,reply=self.adapter.next(ctx,[(l,p) for l,p,_,_ in images],s["last"])
                    for _,_,_,vid in images:
                        if vid:
                            s["last_seen_step"][vid]=s["steps"]+1
                            if vid not in s["seen_views"]: s["seen_views"].append(vid)
                    for label,_,_,vid in images:
                        if not vid: continue
                        mode=label.split(" mode=",1)[1].split(" ",1)[0]
                        known=s["seen_modes"].setdefault(vid,[])
                        if mode not in known: known.append(mode)
                    for k,v in reply.get("usage",{}).items():
                        if isinstance(v,int) and v>=0:s["usage"][k]=s["usage"].get(k,0)+v
                normalized=director.normalize_survey_action(action) if use_director and job[0]=="survey" else action
                tool,args=validate(normalized)
                # Atomic semantics at the state layer even if a validation/render exception occurs.
                old=copy.deepcopy(s)
                try: result=self.directed_dispatch(job,tool,args,fixed is not None) if use_director else self.dispatch(tool,args,host=fixed is not None)
                except Exception:
                    s.clear(); s.update(old); raise
                s["stalls"]=0
            except (ValueError,KeyError,TypeError) as e:
                s["stalls"]+=1; result={"error":str(e)[:320]}
            except EOFError:
                # No request was actually answered. Leave the last committed step intact.
                s["pixels_sent"]-=pixels; s["images_sent"]-=len(images)
                break
            except (TimeoutError,OSError) as e:
                # Interrupts are resumable with an unchanged contract, not a fictitious result.
                s["status"]="paused_transport"; result={"error":type(e).__name__}
                if isinstance(e,HTTPError): result["http_status"]=e.code
            if use_director and is_model:
                attempts=director.init(s)["attempts"]
                attempt_id=":".join(job)
                attempts[attempt_id]=attempts.get(attempt_id,0)+1
            delivered=is_model and s["status"]!="paused_transport"
            receipt=[{"view_id":vid,"mode":label.split(" mode=",1)[1].split(" ",1)[0] if vid else "proposal",
                      "pixels":npix} for label,_,npix,vid in images] if delivered else []
            event={"observations":receipt,"step":s["steps"]+1,"action":action,"result":result,"actor":"model" if is_model else "host",
                   "latency_seconds":round(time.monotonic()-started,5),"image_ids":[x[0] for x in images] if is_model else [],
                   "usage":reply.get("usage",{})}
            s["steps"]+=1; s["last"]={"native":reply.get("native"),"result":result}
            s["elapsed"]=prior+time.monotonic()-origin
            if use_director:
                event["phase"]={"kind":job[0],"key":job[1]}
                if action is not None and "error" not in result and normalized is not action:
                    event["validated_action"]=normalized
            self.ledger.commit(event)
        if not self.mesh.intact():
            s["status"]="source_changed"
            self.ledger.commit()
            raise RuntimeError("Input mesh changed during survey")
        s["elapsed"]=prior+time.monotonic()-origin
        self.ledger.commit()
        return s


def ordered_glyphs(s):
    panels=list(dict.fromkeys(v["panel"] for v in s["regions"].values()))
    def key(g):
        x0,y0,x1,y1=g["canonical_rect"]
        x=(x0+x1)/2; y=(y0+y1)/2
        d=s["layout"].get(g["panel"],"unknown")
        if g["order_hint"] is not None:
            return panels.index(g["panel"]),0,g["order_hint"],0,g["id"]
        cell=min(x1-x0,y1-y0)
        q=lambda t: round(t/max(cell,.00001))
        if d=="vertical_right_to_left": a,b=-q(x),-y
        elif d=="vertical_left_to_right": a,b=q(x),-y
        elif d=="horizontal_right_to_left": a,b=-q(y),-x
        else: a,b=-q(y),x
        return panels.index(g["panel"]),1,a,b,g["id"]
    if s.get("contract",{}).get("director")=="bounded":
        out=[]
        for p in panels:
            group=[g for g in s["glyphs"].values() if g["panel"]==p and not g.get("layout_span")]
            order=director.geometric_order(group,s["layout"].get(p))
            out.extend(order if order is not None else sorted(group,key=key))
        return out
    return sorted(s["glyphs"].values(),key=key)
