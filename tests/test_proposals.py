import tempfile
import unittest
from pathlib import Path
import numpy as np
from stele3d.proposals import grid_gaps,narrow_grooves


class TestProposals(unittest.TestCase):
    def test_proposes_only_bracketed_grid_holes(self):
        def sample(coords):
            return [{"bbox_1000":[x-43,y-53,x+43,y+53]} for x,y in coords]
        coords=[(x,y) for x in (160,380,600,820) for y in (150,360,570,780)]
        given=sample([q for q in coords if q not in {(600,360),(160,150)}])
        self.assertEqual(grid_gaps(given),[[557,307,643,413]])
        self.assertEqual(grid_gaps(sample(coords)),[])
        span=sample([q for q in coords if q not in {(600,360),(600,570)}])
        span.append({"bbox_1000":[555,280,645,660],"observed_text":None})
        self.assertEqual(grid_gaps(span),[[557,307,643,413],[557,517,643,623]])
        irregular=sample([(x+(y-150)//2,y) for x,y in coords])
        self.assertEqual(grid_gaps(irregular),[])

    def test_measured_crack_without_a_model_or_unlocated_order_hint(self):
        from types import SimpleNamespace
        from stele3d.geometry import Camera
        y,x=np.indices((240,220)); section=(y>20)&(y<210)
        center=100+(y-30)*.075
        background=.001*np.sin(x*2.)
        channel=section*.7*np.exp(-.5*((x-center)/1.4)**2)
        cam=Camera("front",[0,0,0],[1,0,0],[0,1,0],[0,0,1],[-1,-1,1,1],220,240)
        import dataclasses
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            ref={"aligned":True,"images":{"relief_local":"r.png"},"raw":"raw.npz","camera":dataclasses.asdict(cam)}
            engine=SimpleNamespace(out=p)
            np.savez(p/"raw.npz",local_relief=background+channel,z=np.ones(x.shape))
            offered=narrow_grooves(engine,ref,[])
            self.assertEqual(len(offered),1)
            self.assertGreater(offered[0]["strong_section_fraction"],.9)
            self.assertTrue(2<offered[0]["median_width_px"]<7)
            self.assertEqual(narrow_grooves(engine,ref,[{"bbox_1000":[410,50,550,940]}]),[])
            np.savez(p/"raw.npz",local_relief=background,z=np.ones(x.shape))
            self.assertEqual(narrow_grooves(engine,ref,[]),[])


if __name__=="__main__":unittest.main()
