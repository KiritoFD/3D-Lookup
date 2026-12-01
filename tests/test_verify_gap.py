from types import SimpleNamespace
import unittest

import numpy as np

from stele3d.geometry import Camera
from stele3d.verify_gap import verify_gap


class GapProbe(unittest.TestCase):
    def setUp(self):
        self.cam=Camera("front",[0,0,0],[1,0,0],[0,1,0],[0,0,1],[0,0,7,7],7,7)
        self.mask=np.ones((7,7),bool)

    def mesh(self, pixel_coords):
        return SimpleNamespace(vertices=self.cam.unproject(np.asarray(pixel_coords)[:,0]/7,
                                                            np.asarray(pixel_coords)[:,1]/7,
                                                            np.arange(3)),
                               faces=np.array([[0,1,2]]))

    def test_broad_phase_false_positive_and_degenerate_projection(self):
        self.mask=np.zeros((7,7),bool)
        self.mask[2:5,2:5]=True  # tested core is exactly [3,4]x[3,4]
        for triangle in ([(1,1),(4.5,1),(1,4.5)],[(3.2,3.2),(3.5,3.5),(3.8,3.8)],
                         [(1,1),(5,1),(1,5)]):  # the last just touches a corner
            self.assertEqual(verify_gap(self.mesh(triangle),self.cam,self.mask)["status"],
                             "no_source_triangle_in_tested_interior")
        # All triangle vertices lie outside the interior cell; its edge crosses the cell.
        r=verify_gap(self.mesh([(2,3.1),(5,3.1),(2,4.1)]),self.cam,self.mask)
        self.assertEqual(r["status"],"source_geometry_in_raster_gap")
        self.assertGreater(r["witness"]["clipped_area_in_pixel_cells"],0)

    def test_pair_budget_and_empty_interior_are_distinct_holds(self):
        mesh=self.mesh([(2,2),(4,2),(2,4)])
        v=verify_gap(mesh,self.cam,self.mask,pair_limit=0)
        self.assertEqual(v["status"],"unresolved_pair_budget")
        self.assertIsNone(v["witness"])
        self.assertEqual(v["triangle_rectangle_pairs_checked"],0)
        self.mask[:]=False
        self.mask[3,:]=True
        self.assertEqual(verify_gap(mesh,self.cam,self.mask)["status"],"unresolved_no_interior")


if __name__=="__main__":
    unittest.main()
