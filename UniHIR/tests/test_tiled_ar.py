from PIL import Image, ImageChops

from tiled_ar import crop_tile, split_tiles, stitch_tiles


def test_split_tiles_counts_for_2048x1152():
    t1 = split_tiles((2048, 1152), tile_size=512, overlap=0)
    assert len(t1) == 12
    t2 = split_tiles((2048, 1152), tile_size=512, overlap=128)
    assert len(t2) == 15
    t3 = split_tiles((2048, 1152), tile_size=768, overlap=128)
    assert len(t3) == 6


def test_split_tiles_marks_no_box_tiles():
    tiles = split_tiles((1024, 512), tile_size=512, overlap=0, boxes=[(50, 50, 100, 100, "佛")])
    assert tiles[0].has_boxes is True
    assert tiles[1].has_boxes is False


def test_stitch_tiles_exact_constant_image():
    tiles = split_tiles((1024, 640), tile_size=512, overlap=128)
    src = Image.new("RGB", (1024, 640), (123, 45, 67))
    crops = [crop_tile(src, t.xyxy) for t in tiles]
    for blend in ("direct", "center"):
        stitched = stitch_tiles((1024, 640), tiles, crops, blend=blend)
        assert ImageChops.difference(stitched, src).getbbox() is None


def test_prepare_vae_latent_region_preserves_global_position_ids():
    import torch
    from types import SimpleNamespace
    from modeling.bagel.bagel import Bagel

    def fake_pos(H, W, ds, max_num_patches_per_side=128):
        h, w = H // ds, W // ds
        ys = torch.arange(h)[:, None].expand(h, w)
        xs = torch.arange(w)[None, :].expand(h, w)
        return (ys * 1000 + xs).reshape(-1)

    dummy = SimpleNamespace(
        latent_downsample=16,
        max_latent_size=128,
        latent_channel=16,
        latent_patch_size=2,
        get_flattened_position_ids=fake_pos,
    )
    toks = {"start_of_image": 1, "end_of_image": 2}
    out = Bagel.prepare_vae_latent_region(
        dummy, curr_kvlens=[100], curr_rope=[50],
        full_image_size=(1152, 2048), region_xyxy=(512, 640, 1024, 1152), new_token_ids=toks,
    )
    assert out["packed_init_noises"].shape == (1024, 64)
    pos = out["packed_vae_position_ids"].reshape(32, 32)
    assert int(pos[0, 0]) == 40 * 1000 + 32
    assert int(pos[31, 31]) == 71 * 1000 + 63
