from types import SimpleNamespace

from PIL import Image, ImageChops
import pytest

from data.transforms import ExactImageTransform
from local_ar import (
    ROIBox,
    ROITask,
    _edit_mask,
    _exclusive_edit_masks,
    _local_condition,
    _local_instruction,
    _match_source_palette,
    _pad_crop,
    parse_text_merge,
    plan_rois,
)
from modeling.infer import AnnotationRenderer
from utils import invert_image, save_results
from infer import main


def test_parse_normalized_boxes_and_deduplication():
    boxes = parse_text_merge(
        '<|box_start|>0,0,100,100,甲<|box_end|>'
        '<|box_start|>0,0,100,100,甲<|box_end|>'
        '<|box_start|>300,300,200,400,错<|box_end|>',
        (1600, 900),
    )
    assert len(boxes) == 1
    assert (boxes[0].x1, boxes[0].y1, boxes[0].x2, boxes[0].y2) == (0, 0, 162, 92)


def test_parse_uses_only_final_cached_text_merge_section():
    text = (
        '<|box_start|>10,10,20,20,旧<|box_end|>'
        '这张古籍图像最终结果：<|box_start|>100,100,120,120,新<|box_end|>'
    )
    boxes = parse_text_merge(text, (1000, 1000))
    assert len(boxes) == 1
    assert boxes[0].char == '新'


def test_parse_rejects_malformed_box_tokens():
    with pytest.raises(ValueError, match='malformed'):
        parse_text_merge('<|box_start|>1,2,3,破损<|box_end|>', (100, 100))


def test_roi_parser_matches_original_annotation_renderer():
    text = (
        '<|box_start|>100,100,130,140,甲<|box_end|>'
        '<|box_start|>125,100,155,140,乙<|box_end|>'
    )
    renderer = AnnotationRenderer()
    expected = renderer.parse_stepref_annotations(text, (1600, 900))
    actual = parse_text_merge(text, (1600, 900), renderer)
    assert tuple((box.x1, box.y1, box.x2, box.y2, box.char) for box in actual) == tuple(expected)


def test_roi_plan_uses_original_overlap_adjustment():
    text = (
        '<|box_start|>100,100,160,160,甲<|box_end|>'
        '<|box_start|>130,100,190,160,乙<|box_end|>'
    )
    renderer = AnnotationRenderer()
    expected = renderer.parse_stepref_annotations(text, (1600, 900))
    plan = plan_rois(
        (1600, 900), text, roi_size=512, annotation_renderer=renderer
    )
    actual = [
        (box.x1 + plan.tasks[0].crop_xyxy[0], box.y1 + plan.tasks[0].crop_xyxy[1],
         box.x2 + plan.tasks[0].crop_xyxy[0], box.y2 + plan.tasks[0].crop_xyxy[1], box.char)
        for box in plan.tasks[0].boxes_local_px
    ]
    assert actual == expected


def test_roi_plan_merges_nearby_boxes_and_keeps_size():
    text = '<|box_start|>100,100,130,140,甲<|box_end|><|box_start|>145,100,175,140,乙<|box_end|>'
    plan = plan_rois((1600, 900), text, roi_size=512)
    assert len(plan.tasks) == 1
    assert plan.tasks[0].generation_size == (512, 512)
    assert len(plan.tasks[0].boxes_local_px) == 2


def test_edge_roi_is_padded_to_exact_generation_size():
    text = '<|box_start|>0,0,20,20,甲<|box_end|>'
    plan = plan_rois((1600, 900), text, roi_size=512)
    task = plan.tasks[0]
    assert task.crop_xyxy == (0, 0, 512, 512)
    assert task.boxes_local_px[0].x1 == 0
    padded = _pad_crop(Image.new('RGB', (100, 80), (20, 30, 40)), task.crop_xyxy)
    assert padded.size == (512, 512)
    assert padded.getpixel((100, 100)) == (0, 0, 0)
    assert plan.to_dict()['tasks'][0]['padding_ltrb'] == [0, 0, 0, 0]


def test_small_image_roi_records_padding():
    plan = plan_rois((100, 80), '<|box_start|>10,10,100,100,甲<|box_end|>', roi_size=512)
    assert plan.to_dict()['tasks'][0]['padding_ltrb'] == [0, 0, 412, 432]


def test_exact_local_transform_preserves_size_and_rejects_implicit_resize():
    transform = ExactImageTransform(512, 16)
    assert transform.resize_transform(Image.new('RGB', (512, 512))).size == (512, 512)
    with pytest.raises(ValueError, match='requires'):
        transform.resize_transform(Image.new('RGB', (768, 768)))


def test_auto_compares_against_transformed_full_generation_size():
    text = '<|box_start|>100,100,130,140,甲<|box_end|>'
    plan = plan_rois(
        (1600, 900), text, roi_size=512, mode='auto', full_generation_size=(512, 512)
    )
    assert plan.mode == 'full'


def test_auto_keeps_sparse_single_roi_local():
    text = '<|box_start|>100,100,130,140,甲<|box_end|>'
    plan = plan_rois(
        (1600, 900), text, roi_size=512, mode='auto', full_generation_size=(2048, 1152)
    )
    assert plan.mode == 'local'


def test_local_planner_splits_connected_boxes_without_dropping_any():
    text = ''.join(
        f'<|box_start|>{x},200,{x + 20},230,甲<|box_end|>'
        for x in range(0, 1000, 45)
    )
    plan = plan_rois((1600, 900), text, roi_size=512, mode='local')
    assert sum(len(task.boxes_global_px) for task in plan.tasks) == len(plan.boxes)
    assert len(plan.tasks) > 1


def test_blend_leaves_all_zero_mask_pixels_bit_exact():
    task = plan_rois(
        (1600, 900), '<|box_start|>100,100,130,140,甲<|box_end|>', roi_size=512
    ).tasks[0]
    mask = _edit_mask(task, 512, 512, border=2, feather=6)
    original = Image.new('RGB', (512, 512), (17, 29, 43))
    generated = Image.new('RGB', (512, 512), (200, 180, 160))
    blended = Image.composite(generated, original, mask)
    outside = mask.point(lambda value: 255 if value == 0 else 0)
    changed_outside = ImageChops.multiply(ImageChops.difference(blended, original).convert('L'), outside)
    assert changed_outside.getbbox() is None


def test_overlapping_roi_masks_are_assigned_to_one_stable_writer():
    global_box = ROIBox(100, 100, 150, 150, '甲')
    first = ROITask('first', (600, 600), (0, 0, 512, 512), (512, 512), (global_box,), (global_box,))
    local_box = ROIBox(50, 50, 100, 100, '甲')
    second = ROITask('second', (600, 600), (50, 50, 562, 562), (512, 512), (global_box,), (local_box,))
    masks = _exclusive_edit_masks((first, second), (600, 600), border=2, feather=6)
    first_global = Image.new('L', (600, 600), 0)
    second_global = Image.new('L', (600, 600), 0)
    first_global.paste(masks['first'], first.crop_xyxy[:2])
    second_global.paste(masks['second'], second.crop_xyxy[:2])
    assert ImageChops.multiply(first_global, second_global).getbbox() is None
    assert masks['second'].getbbox() is None


def test_local_generation_cannot_bleed_blue_mask_into_monochrome_source():
    source = Image.new('RGB', (16, 16), (80, 80, 80))
    blue_generation = Image.new('RGB', (16, 16), (100, 150, 255))
    matched = _match_source_palette(source, blue_generation)
    assert matched.getpixel((8, 8))[0] == matched.getpixel((8, 8))[1] == matched.getpixel((8, 8))[2]


def test_local_generation_keeps_color_for_color_sources():
    source = Image.new('RGB', (16, 16), (30, 80, 140))
    generated = Image.new('RGB', (16, 16), (100, 150, 255))
    assert _match_source_palette(source, generated).getpixel((8, 8)) == (100, 150, 255)


def test_local_text_condition_names_character_without_rendering_gray_glyph():
    box = ROIBox(20, 30, 50, 60, '佛')
    task = ROITask('roi', (128, 128), (0, 0, 128, 128), (128, 128), (box,), (box,))
    instruction = _local_instruction(task)
    assert '不要在输出上画框、色块、灰底或额外字符' in instruction
    assert '(20,30,50,60)应为“佛”' in instruction


def test_local_condition_can_use_unmarked_crop_without_blue_or_gray_hints():
    task = plan_rois(
        (512, 512), '<|box_start|>195,195,254,277,佛<|box_end|>',
        roi_size=512,
    ).tasks[0]

    class Renderer:
        def create_comparison_image(self, image, annotations):
            overlay = Image.new('RGB', image.size, (100, 150, 255))
            return Image.composite(overlay, image, Image.new('L', image.size, 255))

    class Inferencer:
        anno_render = Renderer()

    image = Image.new('RGB', (512, 512), (80, 80, 80))
    _, condition = _local_condition(Inferencer(), image, task, mask_hint=False)
    assert ImageChops.difference(condition, image).getbbox() is None


@pytest.mark.parametrize(
    ('hint', 'expected'),
    [('blue', (97, 140, 231)), ('black_fill', (11, 11, 11))],
)
def test_fill_hint_color_changes_without_changing_box_geometry(hint, expected):
    task = plan_rois(
        (512, 512), '<|box_start|>195,195,254,277,佛<|box_end|>',
        roi_size=512,
    ).tasks[0]
    class Renderer:
        def create_comparison_image(self, image, annotations):
            return image.copy()
    class Inferencer:
        anno_render = Renderer()
    image = Image.new('RGB', (512, 512), (80, 80, 80))
    _, condition = _local_condition(Inferencer(), image, task, mask_hint=hint)
    box = task.boxes_local_px[0]
    pixel = condition.getpixel(((box.x1 + box.x2) // 2, (box.y1 + box.y2) // 2))
    assert all(abs(pixel[index] - expected[index]) < 25 for index in range(3))


def test_cached_ar_result_is_saved_losslessly_as_png(tmp_path):
    internal = Image.new('RGB', (32, 24), (17, 29, 43))
    save_results(
        {'final_image': internal, 'text_step1': '', 'text_step2': '', 'text_merge': 'cached'},
        tmp_path,
        internal.size,
        'page.jpg',
        lossless=True,
    )
    saved = Image.open(tmp_path / 'page.png').convert('RGB')
    assert ImageChops.difference(saved, invert_image(internal)).getbbox() is None
    assert (tmp_path / 'page.txt').read_text(encoding='utf-8').endswith('cached')


def test_local_cli_requires_cached_annotations():
    with pytest.raises(ValueError, match='--annotations-file is required'):
        main(SimpleNamespace(ar_mode='local', annotations_file=None))


def test_cached_ar_cli_rejects_smoke_length_as_final_output():
    with pytest.raises(ValueError, match='locked to 50 timesteps'):
        main(SimpleNamespace(ar_mode='local', annotations_file='cached.txt', num_timesteps=1))


def test_align_roi_tone_matches_unmasked_background_and_contrast():
    import numpy as np
    from local_ar import _align_roi_tone

    rng = np.random.default_rng(0)
    src_arr = np.clip(rng.normal(120, 20, (64, 64, 3)), 0, 255).astype(np.uint8)
    # Shifted brightness/contrast in generated image
    gen_arr = np.clip(src_arr.astype(np.float32) * 0.5 + 80.0, 0, 255).astype(np.uint8)
    mask = Image.new('L', (64, 64), 0)
    mask.paste(255, (16, 16, 48, 48))

    aligned = _align_roi_tone(Image.fromarray(src_arr), Image.fromarray(gen_arr), mask)
    aligned_arr = np.asarray(aligned, dtype=np.float32)
    keep = np.asarray(mask) == 0
    assert abs(float(aligned_arr[keep].mean()) - float(src_arr[keep].mean())) < 2.0
    assert abs(float(aligned_arr[keep].std()) - float(src_arr[keep].std())) < 2.0


def test_generate_roi_uses_trained_prompt_when_mask_hint_is_true():
    from local_ar import _generate_roi

    task = plan_rois(
        (512, 512), '<|box_start|>195,195,254,277,佛<|box_end|>', roi_size=512
    ).tasks[0]
    captured = {}

    class Renderer:
        def create_comparison_image(self, image, annotations):
            return image.copy()

    class FakeInferencer:
        anno_render = Renderer()

        def run_ar_conditioned_image(self, condition, **kwargs):
            captured.update(kwargs)
            return condition.copy()

    image = Image.new('RGB', (512, 512), (80, 80, 80))
    _generate_roi(FakeInferencer(), image, task, num_timesteps=50, seed=42, mask_hint=True)
    assert captured['instruction'] is None
    assert captured['completion_instruction'] is None


def test_latent_flow_inpainting_preserves_unmasked_tokens_exactly():
    import torch
    from modeling.bagel.bagel import Bagel

    class DummyBagel:
        _set_expert_residency = lambda self, mode: None
        _move_inference_tensors = lambda self, *args: args
        _forward_flow = lambda self, x_t, **kwargs: torch.ones_like(x_t) * 0.5
        generate_image = Bagel.generate_image

    dummy = DummyBagel()
    n_tokens, dim = 16, 4
    init_noise = torch.randn(n_tokens, dim)
    known = torch.randn(n_tokens, dim)
    mask = torch.zeros(n_tokens, 1)
    mask[:4] = 1.0

    out = dummy.generate_image(
        packed_text_ids=torch.zeros(2, dtype=torch.long),
        packed_text_indexes=torch.zeros(2, dtype=torch.long),
        packed_init_noises=init_noise.clone(),
        packed_vae_position_ids=torch.zeros(n_tokens, dtype=torch.long),
        packed_vae_token_indexes=torch.arange(n_tokens),
        packed_seqlens=torch.tensor([n_tokens + 2], dtype=torch.int),
        packed_position_ids=torch.zeros(n_tokens + 2, dtype=torch.long),
        packed_indexes=torch.arange(n_tokens + 2),
        past_key_values=None,
        key_values_lens=torch.tensor([0], dtype=torch.int),
        packed_key_value_indexes=torch.zeros(0, dtype=torch.long),
        num_timesteps=5,
        timestep_shift=1.0,
        inpaint_known_latent=known,
        inpaint_mask=mask,
    )[0]
    assert torch.allclose(out[4:], known[4:], atol=1e-6)
    assert not torch.allclose(out[:4], known[:4], atol=1e-3)


def test_latent_inpaint_mask_dilates_one_token_beyond_maxpool():
    from types import SimpleNamespace
    from utils import InterleaveInferencer

    dummy = SimpleNamespace(model=SimpleNamespace(latent_downsample=16))
    mask = Image.new('L', (128, 128), 0)
    # Single pixel at (32, 32) -> token (2, 2) in 8x8 grid
    mask.putpixel((32, 32), 255)
    dilated = InterleaveInferencer._build_latent_inpaint_mask(dummy, mask, (128, 128), mode='dilated')
    grid = dilated.reshape(8, 8)
    # 3x3 neighborhood around (2, 2) should be 1.0, outside should be 0.0
    assert grid[1:4, 1:4].min().item() == 1.0
    assert grid.sum().item() == 9.0


def test_p1_lora_and_mask_adapter_start_at_exact_identity(tmp_path):
    import torch
    from torch import nn
    from types import SimpleNamespace
    from p1_lora import attach_p1_adapters, load_p1_adapters, save_p1_adapters

    class FakeAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj_moe_gen = nn.Linear(16, 16)
            self.v_proj_moe_gen = nn.Linear(16, 16)
            self.o_proj_moe_gen = nn.Linear(16, 16, bias=False)
            self.q_proj = nn.Linear(16, 16)

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden_size = 16
            self.vae2llm = nn.Linear(4, 16)
            self.language_model = nn.Module()
            self.language_model.model = nn.Module()
            layer = nn.Module()
            layer.self_attn = FakeAttn()
            self.language_model.model.layers = nn.ModuleList([layer])

    fake_model = FakeModel()

    x = torch.randn(4, 16)
    base_out = fake_model.language_model.model.layers[0].self_attn.q_proj_moe_gen(x)
    params = attach_p1_adapters(fake_model, rank=4, alpha=8.0)
    assert len(params) == 6 + 4  # 3 LoRA pairs + 2 linear layers in MaskAdapter
    assert torch.allclose(fake_model.language_model.model.layers[0].self_attn.q_proj_moe_gen(x), base_out)
    assert torch.allclose(fake_model.mask_adapter(torch.ones(4, 1)), torch.zeros(4, 16))
    assert not fake_model.language_model.model.layers[0].self_attn.q_proj.weight.requires_grad

    ckpt = save_p1_adapters(fake_model, tmp_path / "p1.safetensors")
    loaded = load_p1_adapters(fake_model, ckpt, rank=4, alpha=8.0)
    assert loaded == len(params)
