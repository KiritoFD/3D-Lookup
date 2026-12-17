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
