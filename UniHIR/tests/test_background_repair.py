import json

from PIL import Image, ImageChops, ImageDraw
import pytest

from background_repair import BackgroundRepairTask, load_background_manifest, run_background_repair
from local_ar import ROIBox, ROIPlan, ROITask
from modeling.infer import AnnotationRenderer
from repair_planner import plan_joint_repairs, run_joint_repairs
from survey_background import _text_protection


def _manifest(tmp_path, *, protect_overlap=False):
    image_size = (96, 80)
    mask = Image.new('L', image_size, 0)
    ImageDraw.Draw(mask).rectangle((28, 28, 38, 38), fill=255)
    mask.save(tmp_path / 'damage.png')
    protection = Image.new('L', image_size, 0)
    if protect_overlap:
        ImageDraw.Draw(protection).rectangle((30, 30, 34, 34), fill=255)
    protection.save(tmp_path / 'text.png')
    manifest = {
        'status': 'approved',
        'image_size': list(image_size),
        'text_protection_mask': 'text.png',
        'tasks': [{
            'id': 'bg_0',
            'category': 'surface_loss',
            'instruction': '仅恢复石材底纹，不产生文字。',
            'mask': 'damage.png',
        }],
    }
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return image_size


def test_manifest_load_rejects_damage_mask_over_text(tmp_path):
    _manifest(tmp_path, protect_overlap=True)
    with pytest.raises(ValueError, match='overlaps protected text'):
        load_background_manifest(tmp_path / 'manifest.json', (96, 80))


def test_text_protection_detects_bright_rubbing_glyphs_on_dark_stone():
    image = Image.new('RGB', (96, 80), (20, 20, 20))
    draw = ImageDraw.Draw(image)
    draw.line((38, 20, 38, 60), fill=(240, 240, 240), width=6)
    protection = _text_protection(image)
    assert protection[40, 38] > 0
    assert protection[10, 10] == 0


def test_joint_planner_merges_adjacent_text_and_background_damage():
    box = ROIBox(120, 120, 160, 160, '甲')
    text_roi = ROITask('text_0', (1024, 512), (0, 0, 512, 512), (512, 512), (box,), (box,))
    text_plan = ROIPlan((1024, 512), (box,), (text_roi,), 'local', 1024)
    mask = Image.new('L', (512, 512), 0)
    ImageDraw.Draw(mask).rectangle((170, 130, 195, 155), fill=255)
    background = BackgroundRepairTask('bg_0', 'stain_noise', '修复字间污渍', (0, 0, 512, 512), (512, 512), mask, None)
    plan = plan_joint_repairs((1024, 512), text_plan, (background,), context=48)
    assert len(plan) == 1
    assert plan[0].repair_type == 'mixed'
    assert plan[0].text_roi_ids == ('text_0',)
    assert plan[0].background_task_ids == ('bg_0',)


def test_joint_executor_keeps_background_edit_mask_precise(tmp_path):
    image = Image.new('RGB', (1024, 512), (60, 60, 60))
    box = ROIBox(120, 120, 160, 160, '甲')
    text_roi = ROITask('text_0', image.size, (0, 0, 512, 512), (512, 512), (box,), (box,))
    text_plan = ROIPlan(image.size, (box,), (text_roi,), 'local', 1024)
    mask = Image.new('L', image.size, 0)
    ImageDraw.Draw(mask).rectangle((170, 130, 195, 155), fill=255)
    background = BackgroundRepairTask('bg_0', 'stain_noise', '清除字间污渍', (0, 0, 512, 512), (512, 512), mask.crop((0, 0, 512, 512)), None)
    protection = Image.new('L', image.size, 0)
    ImageDraw.Draw(protection).rectangle((300, 300, 340, 340), fill=255)
    original = image.copy()
    inferencer = FakeInferencer()
    composite, report = run_joint_repairs(
        inferencer, image, text_plan, (background,), protection,
        num_timesteps=50, seed=42, output_dir=tmp_path,
    )
    protected_delta = ImageChops.multiply(ImageChops.difference(original, composite).convert('L'), protection)
    assert protected_delta.getbbox() is None
    assert report[0]['repair_type'] == 'mixed'
    assert inferencer.calls[0]['instruction'].startswith('修复蓝色区域')


def test_manifest_loads_explicit_mask_and_text_protection(tmp_path):
    _manifest(tmp_path)
    tasks, protection = load_background_manifest(tmp_path / 'manifest.json', (96, 80))
    assert len(tasks) == 1
    assert tasks[0].category == 'surface_loss'
    assert tasks[0].mask.getbbox() is not None
    assert protection.getbbox() is None


class FakeInferencer:
    def __init__(self):
        self.calls = []
        self.anno_render = AnnotationRenderer()

    def run_ar_conditioned_image(self, condition, **kwargs):
        self.calls.append(kwargs)
        return Image.new('RGB', kwargs['generation_size'], (220, 120, 80))


@pytest.mark.parametrize('method', ['traditional', 'bagel_fixed', 'bagel_caption'])
def test_background_methods_preserve_every_text_protection_pixel(tmp_path, method):
    _manifest(tmp_path)
    tasks, protection = load_background_manifest(tmp_path / 'manifest.json', (96, 80))
    original = Image.new('RGB', (96, 80), (100, 110, 120))
    inferencer = FakeInferencer()
    result, _ = run_background_repair(
        inferencer,
        original,
        tasks,
        protection,
        method=method,
        output_dir=tmp_path / method,
        num_timesteps=50,
        seed=42,
    )
    changed = ImageChops.difference(result, original).convert('L')
    changed_protected = ImageChops.multiply(changed, protection)
    assert changed_protected.getbbox() is None
    if method == 'traditional':
        assert inferencer.calls == []
    else:
        assert len(inferencer.calls) == 1
        assert inferencer.calls[0]['instruction'].startswith('修复图1')
        assert ('区域说明' in inferencer.calls[0]['instruction']) == (method == 'bagel_caption')
