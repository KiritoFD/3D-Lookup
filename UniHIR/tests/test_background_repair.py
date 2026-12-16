import json

from PIL import Image, ImageChops, ImageDraw
import pytest

from background_repair import load_background_manifest, run_background_repair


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
