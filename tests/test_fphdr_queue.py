"""Check the shared-GPU handoff without contacting a GPU, service or tmux."""
import hashlib
from unittest.mock import Mock

import pytest
from PIL import Image

from benchmarks.stele_joint_eval import fphdr_queue as queue
from benchmarks.stele_joint_eval.fphdr_handoff import check_page, sha


@pytest.fixture
def batch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ids = [f"p{i}" for i in range(490)]
    pages = queue.ROOT / "pages"
    pages.mkdir(parents=True)
    for pid in ids:
        (pages / pid).mkdir()
        queue.write(pages / pid / "stage12_done.json", {"page_id": pid, "n_det": 0})
        queue.write(pages / pid / "stage3_done.json", {"page_id": pid, "n_submit": 2})
    manifest = queue.ROOT / "inputs.json"
    queue.write(manifest, [{"page_id": pid} for pid in ids])
    queue.write(queue.ROOT / "dgl.verified.json", {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()})
    out = queue.ROOT / "image_inputs"
    out.mkdir()
    entries = []
    for pid in ids:
        (out / pid).mkdir()
        queue.write(out / pid / "page.json", {"page_id": pid})
        entries.append({"page_id": pid, "n_slots": 2, "sha256": sha(out / pid / "page.json")})
    queue.write(out / "index.json", {"pages": entries, "total":490, "verified":490, "slots":980})
    monkeypatch.setattr(queue, "inputs_active", lambda: False)
    monkeypatch.setattr(queue, "port_busy", lambda port: False)
    monkeypatch.setattr(queue, "free_mib", lambda gpu: 24000)
    return ids


def test_handoff_blocks_missing_page_and_missing_assets(batch, monkeypatch):
    with pytest.raises(RuntimeError, match="validation"):
        queue.render_guard(batch)
    check = Mock(return_value=True)
    monkeypatch.setattr(queue, "all_dgl_valid", check)
    queue.render_guard(batch)
    check.assert_called_once_with(batch)
    (queue.ROOT / "pages" / batch[-1] / "stage12_done.json").unlink()
    with pytest.raises(RuntimeError, match="not ready"):
        queue.render_guard(batch)
    check.assert_called_once()


def test_handoff_requires_quiet_service_and_verified_inputs(batch, monkeypatch):
    monkeypatch.setattr(queue, "all_dgl_valid", lambda ids: True)
    with monkeypatch.context() as patch:
        patch.setattr(queue, "inputs_active", lambda: True)
        with pytest.raises(RuntimeError, match="not ready"):
            queue.render_guard(batch)
    with monkeypatch.context() as patch:
        patch.setattr(queue, "port_busy", lambda port: True)
        with pytest.raises(RuntimeError, match="validation"):
            queue.render_guard(batch)
    with monkeypatch.context() as patch:
        patch.setattr(queue, "free_mib", lambda gpu: 1000)
        with pytest.raises(RuntimeError, match="validation"):
            queue.render_guard(batch)
    queue.write(queue.ROOT / "image_inputs/index.json", {"pages": [], "slots": 0})
    with pytest.raises(RuntimeError, match="not ready"):
        queue.render_guard(batch)


def test_serial_gate_even_with_backlog():
    assert not queue.ready_to_render({"dgl":490, "text":489, "verified":489})
    assert not queue.ready_to_render({"dgl":490, "text":490, "verified":489})
    assert queue.ready_to_render({"dgl":490, "text":490, "verified":490})


def test_verify_images_and_identity(tmp_path):
    page = tmp_path / "pages/test"
    (page / "stage1_boxes").mkdir(parents=True)
    (page / "stage2_dgl").mkdir()
    queue.write(page / "stage12_done.json", {"page_id": "test", "n_det": 0})
    queue.write(page / "stage1_boxes/det.json", {"page_id": "test", "width": 4, "height": 5, "detections": []})
    queue.write(page / "stage2_dgl/dgl_meta.json", {"seed": 42, "num_timesteps": 30})
    for name in ("stage1_boxes/input_norm.png", "stage2_dgl/dgl_mask.png", "stage2_dgl/dgl_draft.png"):
        Image.new("L", (4, 5)).save(page / name)
    assert queue.all_dgl_valid(["test"], tmp_path)
    Image.new("L", (4, 6)).save(page / "stage2_dgl/dgl_mask.png")
    assert not queue.all_dgl_valid(["test"], tmp_path)


def test_changed_service_is_never_signalled(monkeypatch):
    kill = Mock()
    monkeypatch.setattr(queue.os, "kill", kill)
    monkeypatch.setattr(queue, "owned_service", lambda *args: False)
    monkeypatch.setattr(queue, "free_mib", lambda gpu: 500)
    with pytest.raises(RuntimeError, match="identity"):
        queue.release_dgl({"pid": 123, "start": 456})
    kill.assert_not_called()


def test_changed_prompt_fails_verification(tmp_path):
    prompt = tmp_path / "conditions.json"
    queue.write(prompt, [{"prompt": "字"}])
    queue.write(tmp_path / "page.json", {"sha256": {prompt.name: sha(prompt)}})
    check_page(tmp_path)
    queue.write(prompt, [{"prompt": "替"}])
    with pytest.raises(ValueError, match="checksum"):
        check_page(tmp_path)
