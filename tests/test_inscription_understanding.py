from benchmarks.inscription_understanding.schema import (
    RegionAnalysisRecord,
    evaluate_predictions,
    parse_caption_json_to_records,
    parse_text_merge_to_records,
)


def test_parse_text_merge_and_evaluate():
    text = "这张古籍图像最终：<|box_start|>100,200,200,300,佛<|box_end|>"
    preds = parse_text_merge_to_records(text, image_size=(1000, 1000))
    assert len(preds) == 1
    assert preds[0].bbox == [100, 200, 200, 300]
    assert preds[0].character == "佛"

    gts = [RegionAnalysisRecord(bbox=[100, 200, 200, 300], character="佛", damage_type="字符破损")]
    metrics = evaluate_predictions(preds, gts)
    assert metrics["loc_f1"] == 1.0
    assert metrics["char_accuracy"] == 1.0


def test_parse_caption_json_supports_non_text_damage():
    raw = """```json
    [
      {"bbox": [120, 350, 180, 420], "character": "佛", "damage_type": "笔画缺损", "remaining_strokes": "右部竖画完整", "missing_strokes": "左部笔画残缺", "repair_instruction": "保留右部，仅补全左部"},
      {"bbox": [400, 100, 480, 160], "character": "", "damage_type": "裂纹", "remaining_strokes": "", "missing_strokes": "", "repair_instruction": "延续石面底纹"}
    ]
    ```"""
    records = parse_caption_json_to_records(raw)
    assert len(records) == 2
    assert records[0].character == "佛"
    assert records[1].damage_type == "裂纹"
    assert records[1].character == ""
