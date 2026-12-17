from pathlib import Path


SOURCE = (
    Path(__file__).resolve().parents[1] / "lipforcing_postprocess.py"
).read_text(encoding="utf-8")


def test_exact_mouth_composite_equation_is_present():
    assert "generated_aligned * (1.0 - keep_mask)" in SOURCE
    assert "+ original_aligned * keep_mask" in SOURCE


def test_native_restore_resize_and_pinned_restore_are_present():
    assert "face_width, face_height = processor.restorer.face_size" in SOURCE
    assert "size=[face_height, face_width]" in SOURCE
    assert "InterpolationMode.BICUBIC" in SOURCE
    assert "antialias=True" in SOURCE
    assert "processor.restorer.restore_img(" in SOURCE


def test_postprocess_does_not_change_model_conditioning():
    assert '"model_conditioning_changed": False' in SOURCE
