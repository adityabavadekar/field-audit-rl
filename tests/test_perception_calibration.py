"""Regression tests for runtime optical perception and realistic single-frame VLM emulation."""

from __future__ import annotations

import re

import numpy as np

from fieldaudit.sim.perception import (
    ObservedObject,
    _compose_description,
    _recognition_tier,
    format_perception_text,
    load_calibrated_templates,
)


def test_empty_scene_never_hallucinates_object_and_realistic_vlm_emulation() -> None:
    templates = load_calibrated_templates()
    empty_desc = _compose_description("adequate", 1.0, [], templates, rng=np.random.default_rng(7))
    assert "valve" not in empty_desc.lower()
    assert "camera" not in empty_desc.lower()

    dark_desc = _compose_description("very_dark", 1.0, [], templates, rng=np.random.default_rng(7))
    assert dark_desc == "Too dark to understand."

    # Recognition tier degrades with distance, occlusion, resolution, and spotlight periphery
    assert _recognition_tier(110.0, 1.0, 1.3, "adequate", "center") == "high"
    assert _recognition_tier(55.0, 0.8, 2.8, "adequate", "center") == "medium"
    assert _recognition_tier(36.0, 0.4, 5.0, "adequate", "center") == "low"
    assert _recognition_tier(20.0, 0.4, 6.0, "adequate", "center") is None
    assert _recognition_tier(50.0, 0.8, 4.6, "spotlight", "far-left") is None

    obj = ObservedObject(
        category="valve",
        position_zone="center",
        vertical_zone="mid-frame",
        true_distance_m=1.1,
        visibility_frac=1.0,
        angular_width_px=95.0,
        resolution_tier="high",
        appearance="grey vertical pipe topped with a red circular handwheel",
        short_desc="grey pipe stem with red handwheel",
        ocr_text="MV-425",
    )
    variants = {
        _compose_description("adequate", 1.0, [obj], templates, rng=np.random.default_rng(s))
        for s in range(12)
    }
    assert len(variants) >= 4
    for desc in variants:
        assert "camera" not in desc.lower()
        assert "red circular handwheel" in desc
        # Must never leak single-frame-unobservable functioning, dimensions, or motion
        for forbidden in ("open", "closed", "spinning", "stationary", "approaching", "moving away"):
            assert forbidden not in desc.lower()
        assert not re.search(r"~\d|\d+\.\d+\s*m|\d+%", desc)

    txt = format_perception_text(next(iter(variants)), [obj], templates)
    assert txt.startswith("description: ")
    assert "\nobjects:\n - valve (center " in txt
    assert "grey pipe stem with red handwheel; OCR: MV-425" in txt
    assert "lighting" not in txt.lower()

    assert _compose_description("adequate", 1.0, [obj], templates, rng=np.random.default_rng(42)) == _compose_description(
        "adequate", 1.0, [obj], templates, rng=np.random.default_rng(42)
    )
