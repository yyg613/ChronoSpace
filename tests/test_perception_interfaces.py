"""感知接口与适配器：人工结果、模拟结果、输入校验与待开发接口边界。"""

from __future__ import annotations

import numpy as np
import pytest

from chronospace.domain.enums import ObservationSource
from chronospace.perception.base import (
    FeatureExtractor,
    ImageRegion,
    ObjectDetector,
    SceneImage,
)
from chronospace.perception.manual_detector import ManualDetector
from chronospace.perception.mock_detector import MockDetector
from tests.support import make_object


def _scene() -> SceneImage:
    return SceneImage(rgb=np.zeros((48, 64, 3), dtype=np.uint8))


def test_manual_detector_returns_copies_of_manually_provided_results():
    detection = make_object("白色水杯", "cup", confidence=0.91)
    detector = ManualDetector([detection])
    assert isinstance(detector, ObjectDetector)
    first = detector.detect(_scene())
    second = detector.detect(_scene())
    assert first == [detection]
    assert first is not second
    assert first[0] is not detection
    # 修改返回值不能污染检测器内部状态。
    first[0] = make_object("被修改", "other")
    assert detector.detect(_scene()) == [detection]
    assert detector.algorithm_name == "manual-input-v0.1"


def test_mock_detector_is_explicit_demo_stub_and_requires_configured_results():
    detection = make_object("棕色钱包", "wallet", confidence=0.88)
    detector = MockDetector([detection])
    assert detector.is_mock is True
    assert "mock" in detector.algorithm_name and "demo" in detector.algorithm_name
    returned = detector.detect(SceneImage(rgb=np.full((20, 20, 3), 255, dtype=np.uint8)))
    assert returned == [detection]
    assert returned[0] is not detector.detect(_scene())[0]
    returned[0] = make_object("被修改", "other")
    assert detector.detect(_scene()) == [detection]
    with pytest.raises(ValueError, match="至少需要一条"):
        MockDetector([])


def test_mock_detector_does_not_claim_to_analyze_pixels():
    # 两种完全不同的图像得到完全相同的固定输出，说明它只是接口演示桩。
    detection = make_object("白色水杯", "cup")
    detector = MockDetector([detection])
    black = SceneImage(rgb=np.zeros((10, 10, 3), dtype=np.uint8))
    white = SceneImage(rgb=np.full((10, 10, 3), 255, dtype=np.uint8))
    assert detector.detect(black) == detector.detect(white) == [detection]


def test_scene_image_and_image_region_validate_shape_dtype_and_size():
    with pytest.raises(ValueError, match=r"\(H, W, 3\)"):
        SceneImage(rgb=np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        SceneImage(rgb=np.zeros((10, 10, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="宽高"):
        SceneImage(rgb=np.zeros((0, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match=r"\(H, W, 3\)"):
        ImageRegion(rgb=np.zeros((3, 3, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        ImageRegion(rgb=np.zeros((3, 3, 3), dtype=np.int32))
    region = ImageRegion(rgb=np.zeros((8, 9, 3), dtype=np.uint8), bounding_box=(0.1, 0.2, 0.8, 0.9))
    assert region.bounding_box == (0.1, 0.2, 0.8, 0.9)


def test_abstract_interfaces_are_not_silently_runnable():
    with pytest.raises(TypeError):
        ObjectDetector()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        FeatureExtractor()  # type: ignore[abstract]
    # 特征提取接口明确标记为待开发，不存在伪造的特征实现。
    assert FeatureExtractor.algorithm_name == "待开发"
    assert "NotImplementedError" in FeatureExtractor.extract.__doc__
    assert "待接入真实模型" in ObjectDetector.__doc__
    assert ObservationSource.DETECTOR.value == "detector"
