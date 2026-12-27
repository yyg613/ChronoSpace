"""感知层：观测结果 Schema 与可替换的检测/特征提取接口。"""

from chronospace.perception.base import FeatureExtractor, ImageRegion, ObjectDetector, SceneImage
from chronospace.perception.manual_detector import ManualDetector
from chronospace.perception.mock_detector import MockDetector
from chronospace.perception.schema import (
    DetectedObject,
    ObservationImportPayload,
    parse_observations_json,
)

__all__ = [
    "DetectedObject",
    "FeatureExtractor",
    "ImageRegion",
    "ManualDetector",
    "MockDetector",
    "ObjectDetector",
    "ObservationImportPayload",
    "SceneImage",
    "parse_observations_json",
]
