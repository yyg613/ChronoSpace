"""模拟检测器：仅用于接口演示与测试，不产生真实识别结果。"""

from __future__ import annotations

from collections.abc import Sequence

from chronospace.perception.base import ObjectDetector, SceneImage
from chronospace.perception.schema import DetectedObject


class MockDetector(ObjectDetector):
    """固定输出的模拟检测器。

    它不读取图片，也不运行任何模型；只是把预先配置的检测列表原样返回。
    所有由它产生的数据必须明确标记为演示/测试数据，禁止在生产流程中当作真实
    识别结果展示。需要真实识别时请实现并注入新的 ``ObjectDetector``。
    """

    algorithm_name = "mock-demo-v0.1"
    is_mock = True

    def __init__(self, detections: Sequence[DetectedObject]) -> None:
        if not detections:
            raise ValueError("MockDetector 至少需要一条预置的模拟检测结果")
        self._detections = tuple(item.model_copy(deep=True) for item in detections)

    def detect(self, scene: SceneImage) -> list[DetectedObject]:
        """忽略图片，返回预置的固定检测结果副本。

        Args:
            scene: 场景图片；模拟检测器不分析其内容。

        Returns:
            预置检测结果的深拷贝；这些结果不代表算法真实识别能力。
        """

        del scene
        return [item.model_copy(deep=True) for item in self._detections]
