"""人工结果适配器：把用户录入的检测结果包装成 ObjectDetector。"""

from __future__ import annotations

from collections.abc import Sequence

from chronospace.perception.base import ObjectDetector, SceneImage
from chronospace.perception.schema import DetectedObject


class ManualDetector(ObjectDetector):
    """人工录入检测器。

    它不分析图片，只原样返回调用方在构造时给出的检测结果。这保证“人工录入”与
    “自动识别”有清晰来源边界，也便于未来把界面输入替换为真实检测器。
    """

    algorithm_name = "manual-input-v0.1"

    def __init__(self, detections: Sequence[DetectedObject] | None = None) -> None:
        self._detections: tuple[DetectedObject, ...] = tuple(detections or ())

    def detect(self, scene: SceneImage) -> list[DetectedObject]:
        """忽略图片内容，返回人工提供的检测结果副本。

        Args:
            scene: 场景图片；人工录入模式不使用其像素内容。

        Returns:
            人工录入结果的深拷贝列表，调用方修改返回值不会污染检测器内部状态。
        """

        del scene
        return [item.model_copy(deep=True) for item in self._detections]
