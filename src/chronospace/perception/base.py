"""感知算法接口。

所有接口都只依赖标准类型、NumPy 与领域对象；实现可独立替换，不绑定模型厂商。
V0.1.0 不包含真实视觉模型：``FeatureExtractor`` 明确标记为待开发；``ObjectDetector``
只提供人工结果与模拟结果两个适配器，不声称进行了自动识别。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from chronospace.perception.schema import DetectedObject


@dataclass(frozen=True)
class SceneImage:
    """检测器输入：一张 RGB 场景图片。

    Attributes:
        rgb: 形状为 ``(H, W, 3)``、类型为 ``uint8`` 的 RGB 数组。
        path: 可选的本地图片路径，仅用于日志定位，不要求实现读取该路径。
    """

    rgb: np.ndarray
    path: Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.rgb, np.ndarray) or self.rgb.ndim != 3 or self.rgb.shape[2] != 3:
            raise ValueError("SceneImage.rgb 必须是形状为 (H, W, 3) 的 RGB 数组")
        if self.rgb.dtype != np.uint8:
            raise ValueError("SceneImage.rgb 的数据类型必须为 uint8")
        if self.rgb.shape[0] == 0 or self.rgb.shape[1] == 0:
            raise ValueError("SceneImage.rgb 的宽高必须大于 0")


@dataclass(frozen=True)
class ImageRegion:
    """特征提取器输入：整张图片或按归一化检测框裁剪后的物体区域。

    Attributes:
        rgb: 形状为 ``(H, W, 3)``、类型为 ``uint8`` 的 RGB 数组。
        bounding_box: 若提供，表示该区域在原图中的归一化检测框
            ``[x_min, y_min, x_max, y_max]``；若为 None，则输入为整张图片。
    """

    rgb: np.ndarray
    bounding_box: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.rgb, np.ndarray) or self.rgb.ndim != 3 or self.rgb.shape[2] != 3:
            raise ValueError("ImageRegion.rgb 必须是形状为 (H, W, 3) 的 RGB 数组")
        if self.rgb.dtype != np.uint8:
            raise ValueError("ImageRegion.rgb 的数据类型必须为 uint8")


class ObjectDetector(ABC):
    """目标检测/多模态识别接口（待接入真实模型）。

    输入一张场景图片，输出检测结果列表。未来可在此实现目标检测、开放词汇检测
    或多模态大模型适配器；当前 V0.1.0 未绑定任何在线或本地大模型。
    实现必须返回带归一化检测框的 ``DetectedObject``，不得伪造置信度。
    """

    algorithm_name: str = "待实现"

    @abstractmethod
    def detect(self, scene: SceneImage) -> list[DetectedObject]:
        """识别场景图片中的物体。

        Args:
            scene: RGB 场景图片。

        Returns:
            检测结果列表；每项检测框使用 ``[x_min, y_min, x_max, y_max]`` 归一化坐标。

        Raises:
            NotImplementedError: 算法尚未实现时。
        """

        raise NotImplementedError


class FeatureExtractor(ABC):
    """物体特征提取接口（V0.1.0 待开发）。

    输入整图或裁剪区域，输出一维数值特征向量，供未来的跨时间实体匹配与相似度
    计算使用。当前版本不包含任何特征模型实现，调用方不得假设有可用特征。
    """

    algorithm_name: str = "待开发"

    @abstractmethod
    def extract(self, region: ImageRegion) -> np.ndarray:
        """提取物体的特征向量。

        Args:
            region: RGB 图片区域及可选的归一化检测框。

        Returns:
            一维浮点特征向量；具体维度由实现定义。

        Raises:
            NotImplementedError: 算法尚未实现时。
        """

        raise NotImplementedError
