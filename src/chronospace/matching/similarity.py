"""特征向量相似度实现。"""

from __future__ import annotations

import numpy as np

from chronospace.matching.base import SimilarityCalculator


class InvalidFeatureVectorError(ValueError):
    """特征向量非法（非一维、为空、含非有限值、维度不一致或零向量）。"""


class CosineSimilarityCalculator(SimilarityCalculator):
    """余弦相似度：``dot(a, b) / (||a|| * ||b||)``，结果位于 [-1, 1]。

    仅计算几何相似度，不把结果解释为身份相同的概率。零向量没有方向，维数不一致
    无法逐维相乘，均明确抛出 ``InvalidFeatureVectorError``。
    """

    algorithm_name = "cosine-similarity-v0.1"

    @staticmethod
    def _as_vector(vector: object, name: str) -> np.ndarray:
        try:
            array = np.asarray(vector, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise InvalidFeatureVectorError(f"{name}必须为一维数值特征向量。") from exc
        if array.ndim != 1:
            raise InvalidFeatureVectorError(f"{name}必须为一维特征向量，当前维度为 {array.ndim}。")
        if array.size == 0:
            raise InvalidFeatureVectorError(f"{name}不能为空向量。")
        if not np.all(np.isfinite(array)):
            raise InvalidFeatureVectorError(f"{name}不能包含 NaN 或无穷大。")
        return array

    def calculate(self, first: np.ndarray, second: np.ndarray) -> float:
        """计算两个一维向量的余弦相似度。

        Args:
            first: 第一个一维数值特征向量。
            second: 第二个一维数值特征向量。

        Returns:
            余弦相似度，范围 [-1, 1]；正负号保留方向关系。

        Raises:
            InvalidFeatureVectorError: 输入不是一维、为空、含 NaN/无穷大、维度不一致，
                或任一向量为零向量（零向量没有方向，不能计算余弦相似度）。
        """

        left = self._as_vector(first, "第一个特征向量")
        right = self._as_vector(second, "第二个特征向量")
        if left.shape[0] != right.shape[0]:
            raise InvalidFeatureVectorError(
                f"特征向量维度不一致：第一个为 {left.shape[0]} 维，第二个为 {right.shape[0]} 维。"
            )
        left_norm = float(np.linalg.norm(left))
        right_norm = float(np.linalg.norm(right))
        if left_norm == 0.0:
            raise InvalidFeatureVectorError("无法计算余弦相似度：第一个特征向量为零向量。")
        if right_norm == 0.0:
            raise InvalidFeatureVectorError("无法计算余弦相似度：第二个特征向量为零向量。")
        score = float(np.dot(left, right) / (left_norm * right_norm))
        return float(np.clip(score, -1.0, 1.0))
