"""项目统一的业务异常。

这些异常消息面向最终用户，使用中文说明失败原因；不包含密钥或用户隐私数据。
"""

from __future__ import annotations


class ChronoSpaceError(Exception):
    """ChronoSpace 业务异常基类。"""


class NotFoundError(ChronoSpaceError):
    """请求的空间、版本、观测或实体不存在。"""


class ConflictError(ChronoSpaceError):
    """请求与当前数据状态冲突。"""


class DuplicateSpaceError(ConflictError):
    """同一数据域内空间名称重复。"""


class DuplicateSnapshotError(ConflictError):
    """同一空间已保存过内容完全相同的照片。"""


class IdempotencyConflictError(ConflictError):
    """同一个提交令牌被用于不同的保存请求。"""


class ImmutableRecordError(ChronoSpaceError):
    """试图覆盖或删除不可变的历史记录。"""


class InvalidAssociationError(ChronoSpaceError):
    """人工关联操作不合法。"""


class ImageValidationError(ChronoSpaceError):
    """上传的图片无法通过格式、大小或完整性校验。"""


class DemoIsolationError(ChronoSpaceError):
    """演示数据与真实数据之间的隔离规则被破坏。"""


class ObservationImportError(ChronoSpaceError):
    """观测 JSON 校验失败，携带逐项中文错误信息。"""

    def __init__(self, errors: list[str]) -> None:
        self.errors: tuple[str, ...] = tuple(errors)
        joined = "；".join(self.errors) if self.errors else "未知格式错误"
        super().__init__(f"观测 JSON 校验失败：{joined}")
