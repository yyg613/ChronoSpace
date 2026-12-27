"""领域枚举。

枚举值使用稳定的英文代码写入数据库；中文展示名由界面层映射，避免把展示文案
耦合进持久化数据。
"""

from __future__ import annotations

from enum import StrEnum


class ObservationSource(StrEnum):
    """观测记录的来源，用于区分人工录入、JSON 导入、演示数据与未来检测器。"""

    MANUAL = "manual"
    JSON_IMPORT = "json_import"
    DEMO = "demo"
    DETECTOR = "detector"


class MatchingStatus(StrEnum):
    """观测与实体之间的身份关联状态。"""

    PENDING = "pending"
    MATCHED = "matched"
    NEW_ENTITY = "new_entity"
    AMBIGUOUS = "ambiguous"
    UNMATCHED = "unmatched"
    DEFERRED = "deferred"
    MANUAL_CONFIRMED = "manual_confirmed"


class MatchingMethod(StrEnum):
    """身份关联结论的来源，算法推断与人工判断明确区分。"""

    NONE = "none"
    BASELINE_RULE = "baseline_rule"
    BASELINE_NEW_ENTITY = "baseline_new_entity"
    MANUAL = "manual"


class ChangeEventType(StrEnum):
    """两个版本之间的变化事件类型。"""

    FIRST_OBSERVED = "first_observed"
    MOVED = "moved"
    UNCHANGED = "unchanged"
    NOT_OBSERVED = "not_observed"
    REAPPEARED = "reappeared"
    UNCERTAIN = "uncertain"


class EventSource(StrEnum):
    """变化事件的来源。V0.1 只有可解释的基线规则。"""

    RULE_BASELINE = "rule_baseline"


class ViewType(StrEnum):
    """拍摄视角类型；只有相同固定机位的版本之间才比较归一化画面位置。"""

    FIXED = "fixed"
    FREE = "free"
