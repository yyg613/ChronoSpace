"""优先检测类别、模型提示词、中文标签映射与 ``DetectedObject`` 转换。

这里全部是确定性的后处理规则，不调用模型、不访问网络。Grounding DINO 的输出
短语可能带冠词、复数或同义表达（例如 ``a coffee cup``），因此先做规范化再按
最长别名匹配到规范化类别。无法映射的短语不会被猜测为其他类别，而是记录为
未映射诊断信息。
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from pydantic import ValidationError

from chronospace.domain.observation import MIN_BOX_SIDE
from chronospace.perception.schema import DetectedObject


@dataclass(frozen=True)
class TargetClass:
    """一个规范化的目标类别。

    Attributes:
        category: 与 ChronoSpace 现有观测一致的稳定英文类别代码。
        label: 写入 ``DetectedObject.label`` 的中文名称。
        prompt: 送入 Grounding DINO 的英文主提示短语。
        aliases: 模型可能返回的英文同义短语（不进入提示词，只用于后处理映射）。
        color: 绘制检测框时使用的十六进制颜色。
    """

    category: str
    label: str
    prompt: str
    aliases: tuple[str, ...]
    color: str


# 顺序即默认文本提示词的顺序，也对应任务要求的优先类别。
TARGET_CLASSES: tuple[TargetClass, ...] = (
    TargetClass(
        category="cup",
        label="水杯",
        prompt="cup",
        aliases=("cups", "mug", "mugs", "coffee cup", "teacup", "tea cup", "drinking cup"),
        color="#1D4ED8",
    ),
    TargetClass(
        category="keyboard",
        label="键盘",
        prompt="keyboard",
        aliases=("keyboards", "computer keyboard", "typing keyboard"),
        color="#0F766E",
    ),
    TargetClass(
        category="mouse",
        label="鼠标",
        prompt="mouse",
        aliases=("mice", "computer mouse", "wireless mouse", "pc mouse"),
        color="#B45309",
    ),
    TargetClass(
        category="phone",
        label="手机",
        prompt="cell phone",
        aliases=(
            "cellphone",
            "cell phones",
            "cellphones",
            "phone",
            "phones",
            "smartphone",
            "smartphones",
            "smart phone",
            "smart phones",
            "mobile phone",
            "mobile phones",
        ),
        color="#7C3AED",
    ),
    TargetClass(
        category="book",
        label="书本",
        prompt="book",
        aliases=("books", "notebook", "notebooks", "textbook", "textbooks", "paperback"),
        color="#B91C1C",
    ),
    TargetClass(
        category="bottle",
        label="瓶子",
        prompt="bottle",
        aliases=(
            "bottles",
            "water bottle",
            "water bottles",
            "plastic bottle",
            "plastic bottles",
            "glass bottle",
            "glass bottles",
        ),
        color="#0369A1",
    ),
    TargetClass(
        category="wallet",
        label="钱包",
        prompt="wallet",
        aliases=("wallets", "purse", "purses", "billfold", "leather wallet"),
        color="#92400E",
    ),
    TargetClass(
        category="keys",
        label="钥匙串",
        prompt="keys",
        aliases=(
            "key",
            "keychain",
            "keychains",
            "key chain",
            "key ring",
            "keyring",
            "key set",
            "set of keys",
            "bunch of keys",
        ),
        color="#475569",
    ),
)

DEFAULT_TEXT_PROMPT: str = ". ".join(target.prompt for target in TARGET_CLASSES) + "."

# Task 003 扩展类别：在原有八类之后追加，原有 TARGET_CLASSES / DEFAULT_TEXT_PROMPT
# 保持 Task 002 的语义不变，实验平台可显式选用扩展词表或自定义词表。
EXTRA_TARGET_CLASSES: tuple[TargetClass, ...] = (
    TargetClass(
        category="glasses",
        label="眼镜",
        prompt="glasses",
        aliases=("eyeglasses", "spectacles", "eyewear", "pair of glasses", "eyeglass"),
        color="#0E7490",
    ),
    TargetClass(
        category="earbuds_case",
        label="耳机盒",
        prompt="earbuds case",
        aliases=(
            "earbud case",
            "earphone case",
            "earphones case",
            "headphone case",
            "charging case",
            "earbud charging case",
            "earbuds charging case",
            "wireless earbuds case",
            "airpods case",
        ),
        color="#BE185D",
    ),
    TargetClass(
        category="laptop",
        label="笔记本电脑",
        prompt="laptop",
        aliases=("laptops", "laptop computer", "notebook computer", "portable computer", "laptop pc"),
        color="#4338CA",
    ),
    TargetClass(
        category="monitor",
        label="显示器",
        prompt="monitor",
        aliases=("monitors", "computer monitor", "display", "computer screen", "desktop monitor"),
        color="#15803D",
    ),
    TargetClass(
        category="cable",
        label="线缆",
        prompt="cable",
        aliases=("cables", "wire", "wires", "cord", "power cord", "usb cable", "charging cable"),
        color="#A16207",
    ),
    TargetClass(
        category="speaker",
        label="音箱",
        prompt="speaker",
        aliases=("speakers", "bluetooth speaker", "loudspeaker", "soundbar", "sound bar"),
        color="#C2410C",
    ),
)

EXTENDED_TARGET_CLASSES: tuple[TargetClass, ...] = TARGET_CLASSES + EXTRA_TARGET_CLASSES
EXTENDED_TEXT_PROMPT: str = ". ".join(target.prompt for target in EXTENDED_TARGET_CLASSES) + "."


def build_text_prompt(target_classes: Sequence[TargetClass]) -> str:
    """按目标顺序生成 Grounding DINO 的英文提示词（以句点分隔）。"""

    targets = tuple(target_classes)
    if not targets:
        raise ValueError("target_classes 不能为空")
    return ". ".join(target.prompt.strip() for target in targets) + "."


def normalize_label_text(value: str) -> str:
    """规范化模型返回的英文短语：NFKC、小写、下划线转空格、去标点并折叠空白。"""

    if not isinstance(value, str):
        raise TypeError("raw_label 必须为字符串")
    text = unicodedata.normalize("NFKC", value).casefold()
    text = text.replace("_", " ")
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _build_alias_table(target_classes: Sequence[TargetClass]) -> dict[str, TargetClass]:
    table: dict[str, TargetClass] = {}
    for target in target_classes:
        for term in (target.prompt, *target.aliases):
            normalized = normalize_label_text(term)
            if not normalized:
                continue
            existing = table.get(normalized)
            if existing is not None and existing.category != target.category:
                raise ValueError(
                    f"类别别名冲突：{term!r} 同时映射到 {existing.category} 与 {target.category}"
                )
            table[normalized] = target
    return table


_DEFAULT_ALIAS_TABLE: dict[str, TargetClass] = _build_alias_table(TARGET_CLASSES)
_DEFAULT_ALIASES_BY_LENGTH: tuple[tuple[str, TargetClass], ...] = tuple(
    sorted(_DEFAULT_ALIAS_TABLE.items(), key=lambda item: (-len(item[0]), item[0]))
)


def match_target(
    raw_label: str,
    target_classes: Sequence[TargetClass] | None = None,
) -> TargetClass | None:
    """把模型输出短语映射到规范化目标类别；无法可靠映射时返回 ``None``。

    先尝试完整短语精确匹配；否则按最长别名做词边界包含匹配（例如
    ``"a white coffee cup on desk"`` → ``cup``）。不会把未出现的目标类别作为
    默认值，也不会把未知短语强行归类。
    """

    normalized = normalize_label_text(raw_label)
    if not normalized:
        return None
    if target_classes is None:
        alias_table = _DEFAULT_ALIAS_TABLE
        aliases_by_length = _DEFAULT_ALIASES_BY_LENGTH
    else:
        alias_table = _build_alias_table(target_classes)
        aliases_by_length = tuple(
            sorted(alias_table.items(), key=lambda item: (-len(item[0]), item[0]))
        )
    exact = alias_table.get(normalized)
    if exact is not None:
        return exact
    for term, target in aliases_by_length:
        if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", normalized):
            return target
    return None


@dataclass(frozen=True)
class ConversionOutcome:
    """原始模型预测转换为 ChronoSpace 观测格式的结果与诊断计数。"""

    detections: tuple[DetectedObject, ...]
    unmapped_labels: tuple[str, ...]
    skipped_unmapped: int
    skipped_invalid: int
    truncated: int


def _clamp_unit(value: float) -> float:
    return min(1.0, max(0.0, value))


def convert_predictions(
    predictions: Iterable[tuple[str, float, Sequence[float]]],
    *,
    max_detections: int | None = 50,
    target_classes: Sequence[TargetClass] | None = None,
    target_hints: Sequence[TargetClass | None] | None = None,
) -> ConversionOutcome:
    """把模型后处理预测转换为严格校验过的 ``DetectedObject`` 列表。

    Args:
        predictions: 可迭代的 ``(raw_label, score, [x1, y1, x2, y2])``；坐标是
            已经按原图宽高归一化的左上/右下角（像素框由检测器在调用前换算）。
        max_detections: 按置信度降序保留的最大检测数；``None`` 表示不截断。
        target_classes: 可选自定义目标类别表；默认使用八类桌面目标。
        target_hints: 可选、与 ``predictions`` 逐项对齐的类别结论。Grounding DINO
            的原始短语可能跨越多个类别（例如 ``"cell phone wallet"``），检测器会
            依据各目标提示词的 token 概率给出类别结论；一旦提供该参数，就以它为准，
            其中 ``None`` 表示“该预测不应映射到任何类别”，不再按短语别名回退。

    Returns:
        ``ConversionOutcome``。检测框被裁剪到 ``[0, 1]`` 并转为归一化坐标；
        宽或高小于 ``MIN_BOX_SIDE`` 的退化框被丢弃并计数；未知标签不猜测类别，
        记录在 ``unmapped_labels``。输出列表按置信度降序排序。
    """

    if max_detections is not None and (
        isinstance(max_detections, bool) or not isinstance(max_detections, int) or max_detections < 1
    ):
        raise ValueError("max_detections 必须为正整数或 None")
    targets = TARGET_CLASSES if target_classes is None else target_classes
    allowed_categories = {target.category for target in targets}
    prediction_list = list(predictions)
    if target_hints is not None and len(target_hints) != len(prediction_list):
        raise ValueError("target_hints 必须与 predictions 逐项一一对应")
    kept: list[tuple[TargetClass, DetectedObject]] = []
    unmapped: list[str] = []
    skipped_invalid = 0
    for index, (raw_label, score, box) in enumerate(prediction_list):
        raw_text = raw_label if isinstance(raw_label, str) else str(raw_label)
        if target_hints is None:
            target = match_target(raw_text, targets)
        else:
            hint = target_hints[index]
            target = hint if hint is not None and hint.category in allowed_categories else None
        if target is None:
            unmapped.append(raw_text.strip() or "<空标签>")
            continue
        try:
            if isinstance(score, bool):
                raise TypeError("布尔值不是置信度")
            # Python float/int 与 NumPy 标量都可通过 float() 转换；字符串等对象拒绝。
            if not hasattr(score, "__float__"):
                raise TypeError("置信度必须为数值")
            numeric_score = float(score)
            values = [float(value) for value in box]
        except (TypeError, ValueError):
            skipped_invalid += 1
            continue
        if len(values) != 4 or not all(math.isfinite(value) for value in values):
            skipped_invalid += 1
            continue
        if not math.isfinite(numeric_score) or numeric_score < 0.0 or numeric_score > 1.0:
            skipped_invalid += 1
            continue
        x_min, y_min, x_max, y_max = (_clamp_unit(value) for value in values)
        if x_max - x_min < MIN_BOX_SIDE or y_max - y_min < MIN_BOX_SIDE:
            skipped_invalid += 1
            continue
        attributes: dict[str, object] = {"raw_label": raw_text.strip()}
        try:
            detected = DetectedObject(
                label=target.label,
                category=target.category,
                attributes=attributes,
                bounding_box=[x_min, y_min, x_max, y_max],
                confidence=numeric_score,
            )
        except ValidationError:
            skipped_invalid += 1
            continue
        kept.append((target, detected))

    kept.sort(key=lambda item: (-item[1].confidence, item[1].category, item[1].bounding_box))
    if max_detections is None:
        truncated = 0
        selected = tuple(item[1] for item in kept)
    else:
        truncated = max(0, len(kept) - max_detections)
        selected = tuple(item[1] for item in kept[:max_detections])
    return ConversionOutcome(
        detections=selected,
        unmapped_labels=tuple(unmapped),
        skipped_unmapped=len(unmapped),
        skipped_invalid=skipped_invalid,
        truncated=truncated,
    )
