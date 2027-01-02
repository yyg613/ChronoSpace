"""识别词表：内置词表、自定义词表编辑校验与颜色/提示词生成（纯逻辑）。"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from chronospace.vision.taxonomy import (
    EXTENDED_TARGET_CLASSES,
    TARGET_CLASSES,
    TargetClass,
)

ORIGINAL_VOCAB_ID = "original"
EXTENDED_VOCAB_ID = "extended"
ORIGINAL_VOCAB_NAME = "原始词表（8类）"
EXTENDED_VOCAB_NAME = "扩展词表（14类）"

_CATEGORY_RE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
_PROMPT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9'\- ]*$")
_FALLBACK_PALETTE = (
    "#1D4ED8",
    "#0F766E",
    "#B45309",
    "#7C3AED",
    "#B91C1C",
    "#0369A1",
    "#92400E",
    "#475569",
    "#0E7490",
    "#BE185D",
    "#4338CA",
    "#15803D",
    "#A16207",
    "#C2410C",
)


class VocabularyValidationError(ValueError):
    """词表编辑校验失败，携带逐项中文错误。"""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("；".join(errors))


@dataclass(frozen=True)
class VocabEntry:
    category: str
    label: str
    prompt: str


@dataclass(frozen=True)
class VocabularySpec:
    vocab_id: str
    name: str
    entries: tuple[VocabEntry, ...]
    builtin: bool = False

    @property
    def text_prompt(self) -> str:
        return ". ".join(entry.prompt for entry in self.entries) + "."

    def to_targets(self) -> tuple[TargetClass, ...]:
        return targets_from_entries(self.entries)

    def to_rows(self) -> list[dict[str, str]]:
        return [
            {"category": entry.category, "label": entry.label, "prompt": entry.prompt}
            for entry in self.entries
        ]

    def to_storage_rows(self) -> list[dict[str, str]]:
        return self.to_rows()


def _builtin_target_map() -> dict[str, TargetClass]:
    return {target.category: target for target in EXTENDED_TARGET_CLASSES}


def color_for_category(category: str) -> str:
    builtin = _builtin_target_map().get(category)
    if builtin is not None:
        return builtin.color
    digest = hashlib.sha1(category.encode("utf-8")).hexdigest()
    return _FALLBACK_PALETTE[int(digest[:8], 16) % len(_FALLBACK_PALETTE)]


def _target_from_entry(entry: VocabEntry) -> TargetClass:
    builtin = _builtin_target_map().get(entry.category)
    aliases: tuple[str, ...] = ()
    if builtin is not None and builtin.prompt.casefold() == entry.prompt.casefold():
        aliases = builtin.aliases
    return TargetClass(
        category=entry.category,
        label=entry.label,
        prompt=entry.prompt,
        aliases=aliases,
        color=color_for_category(entry.category),
    )


def targets_from_entries(entries: Iterable[VocabEntry]) -> tuple[TargetClass, ...]:
    targets = tuple(_target_from_entry(entry) for entry in entries)
    if not targets:
        raise VocabularyValidationError(["识别词表至少需要一个类别"])
    return targets


def _builtin_spec(vocab_id: str, name: str, targets: tuple[TargetClass, ...]) -> VocabularySpec:
    return VocabularySpec(
        vocab_id=vocab_id,
        name=name,
        entries=tuple(VocabEntry(t.category, t.label, t.prompt) for t in targets),
        builtin=True,
    )


def builtin_vocabularies() -> tuple[VocabularySpec, ...]:
    return (
        _builtin_spec(ORIGINAL_VOCAB_ID, ORIGINAL_VOCAB_NAME, TARGET_CLASSES),
        _builtin_spec(EXTENDED_VOCAB_ID, EXTENDED_VOCAB_NAME, EXTENDED_TARGET_CLASSES),
    )


def builtin_vocabulary(vocab_id: str) -> VocabularySpec | None:
    for spec in builtin_vocabularies():
        if spec.vocab_id == vocab_id:
            return spec
    return None


def parse_editor_rows(rows: Iterable[Mapping[str, object]]) -> tuple[VocabEntry, ...]:
    """校验并规范化词表编辑器的行；空行忽略，错误时抛出中文异常。"""

    entries: list[VocabEntry] = []
    errors: list[str] = []
    seen_categories: dict[str, int] = {}
    seen_prompts: dict[str, int] = {}

    def clean(value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, float) and math.isnan(value):
            return ""
        return str(value).strip()

    for row_index, row in enumerate(rows, start=1):
        if not isinstance(row, Mapping):
            errors.append(f"第 {row_index} 行格式无效")
            continue
        category = clean(row.get("category", "")).lower()
        label = clean(row.get("label", ""))
        prompt_raw = clean(row.get("prompt", ""))
        if not category and not label and not prompt_raw:
            continue
        row_errors: list[str] = []
        if not _CATEGORY_RE.fullmatch(category):
            row_errors.append(
                f"第 {row_index} 行类别代码“{category or '空'}”无效：需以小写字母开头，仅含小写字母、数字、下划线，最长 40 字符"
            )
        if not label:
            row_errors.append(f"第 {row_index} 行中文名称不能为空")
        elif len(label) > 60 or "\n" in label:
            row_errors.append(f"第 {row_index} 行中文名称需为 1–60 个字符且不能换行")
        prompt = re.sub(r"\s+", " ", prompt_raw).strip().lower()
        if not prompt:
            row_errors.append(f"第 {row_index} 行英文提示词不能为空")
        elif len(prompt) > 80 or not _PROMPT_RE.fullmatch(prompt):
            row_errors.append(
                f"第 {row_index} 行英文提示词“{prompt_raw}”无效：需为 1–80 个英文/数字/空格/连字符/撇号，不能含句点等标点"
            )
        if category and category in seen_categories:
            row_errors.append(f"第 {row_index} 行类别代码“{category}”与第 {seen_categories[category]} 行重复")
        if prompt and prompt in seen_prompts:
            row_errors.append(f"第 {row_index} 行英文提示词“{prompt}”与第 {seen_prompts[prompt]} 行重复")
        if row_errors:
            errors.extend(row_errors)
            continue
        seen_categories[category] = row_index
        seen_prompts[prompt] = row_index
        entries.append(VocabEntry(category=category, label=label, prompt=prompt))
    if not entries and not errors:
        errors.append("识别词表至少需要一个类别")
    if errors:
        raise VocabularyValidationError(errors)
    return tuple(entries)


def make_vocabulary_spec(
    vocab_id: str, name: str, entries: tuple[VocabEntry, ...], *, builtin: bool = False
) -> VocabularySpec:
    name = name.strip()
    if not name or len(name) > 80:
        raise VocabularyValidationError(["词表名称需为 1–80 个字符"])
    if not entries:
        raise VocabularyValidationError(["识别词表至少需要一个类别"])
    return VocabularySpec(vocab_id=vocab_id, name=name, entries=tuple(entries), builtin=builtin)
