"""SQLAlchemy 2.x ORM 模型。

表结构是领域模型的持久化适配，不直接暴露给业务服务或界面。所有时间字段通过
``UTCDateTime`` 统一为带时区的 UTC；历史表附加唯一约束与不可变保护。
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class UTCDateTime(TypeDecorator[datetime]):
    """SQLite 不保存时区信息，这里在绑定与读取时统一转换并附加 UTC。"""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Any) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("写入数据库的时间必须包含时区信息")
        return value.astimezone(timezone.utc).replace(tzinfo=None)

    def process_result_value(self, value: datetime | None, dialect: Any) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class Base(DeclarativeBase):
    """ORM 声明式基类。"""


class SpaceRow(Base):
    """spaces：现实空间。"""

    __tablename__ = "spaces"
    __table_args__ = (UniqueConstraint("name", name="uq_spaces_name"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(String(80), nullable=False)
    description: Mapped[str] = mapped_column(String(500), nullable=False, default="")
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)


class EntityRow(Base):
    """entities：现实实体。同一空间允许多个同名同类别实体。"""

    __tablename__ = "entities"
    __table_args__ = (
        Index("ix_entities_space_name_category", "space_id", "name", "category"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    space_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("spaces.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    category: Mapped[str] = mapped_column(String(80), nullable=False)
    attributes: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    first_seen_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    last_seen_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)


class SnapshotRow(Base):
    """snapshots：场景版本。版本号、照片哈希、提交令牌都有唯一约束。"""

    __tablename__ = "snapshots"
    __table_args__ = (
        UniqueConstraint("space_id", "version_number", name="uq_snapshots_space_version"),
        UniqueConstraint("space_id", "image_sha256", name="uq_snapshots_space_image"),
        Index("ix_snapshots_space_captured", "space_id", "captured_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    space_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("spaces.id", ondelete="CASCADE"), nullable=False, index=True
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    image_path: Mapped[str] = mapped_column(String(500), nullable=False)
    image_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    captured_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    description: Mapped[str] = mapped_column(String(500), nullable=False, default="")
    view_type: Mapped[str] = mapped_column(String(16), nullable=False, default="fixed")
    view_id: Mapped[str] = mapped_column(String(80), nullable=False, default="desk-front")
    submission_token: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    submission_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)


class ObservationRow(Base):
    """observations：原始物体观测。身份关联字段允许人工修正，其余字段不可变。"""

    __tablename__ = "observations"
    __table_args__ = (
        Index("ix_observations_snapshot", "snapshot_id"),
        Index("ix_observations_entity_observed", "entity_id", "observed_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    snapshot_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("snapshots.id", ondelete="RESTRICT"), nullable=False
    )
    entity_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("entities.id", ondelete="RESTRICT"), nullable=True
    )
    label: Mapped[str] = mapped_column(String(120), nullable=False)
    category: Mapped[str] = mapped_column(String(80), nullable=False)
    attributes: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    bounding_box: Mapped[list[float]] = mapped_column(JSON, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    observed_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    matching_status: Mapped[str] = mapped_column(String(32), nullable=False)
    matching_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    matching_method: Mapped[str] = mapped_column(String(40), nullable=False, default="none")
    matching_candidates: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)


class ChangeEventRow(Base):
    """change_events：基线变化事件。非活动事件是保留的历史推断版本。"""

    __tablename__ = "change_events"
    __table_args__ = (
        Index(
            "ix_events_space_pair_active",
            "space_id",
            "previous_snapshot_id",
            "current_snapshot_id",
            "is_active",
        ),
        Index("ix_events_entity", "entity_id"),
        Index("ix_events_current", "current_snapshot_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    space_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("spaces.id", ondelete="CASCADE"), nullable=False
    )
    entity_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("entities.id", ondelete="RESTRICT"), nullable=False
    )
    previous_snapshot_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("snapshots.id", ondelete="RESTRICT"), nullable=True
    )
    current_snapshot_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("snapshots.id", ondelete="RESTRICT"), nullable=False
    )
    event_type: Mapped[str] = mapped_column(String(32), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    algorithm_version: Mapped[str] = mapped_column(String(80), nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    superseded_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)


class EvidenceRow(Base):
    """evidence：变化事件关联的原始图片证据。"""

    __tablename__ = "evidence"
    __table_args__ = (Index("ix_evidence_event", "change_event_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    change_event_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("change_events.id", ondelete="RESTRICT"), nullable=False
    )
    snapshot_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("snapshots.id", ondelete="RESTRICT"), nullable=False
    )
    observation_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    image_path: Mapped[str] = mapped_column(String(500), nullable=False)
    bounding_box: Mapped[list[float] | None] = mapped_column(JSON, nullable=True)
    role: Mapped[str] = mapped_column(String(40), nullable=False, default="current")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)


class AssociationHistoryRow(Base):
    """observation_association_history：关联变更的追加式审计记录。"""

    __tablename__ = "observation_association_history"
    __table_args__ = (
        Index("ix_association_history_observation", "observation_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    observation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("observations.id", ondelete="RESTRICT"), nullable=False
    )
    previous_entity_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    new_entity_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    previous_status: Mapped[str] = mapped_column(String(32), nullable=False)
    new_status: Mapped[str] = mapped_column(String(32), nullable=False)
    previous_method: Mapped[str] = mapped_column(String(40), nullable=False)
    new_method: Mapped[str] = mapped_column(String(40), nullable=False)
    previous_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    new_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    reason: Mapped[str] = mapped_column(String(300), nullable=False, default="")
    actor: Mapped[str] = mapped_column(String(40), nullable=False, default="user")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)


class DiffRunRow(Base):
    """diff_runs：记录已经计算过的版本对。

    某些版本对可能暂时没有任何变化事件（例如全部观测尚未关联身份）。仍然记录
    该版本对，才能在人工确认身份后找到它并重新计算；``pair_key`` 防止重复登记。
    """

    __tablename__ = "diff_runs"
    __table_args__ = (
        Index("ix_diff_runs_space_current", "space_id", "current_snapshot_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    pair_key: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    space_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("spaces.id", ondelete="CASCADE"), nullable=False
    )
    previous_snapshot_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("snapshots.id", ondelete="RESTRICT"), nullable=True
    )
    current_snapshot_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("snapshots.id", ondelete="RESTRICT"), nullable=False
    )
    computed_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    algorithm_version: Mapped[str] = mapped_column(String(80), nullable=False)
