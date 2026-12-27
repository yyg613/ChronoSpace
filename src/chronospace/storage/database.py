"""数据库引擎、事务与历史不可变保护。"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, event, inspect
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from chronospace.errors import ImmutableRecordError
from chronospace.storage.models import (
    AssociationHistoryRow,
    Base,
    ChangeEventRow,
    DiffRunRow,
    EntityRow,
    EvidenceRow,
    ObservationRow,
    SnapshotRow,
    SpaceRow,
)

_HISTORY_ERROR_MESSAGE = (
    "历史记录只能追加，不能覆盖或删除：{action} {table} 被拒绝。"
    "请追加新版本、新事件或关联变更记录。"
)

# 观测只有身份关联字段可以调整；原始检测内容永远不可变。
_OBSERVATION_MUTABLE_FIELDS = {
    "entity_id",
    "matching_status",
    "matching_confidence",
    "matching_method",
    "matching_candidates",
}
# 变化事件只能被标记为被新推断取代；事件正文不可修改。
_EVENT_MUTABLE_FIELDS = {"is_active", "superseded_at"}
# 所有字段都不可变的历史表。
_IMMUTABLE_TABLE_MODELS = (
    SnapshotRow,
    EvidenceRow,
    AssociationHistoryRow,
)
_NO_DELETE_MODELS = (
    SpaceRow,
    SnapshotRow,
    ObservationRow,
    ChangeEventRow,
    EvidenceRow,
    AssociationHistoryRow,
)


def _immutable_error(table_name: str, action: str) -> ImmutableRecordError:
    return ImmutableRecordError(_HISTORY_ERROR_MESSAGE.format(action=action, table=table_name))


@event.listens_for(Session, "before_flush")
def _guard_history_immutability(session: Session, flush_context: object, instances: object) -> None:
    """在任何 flush 前检查历史表的 dirty/deleted 对象。

    这是应用层保护，与无公开更新/删除 API、数据库唯一约束共同构成防线。即使
    未来界面或脚本误改 ORM 对象，也不会静默覆盖历史。
    """

    for obj in session.deleted:
        if isinstance(obj, _NO_DELETE_MODELS):
            raise _immutable_error(obj.__tablename__, "删除")

    for obj in session.dirty:
        if not session.is_modified(obj, include_collections=False):
            continue
        if isinstance(obj, SnapshotRow):
            allowed: set[str] = set()
        elif isinstance(obj, EvidenceRow):
            allowed = set()
        elif isinstance(obj, AssociationHistoryRow):
            allowed = set()
        elif isinstance(obj, ObservationRow):
            allowed = _OBSERVATION_MUTABLE_FIELDS
        elif isinstance(obj, ChangeEventRow):
            allowed = _EVENT_MUTABLE_FIELDS
        else:
            continue
        state = inspect(obj)
        for attribute in state.attrs:
            if attribute.key not in allowed and attribute.history.has_changes():
                raise _immutable_error(obj.__tablename__, f"覆盖字段 {attribute.key}")


class Database:
    """SQLite 引擎封装。服务层通过 ``session_scope`` 获得自动提交/回滚的事务。"""

    def __init__(self, url: str) -> None:
        if not url.startswith("sqlite"):
            raise ValueError("ChronoSpace V0.1.0 仅支持 SQLite 本地数据库。")
        connect_args: dict[str, object] = {"check_same_thread": False, "timeout": 30}
        engine_kwargs: dict[str, object] = {"echo": False, "future": True, "connect_args": connect_args}
        if ":memory:" in url:
            engine_kwargs["poolclass"] = StaticPool
        self.engine: Engine = create_engine(url, **engine_kwargs)

        @event.listens_for(self.engine, "connect")
        def _enable_sqlite_foreign_keys(dbapi_connection: object, connection_record: object) -> None:
            cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        self.session_factory: sessionmaker[Session] = sessionmaker(
            bind=self.engine,
            expire_on_commit=False,
            autoflush=False,
        )

    def create_all(self) -> None:
        """按当前 ORM 模型创建缺失的表；V0.1 不包含迁移框架。"""

        Base.metadata.create_all(self.engine)

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """事务边界：正常退出提交，任何异常回滚并重新抛出。"""

        session = self.session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def dispose(self) -> None:
        """释放连接池；测试或脚本结束时调用。"""

        self.engine.dispose()


def check_sqlite_available(database: Database) -> bool:
    """供健康检查使用：数据库可执行简单查询时返回 True。"""

    try:
        with database.session_scope() as session:
            session.connection().exec_driver_sql("SELECT 1")
        return True
    except SQLAlchemyError:
        return False
