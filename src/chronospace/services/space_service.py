"""空间管理用例。"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from sqlalchemy.exc import IntegrityError

from chronospace.config.settings import Settings
from chronospace.domain.space import Space
from chronospace.errors import DuplicateSpaceError, NotFoundError
from chronospace.storage.database import Database
from chronospace.storage.repositories import Repositories
from chronospace.utils.logger import get_logger
from chronospace.utils.time import utc_now


class SpaceService:
    """创建、列出与读取现实空间。当前版本不提供删除空间或清空历史的操作。"""

    def __init__(self, database: Database, settings: Settings) -> None:
        self.database = database
        self.settings = settings
        self._logger = get_logger("space_service")

    def create_space(self, name: str, description: str = "") -> Space:
        """在当前数据域创建一个空间；真实域与演示域使用不同数据库文件。

        Args:
            name: 空间名称，去除首尾空白后在当前数据域内唯一。
            description: 可选的文字说明。

        Returns:
            新建的 ``Space``。

        Raises:
            DuplicateSpaceError: 名称已存在。
            ConflictError: 名称或描述格式不合法（由领域校验或显式检查抛出）。
        """

        if not isinstance(name, str):
            raise DuplicateSpaceError("空间名称必须为文本。")
        cleaned_name = name.strip()
        if not cleaned_name:
            raise DuplicateSpaceError("空间名称不能为空。")
        if len(cleaned_name) > 80:
            raise DuplicateSpaceError("空间名称不能超过 80 个字符。")
        if description is None:
            description = ""
        if not isinstance(description, str):
            raise DuplicateSpaceError("空间描述必须为文本。")
        cleaned_description = description.strip()
        if len(cleaned_description) > 500:
            raise DuplicateSpaceError("空间描述不能超过 500 个字符。")
        now = utc_now()
        try:
            with self.database.session_scope() as session:
                repos = Repositories(session)
                if repos.spaces.get_by_name(cleaned_name) is not None:
                    raise DuplicateSpaceError(
                        f"空间名称“{cleaned_name}”已存在，请直接在侧边栏选择该空间。"
                    )
                space = Space(
                    name=cleaned_name,
                    description=cleaned_description,
                    is_demo=self.settings.is_demo,
                    created_at=now,
                    updated_at=now,
                )
                repos.spaces.add(space)
                session.flush()
        except IntegrityError as exc:
            raise DuplicateSpaceError(
                f"空间名称“{cleaned_name}”已存在，请直接选择该空间。"
            ) from exc
        self._logger.info("创建空间：id=%s is_demo=%s", space.id, space.is_demo)
        return space

    def list_spaces(self) -> tuple[Space, ...]:
        """按创建时间列出当前数据域的全部空间。"""

        with self.database.session_scope() as session:
            return tuple(Repositories(session).spaces.list())

    def get_space(self, space_id: UUID) -> Space:
        """读取空间；不存在时抛出中文业务异常。"""

        with self.database.session_scope() as session:
            space = Repositories(session).spaces.get(space_id)
        if space is None:
            raise NotFoundError("所选空间不存在，可能已被移除或属于其他数据域。")
        return space

    def touch_updated_at(self, space_id: UUID) -> datetime:
        """记录空间元数据更新时间；不改变任何历史记录。"""

        now = utc_now()
        with self.database.session_scope() as session:
            repos = Repositories(session)
            space = repos.spaces.get(space_id)
            if space is None:
                raise NotFoundError("所选空间不存在。")
            repos.spaces.update_metadata(
                space.model_copy(update={"updated_at": now})
            )
        return now
