"""独立实验 SQLite 存储：原始预测/标注版本/修改历史只追加、不可覆盖。"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class ExperimentStore:
    """实验库（默认 ``experiments/vision_lab/lab.sqlite``），与主应用数据库完全分离。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.last_backup_path: Path | None = None
        self.schema_version = 2
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.db_path), timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _transaction(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _init_schema(self) -> None:
        # Task 004 升级保护：已有 Task 003 实验库在新增分割表之前先做 SQLite 一致性备份。
        existed = self.db_path.is_file() and self.db_path.stat().st_size > 0
        if existed:
            probe = sqlite3.connect(str(self.db_path))
            try:
                version = int(probe.execute("PRAGMA user_version").fetchone()[0])
                has_runs = probe.execute(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='runs'"
                ).fetchone()[0]
                run_count = 0
                if has_runs:
                    try:
                        run_count = int(probe.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
                    except sqlite3.DatabaseError:
                        run_count = 0
            finally:
                probe.close()
            if version < 2 and run_count > 0:
                self._backup_before_task004()

        connection = self._connect()
        try:
            connection.executescript(
                """
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS images (
                    image_key TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    width INTEGER NOT NULL CHECK (width > 0),
                    height INTEGER NOT NULL CHECK (height > 0),
                    is_demo INTEGER NOT NULL CHECK (is_demo IN (0, 1)),
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS vocabularies (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    rows_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    batch_id TEXT,
                    image_key TEXT NOT NULL,
                    image_sha256 TEXT NOT NULL,
                    is_demo INTEGER NOT NULL CHECK (is_demo IN (0, 1)),
                    config_id TEXT NOT NULL,
                    config_name TEXT NOT NULL,
                    vocabulary_name TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    vocabulary_json TEXT NOT NULL,
                    model_json TEXT NOT NULL,
                    diagnostics_json TEXT NOT NULL,
                    timing_json TEXT NOT NULL,
                    memory_json TEXT NOT NULL,
                    software_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_runs_image ON runs(image_key, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_runs_config ON runs(config_id, image_key);
                CREATE TABLE IF NOT EXISTS raw_predictions (
                    prediction_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    ordinal INTEGER NOT NULL,
                    category TEXT NOT NULL,
                    label TEXT NOT NULL,
                    raw_label TEXT NOT NULL,
                    bbox_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    nms_kept INTEGER NOT NULL CHECK (nms_kept IN (0, 1)),
                    included_in_final INTEGER NOT NULL CHECK (included_in_final IN (0, 1)),
                    suppressed_by_ordinal INTEGER,
                    nms_iou REAL,
                    attributes_json TEXT NOT NULL,
                    UNIQUE (run_id, ordinal)
                );
                CREATE INDEX IF NOT EXISTS idx_predictions_run ON raw_predictions(run_id, ordinal);

                CREATE TRIGGER IF NOT EXISTS runs_no_update
                BEFORE UPDATE ON runs
                BEGIN
                    SELECT RAISE(ABORT, '原始推理运行记录不可修改');
                END;
                CREATE TRIGGER IF NOT EXISTS runs_no_delete
                BEFORE DELETE ON runs
                BEGIN
                    SELECT RAISE(ABORT, '原始推理运行记录不可删除');
                END;
                CREATE TRIGGER IF NOT EXISTS predictions_no_update
                BEFORE UPDATE ON raw_predictions
                BEGIN
                    SELECT RAISE(ABORT, '模型原始预测不可修改');
                END;
                CREATE TRIGGER IF NOT EXISTS predictions_no_delete
                BEFORE DELETE ON raw_predictions
                BEGIN
                    SELECT RAISE(ABORT, '模型原始预测不可删除');
                END;

                CREATE TABLE IF NOT EXISTS annotation_revisions (
                    revision_id TEXT PRIMARY KEY,
                    image_key TEXT NOT NULL,
                    image_sha256 TEXT NOT NULL,
                    revision_number INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('draft', 'confirmed')),
                    confirmed_at TEXT,
                    source_run_id TEXT,
                    note TEXT NOT NULL DEFAULT '',
                    snapshot_json TEXT NOT NULL,
                    change_count INTEGER NOT NULL DEFAULT 0,
                    UNIQUE (image_key, revision_number)
                );
                CREATE INDEX IF NOT EXISTS idx_annotations_image ON annotation_revisions(image_key, revision_number DESC);
                CREATE TABLE IF NOT EXISTS annotation_history (
                    history_id TEXT PRIMARY KEY,
                    image_key TEXT NOT NULL,
                    revision_id TEXT NOT NULL REFERENCES annotation_revisions(revision_id),
                    revision_number INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    action TEXT NOT NULL,
                    box_id TEXT,
                    before_json TEXT,
                    after_json TEXT,
                    note TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_history_image ON annotation_history(image_key, revision_number);

                CREATE TRIGGER IF NOT EXISTS annotations_no_update
                BEFORE UPDATE ON annotation_revisions
                BEGIN
                    SELECT RAISE(ABORT, '标注版本不可覆盖修改');
                END;
                CREATE TRIGGER IF NOT EXISTS annotations_no_delete
                BEFORE DELETE ON annotation_revisions
                BEGIN
                    SELECT RAISE(ABORT, '标注版本不可删除');
                END;
                CREATE TRIGGER IF NOT EXISTS history_no_update
                BEFORE UPDATE ON annotation_history
                BEGIN
                    SELECT RAISE(ABORT, '人工修改历史不可修改');
                END;
                CREATE TRIGGER IF NOT EXISTS history_no_delete
                BEFORE DELETE ON annotation_history
                BEGIN
                    SELECT RAISE(ABORT, '人工修改历史不可删除');
                END;

                -- ============================ Task 004：实例分割、掩码与裁剪 ============================
                CREATE TABLE IF NOT EXISTS segmentations (
                    segmentation_id TEXT PRIMARY KEY,
                    image_key TEXT NOT NULL,
                    image_sha256 TEXT NOT NULL,
                    is_demo INTEGER NOT NULL CHECK (is_demo IN (0, 1)),
                    source TEXT NOT NULL,
                    run_id TEXT,
                    prediction_ordinal INTEGER,
                    prediction_id TEXT,
                    category TEXT NOT NULL,
                    label TEXT NOT NULL,
                    detection_confidence REAL,
                    detection_box_json TEXT,
                    box_prompt_json TEXT,
                    positive_points_json TEXT NOT NULL DEFAULT '[]',
                    negative_points_json TEXT NOT NULL DEFAULT '[]',
                    mask_bbox_json TEXT NOT NULL,
                    raw_mask_path TEXT NOT NULL,
                    raw_mask_sha256 TEXT NOT NULL,
                    width INTEGER NOT NULL CHECK (width > 0),
                    height INTEGER NOT NULL CHECK (height > 0),
                    mask_area_px INTEGER NOT NULL CHECK (mask_area_px >= 0),
                    predicted_iou REAL,
                    quality_scores_json TEXT NOT NULL DEFAULT '[]',
                    selected_mask_index INTEGER,
                    model_json TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    timing_json TEXT NOT NULL,
                    memory_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_segmentations_image ON segmentations(image_key, created_at);
                CREATE INDEX IF NOT EXISTS idx_segmentations_pred ON segmentations(run_id, prediction_ordinal);

                CREATE TRIGGER IF NOT EXISTS segmentations_no_update
                BEFORE UPDATE ON segmentations
                BEGIN
                    SELECT RAISE(ABORT, '模型分割掩码记录不可修改');
                END;
                CREATE TRIGGER IF NOT EXISTS segmentations_no_delete
                BEFORE DELETE ON segmentations
                BEGIN
                    SELECT RAISE(ABORT, '模型分割掩码记录不可删除');
                END;

                CREATE TABLE IF NOT EXISTS mask_revisions (
                    revision_id TEXT PRIMARY KEY,
                    mask_id TEXT NOT NULL,
                    image_key TEXT NOT NULL,
                    revision_number INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('draft', 'confirmed')),
                    confirmed_at TEXT,
                    active INTEGER NOT NULL CHECK (active IN (0, 1)),
                    segmentation_id TEXT NOT NULL REFERENCES segmentations(segmentation_id),
                    auto_segmentation_id TEXT,
                    category TEXT NOT NULL,
                    label TEXT NOT NULL,
                    box_json TEXT NOT NULL,
                    human_edited INTEGER NOT NULL CHECK (human_edited IN (0, 1)),
                    human_mask_path TEXT NOT NULL,
                    human_mask_sha256 TEXT NOT NULL,
                    crops_json TEXT NOT NULL DEFAULT '{}',
                    note TEXT NOT NULL DEFAULT '',
                    UNIQUE (mask_id, revision_number)
                );
                CREATE INDEX IF NOT EXISTS idx_mask_revisions_image ON mask_revisions(image_key, mask_id, revision_number DESC);
                CREATE INDEX IF NOT EXISTS idx_mask_revisions_mask ON mask_revisions(mask_id, revision_number DESC);

                CREATE TRIGGER IF NOT EXISTS mask_revisions_no_update
                BEFORE UPDATE ON mask_revisions
                BEGIN
                    SELECT RAISE(ABORT, '掩码版本不可覆盖修改');
                END;
                CREATE TRIGGER IF NOT EXISTS mask_revisions_no_delete
                BEFORE DELETE ON mask_revisions
                BEGIN
                    SELECT RAISE(ABORT, '掩码版本不可删除');
                END;

                CREATE TABLE IF NOT EXISTS mask_history (
                    history_id TEXT PRIMARY KEY,
                    image_key TEXT NOT NULL,
                    mask_id TEXT,
                    revision_id TEXT,
                    revision_number INTEGER,
                    created_at TEXT NOT NULL,
                    action TEXT NOT NULL,
                    before_json TEXT,
                    after_json TEXT,
                    note TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_mask_history_image ON mask_history(image_key, created_at);
                CREATE INDEX IF NOT EXISTS idx_mask_history_mask ON mask_history(mask_id, created_at);

                CREATE TRIGGER IF NOT EXISTS mask_history_no_update
                BEFORE UPDATE ON mask_history
                BEGIN
                    SELECT RAISE(ABORT, '分割修改历史不可修改');
                END;
                CREATE TRIGGER IF NOT EXISTS mask_history_no_delete
                BEFORE DELETE ON mask_history
                BEGIN
                    SELECT RAISE(ABORT, '分割修改历史不可删除');
                END;
                """
            )
            connection.execute("PRAGMA user_version = 2")
            connection.commit()
        finally:
            connection.close()

    def _backup_before_task004(self) -> Path:
        backup_dir = self.db_path.parent / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        target = backup_dir / f"lab_before_task004_{stamp}.sqlite"
        source = sqlite3.connect(str(self.db_path))
        destination = sqlite3.connect(str(target))
        try:
            source.backup(destination)
            check = destination.execute("PRAGMA integrity_check").fetchone()[0]
            if check != "ok":
                raise RuntimeError(f"Task 004 升级前备份校验失败：{check}")
        finally:
            destination.close()
            source.close()
        self.last_backup_path = target
        return target

    # ------------------------------------------------------------------ images
    def upsert_image(self, image: Mapping[str, Any]) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO images(image_key, name, sha256, width, height, is_demo, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(image_key) DO UPDATE SET
                    name=excluded.name, sha256=excluded.sha256, width=excluded.width,
                    height=excluded.height, is_demo=excluded.is_demo, updated_at=excluded.updated_at
                """,
                (
                    image["image_key"],
                    image["name"],
                    image["sha256"],
                    int(image["width"]),
                    int(image["height"]),
                    1 if image["is_demo"] else 0,
                    utc_now(),
                ),
            )

    def list_images(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM images ORDER BY image_key").fetchall()
            return [{**dict(row), "is_demo": bool(row["is_demo"])} for row in rows]
        finally:
            conn.close()

    # ------------------------------------------------------------ vocabularies
    def create_vocabulary(self, name: str, rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
        now = utc_now()
        vocab_id = f"custom-{uuid.uuid4().hex[:12]}"
        try:
            with self._transaction() as conn:
                conn.execute(
                    "INSERT INTO vocabularies(id, name, rows_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (vocab_id, name, _json(list(rows)), now, now),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"自定义词表名称“{name}”已存在") from exc
        return {"id": vocab_id, "name": name, "rows": list(rows), "created_at": now, "updated_at": now}

    def update_vocabulary(self, vocab_id: str, name: str, rows: Sequence[Mapping[str, str]]) -> None:
        if not vocab_id.startswith("custom-"):
            raise ValueError("内置词表不可更新，请另存为自定义词表")
        try:
            with self._transaction() as conn:
                cursor = conn.execute(
                    "UPDATE vocabularies SET name=?, rows_json=?, updated_at=? WHERE id=?",
                    (name, _json(list(rows)), utc_now(), vocab_id),
                )
                if cursor.rowcount != 1:
                    raise ValueError("自定义词表不存在")
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"自定义词表名称“{name}”已存在") from exc

    def delete_vocabulary(self, vocab_id: str) -> None:
        if not vocab_id.startswith("custom-"):
            raise ValueError("内置词表不可删除")
        with self._transaction() as conn:
            conn.execute("DELETE FROM vocabularies WHERE id=?", (vocab_id,))

    def list_custom_vocabularies(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT * FROM vocabularies ORDER BY name").fetchall()
            return [
                {
                    "id": row["id"],
                    "name": row["name"],
                    "rows": json.loads(row["rows_json"]),
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                }
                for row in rows
            ]
        finally:
            conn.close()

    # -------------------------------------------------------------------- runs
    def insert_run(self, run: Mapping[str, Any], raw_predictions: Sequence[Mapping[str, Any]]) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO runs(run_id, batch_id, image_key, image_sha256, is_demo, config_id,
                    config_name, vocabulary_name, config_json, vocabulary_json, model_json,
                    diagnostics_json, timing_json, memory_json, software_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run["run_id"],
                    run.get("batch_id"),
                    run["image_key"],
                    run["image_sha256"],
                    1 if run["is_demo"] else 0,
                    run["config_id"],
                    run["config_name"],
                    run["vocabulary_name"],
                    _json(run["config"]),
                    _json(run["vocabulary"]),
                    _json(run["model"]),
                    _json(run["diagnostics"]),
                    _json(run["timing"]),
                    _json(run["memory"]),
                    _json(run["software"]),
                    run["created_at"],
                ),
            )
            for ordinal, prediction in enumerate(raw_predictions):
                conn.execute(
                    """
                    INSERT INTO raw_predictions(prediction_id, run_id, ordinal, category, label,
                        raw_label, bbox_json, confidence, nms_kept, included_in_final,
                        suppressed_by_ordinal, nms_iou, attributes_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"{run['run_id']}:{ordinal}",
                        run["run_id"],
                        ordinal,
                        prediction["category"],
                        prediction["label"],
                        prediction.get("raw_label", ""),
                        _json(list(prediction["bounding_box"])),
                        float(prediction["confidence"]),
                        1 if prediction.get("nms_kept") else 0,
                        1 if prediction.get("included_in_final") else 0,
                        prediction.get("suppressed_by_ordinal"),
                        prediction.get("nms_iou"),
                        _json(prediction.get("attributes", {})),
                    ),
                )

    @staticmethod
    def _decode_run(row: sqlite3.Row, *, include_predictions: bool = False) -> dict[str, Any]:
        result = dict(row)
        result["is_demo"] = bool(result["is_demo"])
        for key in ("config_json", "vocabulary_json", "model_json", "diagnostics_json", "timing_json", "memory_json", "software_json"):
            result[key.removesuffix("_json")] = json.loads(result.pop(key))
        if include_predictions:
            result["raw_predictions"] = []
        return result

    def _predictions_for_run(self, conn: sqlite3.Connection, run_id: str) -> list[dict[str, Any]]:
        rows = conn.execute(
            "SELECT * FROM raw_predictions WHERE run_id=? ORDER BY ordinal", (run_id,)
        ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["bounding_box"] = json.loads(item.pop("bbox_json"))
            item["attributes"] = json.loads(item.pop("attributes_json"))
            item["nms_kept"] = bool(item["nms_kept"])
            item["included_in_final"] = bool(item["included_in_final"])
            result.append(item)
        return result

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if row is None:
                return None
            result = self._decode_run(row)
            result["raw_predictions"] = self._predictions_for_run(conn, run_id)
            return result
        finally:
            conn.close()

    def list_runs(self, image_key: str | None = None) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            if image_key is None:
                rows = conn.execute("SELECT * FROM runs ORDER BY created_at DESC, rowid DESC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM runs WHERE image_key=? ORDER BY created_at DESC, rowid DESC",
                    (image_key,),
                ).fetchall()
            return [self._decode_run(row) for row in rows]
        finally:
            conn.close()

    def get_raw_predictions(self, run_id: str, *, included_only: bool = False) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            if included_only:
                rows = conn.execute(
                    "SELECT * FROM raw_predictions WHERE run_id=? AND included_in_final=1 ORDER BY ordinal",
                    (run_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM raw_predictions WHERE run_id=? ORDER BY ordinal", (run_id,)
                ).fetchall()
            result: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["bounding_box"] = json.loads(item.pop("bbox_json"))
                item["attributes"] = json.loads(item.pop("attributes_json"))
                item["nms_kept"] = bool(item["nms_kept"])
                item["included_in_final"] = bool(item["included_in_final"])
                result.append(item)
            return result
        finally:
            conn.close()

    # -------------------------------------------------------------- annotation
    @staticmethod
    def _decode_annotation(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["snapshot"] = json.loads(result.pop("snapshot_json"))
        return result

    def save_annotation_revision(
        self,
        *,
        image_key: str,
        image_sha256: str,
        boxes: Sequence[Mapping[str, Any]],
        status: str,
        note: str = "",
        source_run_id: str | None = None,
        pending_changes: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        if status not in {"draft", "confirmed"}:
            raise ValueError("标注状态必须为 draft 或 confirmed")
        now = utc_now()
        revision_id = uuid.uuid4().hex
        with self._transaction(immediate=True) as conn:
            prev = conn.execute(
                "SELECT revision_number, status FROM annotation_revisions WHERE image_key=? ORDER BY revision_number DESC LIMIT 1",
                (image_key,),
            ).fetchone()
            next_number = 1 if prev is None else int(prev["revision_number"]) + 1
            prev_status = None if prev is None else str(prev["status"])
            conn.execute(
                """
                INSERT INTO annotation_revisions(revision_id, image_key, image_sha256, revision_number,
                    created_at, status, confirmed_at, source_run_id, note, snapshot_json, change_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    revision_id,
                    image_key,
                    image_sha256,
                    next_number,
                    now,
                    status,
                    now if status == "confirmed" else None,
                    source_run_id,
                    note.strip(),
                    _json(list(boxes)),
                    len(pending_changes),
                ),
            )

            def add_history(action: str, box_id: str | None, before: Any, after: Any) -> None:
                conn.execute(
                    """
                    INSERT INTO annotation_history(history_id, image_key, revision_id, revision_number,
                        created_at, action, box_id, before_json, after_json, note)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uuid.uuid4().hex,
                        image_key,
                        revision_id,
                        next_number,
                        now,
                        action,
                        box_id,
                        None if before is None else _json(before),
                        None if after is None else _json(after),
                        note.strip(),
                    ),
                )

            for change in pending_changes:
                add_history(
                    str(change["action"]),
                    change.get("box_id"),
                    change.get("before"),
                    change.get("after"),
                )
            if prev_status != status:
                add_history(
                    "status_change",
                    None,
                    {"status": prev_status or "unsaved"},
                    {"status": status},
                )
            if not pending_changes:
                add_history(
                    "save_revision",
                    None,
                    None,
                    {"status": status, "annotation_count": len(boxes)},
                )
        return {
            "revision_id": revision_id,
            "image_key": image_key,
            "revision_number": next_number,
            "status": status,
            "created_at": now,
            "confirmed_at": now if status == "confirmed" else None,
            "note": note.strip(),
            "snapshot": list(boxes),
            "source_run_id": source_run_id,
            "change_count": len(pending_changes),
        }

    def get_latest_annotation(self, image_key: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM annotation_revisions WHERE image_key=? ORDER BY revision_number DESC LIMIT 1",
                (image_key,),
            ).fetchone()
            return None if row is None else self._decode_annotation(row)
        finally:
            conn.close()

    def list_annotation_revisions(self, image_key: str | None = None) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            if image_key is None:
                rows = conn.execute(
                    "SELECT * FROM annotation_revisions ORDER BY image_key, revision_number DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM annotation_revisions WHERE image_key=? ORDER BY revision_number DESC",
                    (image_key,),
                ).fetchall()
            return [self._decode_annotation(row) for row in rows]
        finally:
            conn.close()

    def list_history(self, image_key: str | None = None) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            if image_key is None:
                rows = conn.execute(
                    "SELECT * FROM annotation_history ORDER BY created_at DESC, rowid DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM annotation_history WHERE image_key=? ORDER BY revision_number DESC, rowid DESC",
                    (image_key,),
                ).fetchall()
            result: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["before"] = None if item["before_json"] is None else json.loads(item["before_json"])
                item["after"] = None if item["after_json"] is None else json.loads(item["after_json"])
                item.pop("before_json")
                item.pop("after_json")
                result.append(item)
            return result
        finally:
            conn.close()

    def latest_annotations_by_image(self) -> dict[str, dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT a.* FROM annotation_revisions a
                JOIN (
                    SELECT image_key, MAX(revision_number) AS max_rev
                    FROM annotation_revisions GROUP BY image_key
                ) latest ON a.image_key=latest.image_key AND a.revision_number=latest.max_rev
                """
            ).fetchall()
            return {row["image_key"]: self._decode_annotation(row) for row in rows}
        finally:
            conn.close()

    # ---------------------------------------------- Task 004 segmentation
    @staticmethod
    def _decode_segmentation(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["is_demo"] = bool(item["is_demo"])
        for key in (
            "detection_box_json",
            "box_prompt_json",
            "positive_points_json",
            "negative_points_json",
            "mask_bbox_json",
            "quality_scores_json",
            "model_json",
            "params_json",
            "timing_json",
            "memory_json",
        ):
            if key not in item:
                continue
            value = item.pop(key)
            short = key.removesuffix("_json")
            item[short] = None if value is None else json.loads(value)
        return item

    def insert_segmentation(self, record: Mapping[str, Any]) -> None:
        """追加一条不可变的 SAM 原始推理记录（模型预测掩码，不覆盖旧记录）。"""

        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO segmentations(
                    segmentation_id, image_key, image_sha256, is_demo, source, run_id,
                    prediction_ordinal, prediction_id, category, label, detection_confidence,
                    detection_box_json, box_prompt_json, positive_points_json, negative_points_json,
                    mask_bbox_json, raw_mask_path, raw_mask_sha256, width, height, mask_area_px,
                    predicted_iou, quality_scores_json, selected_mask_index, model_json, params_json,
                    timing_json, memory_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["segmentation_id"],
                    record["image_key"],
                    record["image_sha256"],
                    1 if record["is_demo"] else 0,
                    record["source"],
                    record.get("run_id"),
                    record.get("prediction_ordinal"),
                    record.get("prediction_id"),
                    record["category"],
                    record["label"],
                    record.get("detection_confidence"),
                    _json(record["detection_box"]) if record.get("detection_box") is not None else None,
                    _json(record["box_prompt"]) if record.get("box_prompt") is not None else None,
                    _json(record.get("positive_points", [])),
                    _json(record.get("negative_points", [])),
                    _json(record["mask_bbox"]),
                    record["raw_mask_path"],
                    record["raw_mask_sha256"],
                    int(record["width"]),
                    int(record["height"]),
                    int(record["mask_area_px"]),
                    record.get("predicted_iou"),
                    _json(record.get("quality_scores", [])),
                    record.get("selected_mask_index"),
                    _json(record["model"]),
                    _json(record["params"]),
                    _json(record["timing"]),
                    _json(record["memory"]),
                    record["created_at"],
                ),
            )

    def get_segmentation(self, segmentation_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM segmentations WHERE segmentation_id=?", (segmentation_id,)
            ).fetchone()
            return None if row is None else self._decode_segmentation(row)
        finally:
            conn.close()

    def list_segmentations(self, image_key: str | None = None) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            if image_key is None:
                rows = conn.execute("SELECT * FROM segmentations ORDER BY created_at DESC, rowid DESC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM segmentations WHERE image_key=? ORDER BY created_at DESC, rowid DESC",
                    (image_key,),
                ).fetchall()
            return [self._decode_segmentation(row) for row in rows]
        finally:
            conn.close()

    @staticmethod
    def _decode_mask_revision(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["active"] = bool(item["active"])
        item["human_edited"] = bool(item["human_edited"])
        item["box"] = json.loads(item.pop("box_json"))
        item["crops"] = json.loads(item.pop("crops_json"))
        return item

    def save_mask_revision(
        self,
        *,
        mask_id: str,
        image_key: str,
        segmentation_id: str,
        auto_segmentation_id: str | None,
        category: str,
        label: str,
        box: Sequence[float],
        status: str,
        active: bool,
        human_edited: bool,
        human_mask_path: str,
        human_mask_sha256: str,
        crops: Mapping[str, Any],
        note: str = "",
        action: str = "save_mask_revision",
        before: Any = None,
        after: Any = None,
        revision_id: str | None = None,
    ) -> dict[str, Any]:
        """追加一个掩码版本与对应修改历史（旧版本/原始模型掩码不修改）。"""

        if status not in {"draft", "confirmed"}:
            raise ValueError("掩码版本状态必须为 draft 或 confirmed")
        if not active and status == "confirmed":
            status = "draft"
        now = utc_now()
        revision_id = revision_id or uuid.uuid4().hex
        with self._transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT MAX(revision_number) AS max_rev FROM mask_revisions WHERE mask_id=?",
                (mask_id,),
            ).fetchone()
            next_number = 1 if row is None or row["max_rev"] is None else int(row["max_rev"]) + 1
            conn.execute(
                """
                INSERT INTO mask_revisions(
                    revision_id, mask_id, image_key, revision_number, created_at, status,
                    confirmed_at, active, segmentation_id, auto_segmentation_id, category, label,
                    box_json, human_edited, human_mask_path, human_mask_sha256, crops_json, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    revision_id,
                    mask_id,
                    image_key,
                    next_number,
                    now,
                    status,
                    now if status == "confirmed" else None,
                    1 if active else 0,
                    segmentation_id,
                    auto_segmentation_id,
                    category,
                    label,
                    _json(list(box)),
                    1 if human_edited else 0,
                    human_mask_path,
                    human_mask_sha256,
                    _json(dict(crops)),
                    note.strip(),
                ),
            )
            conn.execute(
                """
                INSERT INTO mask_history(history_id, image_key, mask_id, revision_id, revision_number,
                    created_at, action, before_json, after_json, note)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uuid.uuid4().hex,
                    image_key,
                    mask_id,
                    revision_id,
                    next_number,
                    now,
                    action,
                    None if before is None else _json(before),
                    None if after is None else _json(after),
                    note.strip(),
                ),
            )
            row = conn.execute("SELECT * FROM mask_revisions WHERE revision_id=?", (revision_id,)).fetchone()
            return self._decode_mask_revision(row)

    def list_mask_revisions(self, image_key: str | None = None) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            if image_key is None:
                rows = conn.execute(
                    "SELECT * FROM mask_revisions ORDER BY image_key, mask_id, revision_number DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM mask_revisions WHERE image_key=? ORDER BY mask_id, revision_number DESC",
                    (image_key,),
                ).fetchall()
            return [self._decode_mask_revision(row) for row in rows]
        finally:
            conn.close()

    def get_latest_mask_revision(self, mask_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM mask_revisions WHERE mask_id=? ORDER BY revision_number DESC LIMIT 1",
                (mask_id,),
            ).fetchone()
            return None if row is None else self._decode_mask_revision(row)
        finally:
            conn.close()

    def latest_mask_revisions(self, image_key: str | None = None, *, active_only: bool = True) -> list[dict[str, Any]]:
        revisions = self.list_mask_revisions(image_key)
        latest_by_mask: dict[str, dict[str, Any]] = {}
        for revision in revisions:  # 已按 revision_number 降序
            latest_by_mask.setdefault(revision["mask_id"], revision)
        result = [rev for rev in latest_by_mask.values() if rev["active"] or not active_only]
        result.sort(key=lambda item: (item["created_at"], item["mask_id"]))
        return result

    def list_mask_history(self, image_key: str | None = None) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            if image_key is None:
                rows = conn.execute(
                    "SELECT * FROM mask_history ORDER BY created_at DESC, rowid DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM mask_history WHERE image_key=? ORDER BY created_at DESC, rowid DESC",
                    (image_key,),
                ).fetchall()
            result: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["before"] = None if item["before_json"] is None else json.loads(item["before_json"])
                item["after"] = None if item["after_json"] is None else json.loads(item["after_json"])
                item.pop("before_json")
                item.pop("after_json")
                result.append(item)
            return result
        finally:
            conn.close()
