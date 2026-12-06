"""LangGraph checkpoint saver backed by Sopel's database."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from sqlalchemy import delete, select
from sqlalchemy.engine import Engine

from sopel_ai.db.schema import ai_checkpoint_writes, ai_checkpoints


class SopelCheckpointSaver(BaseCheckpointSaver[str]):
    """Persist LangGraph checkpoints in the bot's existing SQL database."""

    def __init__(self, engine: Engine) -> None:
        super().__init__()
        self._engine = engine

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)

        with self._engine.connect() as connection:
            statement = select(ai_checkpoints).where(
                ai_checkpoints.c.thread_id == thread_id,
                ai_checkpoints.c.checkpoint_ns == checkpoint_ns,
            )
            if checkpoint_id:
                statement = statement.where(ai_checkpoints.c.checkpoint_id == checkpoint_id)
            else:
                statement = statement.order_by(ai_checkpoints.c.checkpoint_id.desc()).limit(1)
            row = connection.execute(statement).fetchone()
            if row is None:
                return None
            writes = connection.execute(
                select(ai_checkpoint_writes)
                .where(
                    ai_checkpoint_writes.c.thread_id == thread_id,
                    ai_checkpoint_writes.c.checkpoint_ns == checkpoint_ns,
                    ai_checkpoint_writes.c.checkpoint_id == row.checkpoint_id,
                )
                .order_by(
                    ai_checkpoint_writes.c.task_path,
                    ai_checkpoint_writes.c.task_id,
                    ai_checkpoint_writes.c.idx,
                )
            ).fetchall()

        return self._to_tuple(row, config, writes)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        thread_id = config["configurable"]["thread_id"] if config is not None else None
        checkpoint_ns = config["configurable"].get("checkpoint_ns") if config is not None else None
        before_id = get_checkpoint_id(before) if before is not None else None
        before_thread = before["configurable"]["thread_id"] if before is not None else None
        before_ns = before["configurable"].get("checkpoint_ns", "") if before is not None else None

        with self._engine.connect() as connection:
            statement = select(ai_checkpoints)
            if thread_id is not None:
                statement = statement.where(ai_checkpoints.c.thread_id == thread_id)
            if checkpoint_ns is not None:
                statement = statement.where(ai_checkpoints.c.checkpoint_ns == checkpoint_ns)
            statement = statement.order_by(
                ai_checkpoints.c.thread_id,
                ai_checkpoints.c.checkpoint_ns,
                ai_checkpoints.c.checkpoint_id.desc(),
            )
            rows = connection.execute(statement).fetchall()

        yielded = 0
        for row in rows:
            if (
                before_id is not None
                and row.thread_id == before_thread
                and row.checkpoint_ns == before_ns
                and row.checkpoint_id >= before_id
            ):
                continue
            metadata = self.serde.loads_typed((str(row.metadata_type), bytes(row.metadata)))
            if filter and any(metadata.get(key) != value for key, value in filter.items()):
                continue
            with self._engine.connect() as connection:
                writes = connection.execute(
                    select(ai_checkpoint_writes)
                    .where(
                        ai_checkpoint_writes.c.thread_id == row.thread_id,
                        ai_checkpoint_writes.c.checkpoint_ns == row.checkpoint_ns,
                        ai_checkpoint_writes.c.checkpoint_id == row.checkpoint_id,
                    )
                    .order_by(
                        ai_checkpoint_writes.c.task_path,
                        ai_checkpoint_writes.c.task_id,
                        ai_checkpoint_writes.c.idx,
                    )
                ).fetchall()
            base_config: RunnableConfig = (
                config if config is not None else {"configurable": {"thread_id": row.thread_id}}
            )
            yield self._to_tuple(row, base_config, writes)
            yielded += 1
            if limit is not None and yielded >= limit:
                break

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        del new_versions
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = checkpoint["id"]
        parent_id = config["configurable"].get("checkpoint_id")
        stored_metadata = get_checkpoint_metadata(config, metadata)
        checkpoint_type, checkpoint_blob = self.serde.dumps_typed(checkpoint)
        metadata_type, metadata_blob = self.serde.dumps_typed(stored_metadata)

        with self._engine.begin() as connection:
            connection.execute(
                delete(ai_checkpoints).where(
                    ai_checkpoints.c.thread_id == thread_id,
                    ai_checkpoints.c.checkpoint_ns == checkpoint_ns,
                    ai_checkpoints.c.checkpoint_id == checkpoint_id,
                )
            )
            connection.execute(
                ai_checkpoints.insert().values(
                    thread_id=thread_id,
                    checkpoint_ns=checkpoint_ns,
                    checkpoint_id=checkpoint_id,
                    parent_checkpoint_id=parent_id,
                    type=checkpoint_type,
                    checkpoint=checkpoint_blob,
                    metadata_type=metadata_type,
                    metadata=metadata_blob,
                )
            )

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]

        with self._engine.begin() as connection:
            for index, (channel, value) in enumerate(writes):
                effective_index = WRITES_IDX_MAP.get(channel, index)
                key = (
                    ai_checkpoint_writes.c.thread_id == thread_id,
                    ai_checkpoint_writes.c.checkpoint_ns == checkpoint_ns,
                    ai_checkpoint_writes.c.checkpoint_id == checkpoint_id,
                    ai_checkpoint_writes.c.task_id == task_id,
                    ai_checkpoint_writes.c.task_path == task_path,
                    ai_checkpoint_writes.c.idx == effective_index,
                )
                exists = connection.execute(
                    select(ai_checkpoint_writes.c.idx).where(*key)
                ).fetchone()
                if exists is not None and effective_index >= 0:
                    continue
                connection.execute(delete(ai_checkpoint_writes).where(*key))
                value_type, value_blob = self.serde.dumps_typed(value)
                connection.execute(
                    ai_checkpoint_writes.insert().values(
                        thread_id=thread_id,
                        checkpoint_ns=checkpoint_ns,
                        checkpoint_id=checkpoint_id,
                        task_id=task_id,
                        idx=effective_index,
                        task_path=task_path,
                        channel=channel,
                        type=value_type,
                        blob=value_blob,
                    )
                )

    def delete_thread(self, thread_id: str) -> None:
        with self._engine.begin() as connection:
            connection.execute(
                delete(ai_checkpoint_writes).where(ai_checkpoint_writes.c.thread_id == thread_id)
            )
            connection.execute(
                delete(ai_checkpoints).where(ai_checkpoints.c.thread_id == thread_id)
            )

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)

    def _to_tuple(
        self,
        row: Any,
        config: RunnableConfig,
        writes: Sequence[Any],
    ) -> CheckpointTuple:
        checkpoint = self.serde.loads_typed((str(row.type), bytes(row.checkpoint)))
        metadata = self.serde.loads_typed((str(row.metadata_type), bytes(row.metadata)))
        configurable = {
            **config.get("configurable", {}),
            "thread_id": row.thread_id,
            "checkpoint_ns": row.checkpoint_ns,
            "checkpoint_id": row.checkpoint_id,
        }
        parent: RunnableConfig | None = None
        if row.parent_checkpoint_id:
            parent = {
                "configurable": {
                    "thread_id": row.thread_id,
                    "checkpoint_ns": row.checkpoint_ns,
                    "checkpoint_id": row.parent_checkpoint_id,
                }
            }
        pending = [
            (
                write.task_id,
                write.channel,
                self.serde.loads_typed((str(write.type), bytes(write.blob))),
            )
            for write in writes
        ]
        return CheckpointTuple(
            config={**config, "configurable": configurable},
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent,
            pending_writes=pending,
        )
