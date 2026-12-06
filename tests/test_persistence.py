"""Unit tests for langcomp.persistence (checkpointer, managed_checkpointer, async_checkpointer)."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from langcomp import async_checkpointer, checkpointer, managed_checkpointer


def test_checkpointer_memory_warns_and_validation_errors() -> None:
    with pytest.warns(UserWarning, match="in-memory checkpointer"):
        saver = checkpointer("memory")
    assert saver is not None

    with pytest.raises(ValueError, match="does not accept"):
        checkpointer("memory", path="bad.db")

    with pytest.raises(ValueError, match="requires 'path'"):
        checkpointer("sqlite")

    with pytest.raises(ValueError, match="non-empty 'path'"):
        checkpointer("sqlite", path="   ")

    with pytest.raises(ValueError, match="does not accept 'conn_string'"):
        checkpointer("sqlite", path=":memory:", conn_string="postgresql://localhost/db")

    with pytest.raises(ValueError, match="requires 'conn_string'"):
        checkpointer("postgres")

    with pytest.raises(ValueError, match="does not accept 'path'"):
        checkpointer("postgres", path="x.db", conn_string="postgresql://localhost/db")

    with pytest.raises(ValueError, match="unknown checkpointer kind"):
        checkpointer("redis")


def test_managed_checkpointer_memory_and_missing_optional_deps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.warns(UserWarning, match="in-memory checkpointer"):
        with managed_checkpointer("memory") as saver:
            assert saver is not None

    monkeypatch.setitem(sys.modules, "langgraph.checkpoint.sqlite", None)  # type: ignore[arg-type]
    with pytest.raises(ImportError, match="langcomp\\[sqlite\\]"):
        with managed_checkpointer("sqlite", path=":memory:"):
            pass

    monkeypatch.setitem(sys.modules, "langgraph.checkpoint.postgres", None)  # type: ignore[arg-type]
    with pytest.warns(UserWarning, match="sslmode"):
        with pytest.raises(ImportError, match="langcomp\\[postgres\\]"):
            with managed_checkpointer("postgres", conn_string="postgresql://user:pw@db.example.com/app"):
                pass


async def test_async_checkpointer_memory_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.warns(UserWarning, match="in-memory checkpointer"):
        async with async_checkpointer("memory") as saver:
            assert saver is not None

    monkeypatch.setitem(sys.modules, "langgraph.checkpoint.sqlite.aio", None)  # type: ignore[arg-type]
    with pytest.raises(ImportError, match="langcomp\\[sqlite\\]"):
        async with async_checkpointer("sqlite", path=":memory:"):
            pass

    with pytest.raises(ValueError, match="unknown checkpointer kind"):
        async with async_checkpointer("unknown"):
            pass


async def test_sqlite_checkpointers_file_wal_managed_and_async(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "checkpoints.sqlite"
    saver: Any = checkpointer("sqlite", path=db_file)
    try:
        assert db_file.exists()
        assert hasattr(saver, "close")
        journal_row = saver.conn.execute("PRAGMA journal_mode;").fetchone()
        assert journal_row is not None
        assert str(journal_row[0]).lower() == "wal"
    finally:
        saver.close()

    managed_file = tmp_path / "managed.sqlite"
    with managed_checkpointer("sqlite", path=managed_file) as m_saver:
        assert m_saver is not None
        assert managed_file.exists()

    async_file = tmp_path / "async.sqlite"
    async with async_checkpointer("sqlite", path=async_file) as a_saver:
        assert a_saver is not None
        assert async_file.exists()


async def test_postgres_and_setup_error_teardown_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. SQLite setup() failure closes the SQLite connection so the file is not leaked/locked.
    broken_db = tmp_path / "broken.db"

    class FakeBrokenSqliteSaver:
        def __init__(self, conn: Any) -> None:
            self.conn = conn

        def setup(self) -> None:
            raise RuntimeError("sqlite setup boom")

    fake_sqlite_mod = types.ModuleType("langgraph.checkpoint.sqlite")
    fake_sqlite_mod.SqliteSaver = FakeBrokenSqliteSaver  # type: ignore[attr-defined]
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "langgraph.checkpoint.sqlite", fake_sqlite_mod)
        with pytest.raises(RuntimeError, match="sqlite setup boom"):
            checkpointer("sqlite", path=broken_db)
    assert broken_db.exists()
    broken_db.unlink()
    assert not broken_db.exists()

    # 2. Postgres missing-dep ImportError in checkpointer()
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "langgraph.checkpoint.postgres", None)  # type: ignore[arg-type]
        with pytest.raises(ImportError, match="langcomp\\[postgres\\]"):
            checkpointer("postgres", conn_string="postgresql://localhost/testdb")

    # 3. Mocked Postgres sync, setup-failure teardown, pooled managed, fallback managed, and async paths.
    created_conns: list[Any] = []
    created_pools: list[Any] = []
    fallback_events: list[str] = []
    fail_setup = False
    dict_row_sentinel = object()

    class FakePgConn:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class FakeConnectionCls[T]:
        @classmethod
        def connect(cls, uri: str, **kwargs: Any) -> FakePgConn:
            del uri, kwargs
            conn = FakePgConn()
            created_conns.append(conn)
            return conn

    class FakePool[T]:
        def __init__(self, *, conninfo: str, kwargs: dict[str, Any], open: bool) -> None:
            self.conninfo = conninfo
            self.kwargs = kwargs
            self.open = open
            self.closed = False
            created_pools.append(self)

        def __enter__(self) -> FakePool[T]:
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            del exc_type, exc, tb
            self.closed = True

    class FakePostgresSaver:
        def __init__(self, conn_or_pool: Any) -> None:
            self.conn_or_pool = conn_or_pool
            self.setup_called = False

        def setup(self) -> None:
            if fail_setup:
                raise RuntimeError("pg setup boom")
            self.setup_called = True

        @classmethod
        def from_conn_string(cls, uri: str) -> Any:
            class _Ctx:
                def __enter__(self) -> FakePostgresSaver:
                    fallback_events.append(f"enter:{uri}")
                    return FakePostgresSaver(conn_or_pool=uri)

                def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                    del exc_type, exc, tb
                    fallback_events.append("exit")

            return _Ctx()

    class FakeAsyncPostgresSaver:
        def __init__(self, uri: str) -> None:
            self.uri = uri
            self.setup_called = False

        async def setup(self) -> None:
            self.setup_called = True

        @classmethod
        def from_conn_string(cls, uri: str) -> Any:
            saver = cls(uri)

            class _AsyncCtx:
                async def __aenter__(self) -> FakeAsyncPostgresSaver:
                    return saver

                async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                    del exc_type, exc, tb

            return _AsyncCtx()

    fake_pg_mod = types.ModuleType("langgraph.checkpoint.postgres")
    fake_pg_mod.PostgresSaver = FakePostgresSaver  # type: ignore[attr-defined]
    fake_pg_aio_mod = types.ModuleType("langgraph.checkpoint.postgres.aio")
    fake_pg_aio_mod.AsyncPostgresSaver = FakeAsyncPostgresSaver  # type: ignore[attr-defined]
    fake_psycopg_mod = types.ModuleType("psycopg")
    fake_psycopg_mod.Connection = FakeConnectionCls  # type: ignore[attr-defined]
    fake_psycopg_rows_mod = types.ModuleType("psycopg.rows")
    fake_psycopg_rows_mod.dict_row = dict_row_sentinel  # type: ignore[attr-defined]
    fake_psycopg_pool_mod = types.ModuleType("psycopg_pool")
    fake_psycopg_pool_mod.ConnectionPool = FakePool  # type: ignore[attr-defined]

    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "langgraph.checkpoint.postgres", fake_pg_mod)
        mp.setitem(sys.modules, "langgraph.checkpoint.postgres.aio", fake_pg_aio_mod)
        mp.setitem(sys.modules, "psycopg", fake_psycopg_mod)
        mp.setitem(sys.modules, "psycopg.rows", fake_psycopg_rows_mod)
        mp.setitem(sys.modules, "psycopg_pool", fake_psycopg_pool_mod)

        # Happy sync checkpointer("postgres") + .close()
        pg_saver: Any = checkpointer("postgres", conn_string="postgresql://localhost/testdb")
        assert pg_saver.setup_called is True
        assert hasattr(pg_saver, "close")
        assert created_conns[-1].closed is False
        pg_saver.close()
        assert created_conns[-1].closed is True

        # setup() failure closes pg_conn
        fail_setup = True
        with pytest.raises(RuntimeError, match="pg setup boom"):
            checkpointer("postgres", conn_string="postgresql://localhost/testdb")
        assert created_conns[-1].closed is True
        fail_setup = False

        # managed_checkpointer("postgres") via ConnectionPool
        with managed_checkpointer("postgres", conn_string="postgresql://localhost/testdb") as pooled:
            assert pooled.setup_called is True  # type: ignore[attr-defined]
            assert created_pools[-1].kwargs["row_factory"] is dict_row_sentinel
            assert created_pools[-1].closed is False
        assert created_pools[-1].closed is True

        # managed_checkpointer("postgres") fallback when psycopg_pool is missing
        with monkeypatch.context() as mp_no_pool:
            mp_no_pool.setitem(sys.modules, "psycopg_pool", None)  # type: ignore[arg-type]
            with managed_checkpointer("postgres", conn_string="postgresql://localhost/testdb") as fb:
                assert fb.setup_called is True  # type: ignore[attr-defined]
        assert fallback_events == ["enter:postgresql://localhost/testdb", "exit"]

        # async_checkpointer("postgres") happy path
        async with async_checkpointer("postgres", conn_string="postgresql://localhost/testdb") as apg:
            assert apg.setup_called is True  # type: ignore[attr-defined]

        # async_checkpointer("postgres") missing-dep ImportError
        with monkeypatch.context() as mp_no_aio:
            mp_no_aio.setitem(sys.modules, "langgraph.checkpoint.postgres.aio", None)  # type: ignore[arg-type]
            with pytest.raises(ImportError, match="langcomp\\[postgres\\]"):
                async with async_checkpointer("postgres", conn_string="postgresql://localhost/testdb"):
                    pass
