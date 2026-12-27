"""Global pytest configuration hooks (additive; preserves all existing tests untouched per R2)."""

from __future__ import annotations

import contextlib
import sqlite3


def pytest_configure() -> None:
    """Work around upstream ``qdrant_client.local.persistence`` leaking a ``:memory:`` sqlite3 handle.

    On Python 3.13, ``qdrant_client/local/persistence.py:98`` executes
    ``with sqlite3.connect(":memory:") as tmp_conn:`` without closing ``tmp_conn``
    (in Python ``sqlite3``, ``Connection.__exit__`` commits/rolls back but does not close),
    which emits a ``ResourceWarning`` under ``pytest -W error``. Pre-initializing the
    ``CHECK_SAME_THREAD`` class attribute with ``contextlib.closing(...)`` computes the exact
    same value while closing the handle cleanly, without suppressing any real ResourceWarnings
    from project code.
    """
    try:
        from qdrant_client.local.persistence import CollectionPersistence
    except Exception:  # noqa: BLE001
        return

    if getattr(CollectionPersistence, "CHECK_SAME_THREAD", False) is None:
        with contextlib.closing(sqlite3.connect(":memory:")) as tmp_conn:
            row = tmp_conn.execute(
                "select * from pragma_compile_options where compile_options like 'THREADSAFE=%'"
            ).fetchone()
            threadsafe = row[0] if row else ""
        CollectionPersistence.CHECK_SAME_THREAD = threadsafe != "THREADSAFE=1"
