"""User-owned SQLite storage, separate from installed Wiki resources."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
from typing import Literal, overload


def default_knowledge_directory() -> Path:
    configured = os.environ.get('PYSCF_AGENT_WIKI_DIR', '').strip()
    if configured:
        return Path(os.path.abspath(os.path.expanduser(configured)))
    data = os.environ.get('XDG_DATA_HOME') or str(Path.home() / '.local' / 'share')
    return Path(os.path.abspath(os.path.expanduser(data))) / 'pyscf-agent' / 'wiki'


class KnowledgeStore:
    """One connection per operation; BEGIN IMMEDIATE serializes writers."""

    def __init__(self, directory: str | os.PathLike[str] | None = None) -> None:
        self.directory = (Path(directory).expanduser().absolute()
                          if directory is not None else default_knowledge_directory())
        self.path = self.directory / 'knowledge.sqlite3'

    @overload
    @contextmanager
    def transaction(self, *, write: Literal[True]) -> Iterator[sqlite3.Connection]: ...

    @overload
    @contextmanager
    def transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection | None]: ...

    @contextmanager
    def transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection | None]:
        if not write and not self.path.is_file():
            yield None
            return
        if write:
            self.directory.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(str(self.path), timeout=30, isolation_level=None)
        else:
            connection = sqlite3.connect(self.path.as_uri() + '?mode=ro', timeout=30,
                                         uri=True, isolation_level=None)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute('PRAGMA foreign_keys = ON')
            connection.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            version = connection.execute('PRAGMA user_version').fetchone()[0]
            if version not in (0, 1):
                raise ValueError('Unsupported knowledge database version: ' + str(version))
            if write and version == 0:
                for statement in (
                    'CREATE TABLE analyses (analysis_id TEXT PRIMARY KEY, payload TEXT NOT NULL, '
                    'extraction_completed INTEGER NOT NULL DEFAULT 0)',
                    'CREATE TABLE candidates (candidate_id TEXT PRIMARY KEY, analysis_id TEXT '
                    'REFERENCES analyses(analysis_id), ordinal INTEGER NOT NULL, '
                    'created_at TEXT NOT NULL, payload TEXT NOT NULL)',
                    'CREATE TABLE candidate_history (candidate_id TEXT NOT NULL '
                    'REFERENCES candidates(candidate_id), revision INTEGER NOT NULL, '
                    'payload TEXT NOT NULL, PRIMARY KEY(candidate_id, revision))',
                    'CREATE TABLE pages (page_id TEXT PRIMARY KEY, payload TEXT NOT NULL)',
                    'CREATE TABLE page_history (page_id TEXT NOT NULL, revision INTEGER NOT NULL, '
                    'payload TEXT NOT NULL, PRIMARY KEY(page_id, revision))',
                ):
                    connection.execute(statement)
                connection.execute('PRAGMA user_version = 1')
            # An empty database can briefly exist while its first writer creates
            # the schema. Treat that read snapshot like an absent local overlay.
            yield connection if write or version == 1 else None
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()
