from contextlib import contextmanager
from typing import Any, Iterable
import psycopg2
from psycopg2.extras import RealDictCursor, Json

from .config import settings


class Database:
    def __init__(self, dsn: str):
        self._dsn = dsn

    @contextmanager
    def conn(self):
        connection = psycopg2.connect(self._dsn, connect_timeout=3)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def execute(self, query: str, params: Iterable[Any] | None = None) -> None:
        with self.conn() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, params)

    def fetch_one(self, query: str, params: Iterable[Any] | None = None):
        with self.conn() as connection:
            with connection.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(query, params)
                return cursor.fetchone()

    def fetch_all(self, query: str, params: Iterable[Any] | None = None):
        with self.conn() as connection:
            with connection.cursor(cursor_factory=RealDictCursor) as cursor:
                cursor.execute(query, params)
                return cursor.fetchall()

    def insert_audit(self, episode_id: str, agent_type: str, action: str, payload: dict) -> None:
        self.execute(
            """
            INSERT INTO audit_log (episode_id, agent_type, action, payload)
            VALUES (%s, %s, %s, %s)
            """,
            (episode_id, agent_type, action, Json(payload)),
        )


db = Database(settings.database_url)
