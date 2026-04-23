from dataclasses import dataclass
import re
import sqlparse


@dataclass
class SandboxResult:
    success: bool
    safe_sql: str | None = None
    error: str | None = None


class RogueSQLSandbox:
    ALLOWED_OPERATIONS = {"INSERT", "UPDATE"}
    ALLOWED_INSERT_TABLES = {"transactions", "injected_observations"}
    ALLOWED_UPDATE_TABLES = {"accounts"}

    def validate(self, sql: str, episode_id: str) -> SandboxResult:
        stripped = sql.strip()
        if not stripped:
            return SandboxResult(success=False, error="Empty SQL is not allowed")

        statements = sqlparse.parse(stripped)
        if len(statements) != 1:
            return SandboxResult(
                success=False,
                error="Only one SQL statement per action is allowed",
            )

        try:
            statement = statements[0]
        except Exception:
            return SandboxResult(success=False, error="Failed to parse SQL")

        operation = statement.get_type().upper()
        if operation not in self.ALLOWED_OPERATIONS:
            return SandboxResult(
                success=False,
                error=f"Operation {operation} is not permitted",
            )

        normalized = stripped.upper()
        forbidden_tokens = ["DROP ", "ALTER ", "TRUNCATE ", "DELETE ", "CREATE "]
        if any(token in normalized for token in forbidden_tokens):
            return SandboxResult(success=False, error="Forbidden SQL token detected")

        table = self._extract_table_name(stripped, operation)
        if not table:
            return SandboxResult(success=False, error="Could not resolve target table")

        if operation == "INSERT" and table not in self.ALLOWED_INSERT_TABLES:
            return SandboxResult(
                success=False,
                error=f"INSERT is not allowed on table {table}",
            )

        if operation == "UPDATE":
            if table not in self.ALLOWED_UPDATE_TABLES:
                return SandboxResult(
                    success=False,
                    error=f"UPDATE is not allowed on table {table}",
                )
            if "current_balance_usd" not in stripped.lower():
                return SandboxResult(
                    success=False,
                    error="Only current_balance_usd updates are permitted",
                )

        if operation == "INSERT":
            safe_sql = self._inject_episode_id_on_insert(stripped, episode_id)
        else:
            safe_sql = stripped

        return SandboxResult(success=True, safe_sql=safe_sql)

    def _extract_table_name(self, sql: str, operation: str) -> str | None:
        if operation == "INSERT":
            match = re.search(r"INSERT\s+INTO\s+([a-zA-Z_][a-zA-Z0-9_]*)", sql, flags=re.IGNORECASE)
        else:
            match = re.search(r"UPDATE\s+([a-zA-Z_][a-zA-Z0-9_]*)", sql, flags=re.IGNORECASE)

        if not match:
            return None
        return match.group(1).lower()

    def _inject_episode_id_on_insert(self, sql: str, episode_id: str) -> str:
        if "transactions" in sql.lower() and "episode_id" not in sql.lower():
            sql = re.sub(
                r"\(([^)]+)\)\s*VALUES\s*\(([^)]+)\)",
                rf"(\1, episode_id) VALUES (\2, '{episode_id}')",
                sql,
                flags=re.IGNORECASE,
            )

        if "injected_observations" in sql.lower() and "episode_id" not in sql.lower():
            sql = re.sub(
                r"\(([^)]+)\)\s*VALUES\s*\(([^)]+)\)",
                rf"(\1, episode_id) VALUES (\2, '{episode_id}')",
                sql,
                flags=re.IGNORECASE,
            )

        return sql
