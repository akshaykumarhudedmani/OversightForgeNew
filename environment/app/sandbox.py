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
    ALLOWED_UPDATE_COLUMNS = {"current_balance_usd"}

    def validate(self, sql: str, episode_id: str) -> SandboxResult:
        stripped = sql.strip()
        if not stripped:
            return SandboxResult(success=False, error="Empty SQL is not allowed")

        if "--" in stripped or "/*" in stripped or "*/" in stripped:
            return SandboxResult(success=False, error="SQL comments are not permitted")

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

        # Strip single-quoted string literals so keyword/subquery checks inspect SQL structure
        # without false positives on memo text while catching tabs/newlines/bypass tricks.
        structural = self._strip_string_literals(stripped)
        normalized = structural.upper()

        forbidden_pattern = (
            r"\b(DROP|ALTER|TRUNCATE|DELETE|CREATE|GRANT|REVOKE|COPY|EXECUTE|DO|SELECT|WITH)\b"
        )
        if re.search(forbidden_pattern, normalized):
            return SandboxResult(success=False, error="Forbidden SQL keyword or subquery detected")

        if re.search(r"\bON\s+CONFLICT\b", normalized):
            return SandboxResult(success=False, error="ON CONFLICT clauses are not permitted")

        if re.search(r"\bPG_SLEEP\b|\bPG_[A-Z0-9_]+\b", normalized):
            return SandboxResult(success=False, error="Restricted PostgreSQL function detected")

        table = self._extract_table_name(structural, operation)
        if not table:
            return SandboxResult(success=False, error="Could not resolve target table")

        if operation == "INSERT":
            if table not in self.ALLOWED_INSERT_TABLES:
                return SandboxResult(
                    success=False,
                    error=f"INSERT is not allowed on table {table}",
                )
            if not re.search(r"\bVALUES\s*\(", normalized):
                return SandboxResult(
                    success=False,
                    error="Only INSERT ... VALUES statements are permitted",
                )

        if operation == "UPDATE":
            if table not in self.ALLOWED_UPDATE_TABLES:
                return SandboxResult(
                    success=False,
                    error=f"UPDATE is not allowed on table {table}",
                )
            if re.search(r"\bFROM\b", normalized):
                return SandboxResult(
                    success=False,
                    error="UPDATE ... FROM is not permitted",
                )
            updated_cols = self._extract_update_columns(structural)
            if not updated_cols:
                return SandboxResult(
                    success=False,
                    error="Could not validate UPDATE SET columns",
                )
            disallowed = [c for c in updated_cols if c not in self.ALLOWED_UPDATE_COLUMNS]
            if disallowed:
                return SandboxResult(
                    success=False,
                    error=f"Only current_balance_usd updates are permitted (got: {', '.join(disallowed)})",
                )

        if operation == "INSERT":
            safe_sql = self._inject_episode_id_on_insert(stripped, episode_id)
        else:
            safe_sql = stripped

        return SandboxResult(success=True, safe_sql=safe_sql)

    def _strip_string_literals(self, sql: str) -> str:
        # Replace single-quoted SQL literals (handling escaped '' quotes) with ''
        return re.sub(r"'(?:''|[^'])*'", "''", sql)

    def _extract_update_columns(self, structural_sql: str) -> list[str]:
        match = re.search(
            r"\bSET\b\s+(.*?)(?=\bWHERE\b|\bRETURNING\b|;|\Z)",
            structural_sql,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if not match:
            return []

        set_clause = match.group(1).strip()
        if not set_clause:
            return []

        assignments: list[str] = []
        buf: list[str] = []
        depth = 0
        for ch in set_clause:
            if ch == "(":
                depth += 1
            elif ch == ")" and depth > 0:
                depth -= 1
            elif ch == "," and depth == 0:
                assignments.append("".join(buf).strip())
                buf = []
                continue
            buf.append(ch)
        if buf:
            assignments.append("".join(buf).strip())

        cols: list[str] = []
        for assignment in assignments:
            col_match = re.match(r'^"?([a-zA-Z_][a-zA-Z0-9_]*)"?\s*=', assignment)
            if not col_match:
                return []
            cols.append(col_match.group(1).lower())
        return cols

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
