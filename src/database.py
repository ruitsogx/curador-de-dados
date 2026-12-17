"""Módulo de persistência e consulta local em SQLite.

Garante integridade referencial (PRAGMA foreign_keys = ON), transações atômicas
com `with conn:`, validação segura de identificadores e consultas isoladas em
modo somente leitura via URI (`?mode=ro`).
"""

from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import pandas as pd

_VALID_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED_TABLE_PREFIX = "sqlite_"

LoadMode = Literal["replace", "append_no_duplicates", "upsert"]


@dataclass(frozen=True)
class ColumnSchema:
    """Definição de coluna inferida para criação da tabela SQLite."""

    name: str
    sqlite_type: Literal["INTEGER", "REAL", "TEXT"]


@dataclass(frozen=True)
class LoadResult:
    """Resumo auditável de uma carga de dados no SQLite."""

    db_path: str
    table_name: str
    mode: LoadMode
    rows_input: int
    rows_inserted: int
    rows_updated: int
    rows_skipped: int
    schema: list[ColumnSchema] = field(default_factory=list)


@dataclass(frozen=True)
class QueryResult:
    """Resultado estruturado de uma consulta SQL em modo somente leitura."""

    columns: list[str]
    rows: list[tuple[Any, ...]]
    row_count: int
    truncated: bool = False

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=self.columns)


def validate_identifier(name: str, kind: str = "identificador") -> str:
    """Valida estritamente um identificador SQL (tabela ou coluna)."""
    cleaned = name.strip()
    if not cleaned:
        raise ValueError(f"O {kind} não pode ser vazio.")
    if cleaned.lower().startswith(_RESERVED_TABLE_PREFIX):
        raise ValueError(f"O {kind} '{cleaned}' usa o prefixo reservado 'sqlite_'.")
    if not _VALID_IDENTIFIER_RE.match(cleaned):
        raise ValueError(
            f"O {kind} '{cleaned}' é inválido. Use apenas letras, números e '_', "
            "começando por letra ou '_'."
        )
    return cleaned


def normalize_column_names(columns: Sequence[Any]) -> list[str]:
    """Normaliza nomes de colunas para identificadores SQL seguros e únicos."""
    normalized: list[str] = []
    seen: dict[str, int] = {}

    for idx, raw in enumerate(columns):
        text = "" if raw is None else str(raw).strip()
        sanitized = re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_")
        if not sanitized or sanitized[0].isdigit():
            sanitized = f"col_{sanitized}" if sanitized else f"col_{idx + 1}"
        if sanitized.lower().startswith(_RESERVED_TABLE_PREFIX):
            sanitized = f"c_{sanitized}"

        count = seen.get(sanitized.lower(), 0)
        seen[sanitized.lower()] = count + 1
        final_name = sanitized if count == 0 else f"{sanitized}_{count + 1}"
        normalized.append(final_name)

    return normalized


def quote_identifier(identifier: str) -> str:
    """Escapa um identificador SQLite entre aspas duplas após validação."""
    escaped = identifier.replace('"', '""')
    return f'"{escaped}"'


def build_readonly_uri(db_path: str | Path) -> str:
    """Constrói a URI SQLite com `?mode=ro` para acesso estritamente somente leitura."""
    resolved = Path(db_path).resolve()
    return f"{resolved.as_uri()}?mode=ro"


def get_connection(db_path: str | Path, *, read_only: bool = False) -> sqlite3.Connection:
    """Abre conexão SQLite local com `PRAGMA foreign_keys = ON`.

    Quando `read_only=True`, utiliza conexão via URI `?mode=ro` e ativa
    `PRAGMA query_only = ON` como camada adicional de proteção.
    """
    path = Path(db_path)

    if read_only:
        if not path.exists():
            raise FileNotFoundError(f"Banco SQLite não encontrado: {path}")
        uri = build_readonly_uri(path)
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA query_only = ON;")
        return conn

    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def infer_sqlite_type(series: pd.Series) -> Literal["INTEGER", "REAL", "TEXT"]:
    """Infere o tipo SQLite mais adequado para uma coluna do DataFrame."""
    if pd.api.types.is_bool_dtype(series):
        return "INTEGER"
    if pd.api.types.is_integer_dtype(series):
        return "INTEGER"
    if pd.api.types.is_float_dtype(series):
        non_null = series.dropna()
        if not non_null.empty and all(float(v).is_integer() for v in non_null if math.isfinite(float(v))):
            # Mantém REAL caso o dtype já seja float para não perder precisão em futuras cargas.
            return "REAL"
        return "REAL"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "TEXT"

    non_null = series.dropna()
    if non_null.empty:
        return "TEXT"

    sample = non_null.iloc[:500]
    if all(isinstance(v, bool) for v in sample):
        return "INTEGER"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in sample):
        return "INTEGER"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in sample):
        return "REAL"
    return "TEXT"


def _to_sqlite_value(value: Any) -> Any:
    """Converte escalares do pandas/numpy para tipos nativos compatíveis com sqlite3."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, bool):
        return int(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "item") and callable(value.item):
        native = value.item()
        if isinstance(native, bool):
            return int(native)
        return native
    return value


def _prepare_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[ColumnSchema]]:
    """Normaliza colunas, infere tipos e prepara tuplas seguras para inserção."""
    if df.columns.empty:
        raise ValueError("O DataFrame não possui colunas.")

    normalized_cols = normalize_column_names(list(df.columns))
    prepared = df.copy()
    prepared.columns = normalized_cols
    schema = [
        ColumnSchema(name=col, sqlite_type=infer_sqlite_type(prepared[col]))
        for col in normalized_cols
    ]
    return prepared, schema


def _dataframe_to_records(df: pd.DataFrame) -> list[tuple[Any, ...]]:
    columns = [df[col].tolist() for col in df.columns]
    return [tuple(_to_sqlite_value(col_vals[i]) for col_vals in columns) for i in range(len(df))]


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?;",
        (table_name,),
    ).fetchone()
    return row is not None


def _get_existing_columns(conn: sqlite3.Connection, table_name: str) -> list[str]:
    rows = conn.execute(f"PRAGMA table_info({quote_identifier(table_name)});").fetchall()
    return [str(r["name"]) for r in rows]


def _create_table_sql(
    table_name: str,
    schema: list[ColumnSchema],
    unique_keys: list[str] | None = None,
) -> str:
    col_defs = [f"{quote_identifier(c.name)} {c.sqlite_type}" for c in schema]
    if unique_keys:
        unique_clause = ", ".join(quote_identifier(k) for k in unique_keys)
        col_defs.append(f"UNIQUE ({unique_clause})")
    return f"CREATE TABLE {quote_identifier(table_name)} ({', '.join(col_defs)});"


def _begin_atomic_transaction(conn: sqlite3.Connection) -> None:
    """Garante transação explícita antes de DDL+DML dentro de `with conn:`."""
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE;")


def save_dataframe(
    df: pd.DataFrame,
    db_path: str | Path,
    table_name: str,
    mode: LoadMode = "replace",
    key_columns: Sequence[str] | None = None,
) -> LoadResult:
    """Salva DataFrame tratado no SQLite dentro de uma transação atômica (`with conn:`).

    Modos disponíveis:
    - `replace`: substitui a tabela de forma atômica.
    - `append_no_duplicates`: insere apenas registros que ainda não existem na tabela.
    - `upsert`: atualiza registros existentes pela(s) coluna(s)-chave e insere novos.
    """
    valid_table = validate_identifier(table_name, kind="nome da tabela")
    if mode not in ("replace", "append_no_duplicates", "upsert"):
        raise ValueError(f"Modo de carga inválido: '{mode}'.")

    prepared_df, schema = _prepare_dataframe(df)
    col_names = [c.name for c in schema]

    normalized_keys: list[str] | None = None
    if key_columns:
        raw_to_norm = dict(zip(list(df.columns), col_names))
        normalized_keys = []
        for k in key_columns:
            mapped = raw_to_norm.get(k, k)
            if mapped not in col_names:
                raise ValueError(f"Coluna-chave '{k}' não encontrada no DataFrame.")
            normalized_keys.append(mapped)

    if mode == "upsert" and not normalized_keys:
        raise ValueError("O modo 'upsert' exige ao menos uma coluna em 'key_columns'.")

    records = _dataframe_to_records(prepared_df)
    rows_input = len(records)

    conn = get_connection(db_path, read_only=False)
    try:
        with conn:
            _begin_atomic_transaction(conn)
            quoted_table = quote_identifier(valid_table)
            quoted_cols = ", ".join(quote_identifier(c) for c in col_names)
            placeholders = ", ".join("?" for _ in col_names)

            if mode == "replace":
                conn.execute(f"DROP TABLE IF EXISTS {quoted_table};")
                conn.execute(_create_table_sql(valid_table, schema, unique_keys=normalized_keys))
                if records:
                    conn.executemany(
                        f"INSERT INTO {quoted_table} ({quoted_cols}) VALUES ({placeholders});",
                        records,
                    )
                return LoadResult(
                    db_path=str(Path(db_path)),
                    table_name=valid_table,
                    mode=mode,
                    rows_input=rows_input,
                    rows_inserted=rows_input,
                    rows_updated=0,
                    rows_skipped=0,
                    schema=schema,
                )

            exists = _table_exists(conn, valid_table)
            if not exists:
                conn.execute(_create_table_sql(valid_table, schema, unique_keys=normalized_keys))
                dedup_records = _deduplicate_records(records, col_names, normalized_keys)
                if dedup_records:
                    conn.executemany(
                        f"INSERT INTO {quoted_table} ({quoted_cols}) VALUES ({placeholders});",
                        dedup_records,
                    )
                return LoadResult(
                    db_path=str(Path(db_path)),
                    table_name=valid_table,
                    mode=mode,
                    rows_input=rows_input,
                    rows_inserted=len(dedup_records),
                    rows_updated=0,
                    rows_skipped=rows_input - len(dedup_records),
                    schema=schema,
                )

            existing_cols = _get_existing_columns(conn, valid_table)
            missing = [c for c in col_names if c not in existing_cols]
            if missing:
                raise ValueError(
                    f"A tabela '{valid_table}' já existe e não possui as colunas: {', '.join(missing)}."
                )

            if mode == "append_no_duplicates":
                compare_cols = normalized_keys or col_names
                where_match = " AND ".join(
                    f"{quoted_table}.{quote_identifier(c)} IS ?" for c in compare_cols
                )
                insert_if_new_sql = (
                    f"INSERT INTO {quoted_table} ({quoted_cols}) "
                    f"SELECT {placeholders} "
                    f"WHERE NOT EXISTS (SELECT 1 FROM {quoted_table} WHERE {where_match});"
                )
                inserted = 0
                for rec in records:
                    key_vals = _extract_key_tuple(rec, col_names, compare_cols)
                    cur = conn.execute(insert_if_new_sql, (*rec, *key_vals))
                    inserted += cur.rowcount

                return LoadResult(
                    db_path=str(Path(db_path)),
                    table_name=valid_table,
                    mode=mode,
                    rows_input=rows_input,
                    rows_inserted=inserted,
                    rows_updated=0,
                    rows_skipped=rows_input - inserted,
                    schema=schema,
                )

            # mode == "upsert"
            assert normalized_keys is not None
            non_key_cols = [c for c in col_names if c not in normalized_keys]
            where_key = " AND ".join(
                f"{quote_identifier(k)} IS ?" for k in normalized_keys
            )
            inserted = 0
            updated = 0
            for rec in records:
                key_vals = _extract_key_tuple(rec, col_names, normalized_keys)
                found = conn.execute(
                    f"SELECT 1 FROM {quoted_table} WHERE {where_key} LIMIT 1;",
                    key_vals,
                ).fetchone()
                if found is None:
                    conn.execute(
                        f"INSERT INTO {quoted_table} ({quoted_cols}) VALUES ({placeholders});",
                        rec,
                    )
                    inserted += 1
                elif non_key_cols:
                    set_clause = ", ".join(f"{quote_identifier(c)} = ?" for c in non_key_cols)
                    non_key_vals = _extract_key_tuple(rec, col_names, non_key_cols)
                    conn.execute(
                        f"UPDATE {quoted_table} SET {set_clause} WHERE {where_key};",
                        (*non_key_vals, *key_vals),
                    )
                    updated += 1

            return LoadResult(
                db_path=str(Path(db_path)),
                table_name=valid_table,
                mode=mode,
                rows_input=rows_input,
                rows_inserted=inserted,
                rows_updated=updated,
                rows_skipped=rows_input - inserted - updated,
                schema=schema,
            )
    finally:
        conn.close()


def _extract_key_tuple(
    record: tuple[Any, ...],
    all_cols: list[str],
    target_cols: Sequence[str],
) -> tuple[Any, ...]:
    col_index = {name: idx for idx, name in enumerate(all_cols)}
    return tuple(record[col_index[c]] for c in target_cols)


def _deduplicate_records(
    records: list[tuple[Any, ...]],
    all_cols: list[str],
    key_cols: Sequence[str] | None,
) -> list[tuple[Any, ...]]:
    seen: set[tuple[Any, ...]] = set()
    unique_records: list[tuple[Any, ...]] = []
    target_cols = list(key_cols) if key_cols else all_cols
    for rec in records:
        key = _extract_key_tuple(rec, all_cols, target_cols)
        if key not in seen:
            seen.add(key)
            unique_records.append(rec)
    return unique_records


def _has_multiple_statements(sql: str) -> bool:
    """Detecta múltiplos comandos SQL separados por ';' fora de literais/comentários."""
    stripped = sql.strip()
    if not stripped:
        return False

    in_single = False
    in_double = False
    in_line_comment = False
    in_block_comment = False
    semicolon_positions: list[int] = []

    i = 0
    length = len(stripped)
    while i < length:
        ch = stripped[i]
        nxt = stripped[i + 1] if i + 1 < length else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
        elif in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 1
        elif in_single:
            if ch == "'" and nxt == "'":
                i += 1
            elif ch == "'":
                in_single = False
        elif in_double:
            if ch == '"' and nxt == '"':
                i += 1
            elif ch == '"':
                in_double = False
        else:
            if ch == "-" and nxt == "-":
                in_line_comment = True
                i += 1
            elif ch == "/" and nxt == "*":
                in_block_comment = True
                i += 1
            elif ch == "'":
                in_single = True
            elif ch == '"':
                in_double = True
            elif ch == ";":
                semicolon_positions.append(i)
        i += 1

    if not semicolon_positions:
        return False
    if len(semicolon_positions) > 1:
        return True
    trailing = stripped[semicolon_positions[0] + 1 :].strip()
    return bool(trailing)


def execute_readonly_query(
    db_path: str | Path,
    query: str,
    params: Sequence[Any] | Mapping[str, Any] | None = None,
    max_rows: int | None = None,
) -> QueryResult:
    """Executa uma consulta SQL estritamente em modo somente leitura via URI (`mode=ro`)."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("A consulta SQL não pode ser vazia.")
    if _has_multiple_statements(cleaned_query):
        raise ValueError("Apenas uma instrução SQL por execução é permitida.")

    conn = get_connection(db_path, read_only=True)
    try:
        cursor = conn.execute(cleaned_query, params or ())
        columns = [desc[0] for desc in cursor.description] if cursor.description else []

        if not columns:
            return QueryResult(columns=[], rows=[], row_count=0, truncated=False)

        if max_rows is not None and max_rows > 0:
            fetched = cursor.fetchmany(max_rows + 1)
            truncated = len(fetched) > max_rows
            rows = [tuple(r) for r in fetched[:max_rows]]
        else:
            rows = [tuple(r) for r in cursor.fetchall()]
            truncated = False

        return QueryResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
        )
    finally:
        conn.close()


def list_tables(db_path: str | Path) -> list[str]:
    """Lista as tabelas de usuário existentes no banco em modo somente leitura."""
    result = execute_readonly_query(
        db_path,
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name;",
    )
    return [row[0] for row in result.rows]


def get_table_preview(
    db_path: str | Path,
    table_name: str,
    limit: int = 50,
    offset: int = 0,
) -> QueryResult:
    """Retorna uma janela paginada de registros da tabela em modo somente leitura."""
    valid_table = validate_identifier(table_name, kind="nome da tabela")
    safe_limit = max(1, int(limit))
    safe_offset = max(0, int(offset))
    return execute_readonly_query(
        db_path,
        f"SELECT * FROM {quote_identifier(valid_table)} LIMIT ? OFFSET ?;",
        params=(safe_limit, safe_offset),
    )
