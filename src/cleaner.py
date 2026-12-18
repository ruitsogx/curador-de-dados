"""Módulo de auditoria e limpeza local de DataFrames tabulares.

Implementa transformações explícitas e auditáveis (sem alterar o DataFrame original
in-place), preservando valores nulos (`NaN`/`None`) para revisão humana:
- Limpeza de espaços extras e quebras de linha;
- Conversão de moeda brasileira (`R$`) para `float`;
- Detecção e padronização de datas misturadas (`DD/MM/AAAA`, `MM/DD/AAAA`, ISO);
- Deduplicação configurável por coluna(s)-chave (`keep='first'` ou `keep='last'`).

Todo o processamento ocorre 100% localmente, sem envio de dados ou amostras
para APIs externas.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

DateFormatKind = Literal[
    "DD/MM/AAAA",
    "MM/DD/AAAA",
    "ambiguous",
    "conflicting",
    "iso",
    "datetime",
    "unknown",
]
KeepOption = Literal["first", "last"]

_ISO_DATE_RE = re.compile(r"^\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[T\s].*)?$")
_DMY_OR_MDY_RE = re.compile(
    r"^\s*(\d{1,2})[/\-\.](\d{1,2})[/\-\.](\d{2,4})(?:[T\s].*)?$"
)
_BRL_SYMBOL_RE = re.compile(r"(?i)r\s*\$")
_CURRENCY_NAME_HINTS = (
    "valor",
    "preco",
    "preço",
    "salario",
    "salário",
    "receita",
    "custo",
    "total",
    "mensal",
    "pago",
    "pagamento",
    "brl",
    "vl_",
    "r$",
)
_BRL_STRONG_VALUE_RE = re.compile(
    r"^\s*(?:[+-]\s*)?(?:(?i:r\s*\$)\s*(?:[+-]\s*)?)?(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d{1,4})?\s*$"
)


@dataclass(frozen=True)
class DataFrameSnapshot:
    """Fotografia estrutural de um DataFrame antes ou depois da limpeza."""

    row_count: int
    column_count: int
    total_nulls: int
    nulls_by_column: dict[str, int]
    dtypes: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_count": self.row_count,
            "column_count": self.column_count,
            "total_nulls": self.total_nulls,
            "nulls_by_column": dict(self.nulls_by_column),
            "dtypes": dict(self.dtypes),
        }


@dataclass(frozen=True)
class DateFormatDetection:
    """Resultado da heurística local de formato de datas em uma coluna."""

    detected_format: DateFormatKind
    dayfirst: bool
    is_ambiguous: bool
    dayfirst_evidence_count: int = 0
    monthfirst_evidence_count: int = 0
    ambiguous_count: int = 0
    iso_count: int = 0
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected_format": self.detected_format,
            "dayfirst": self.dayfirst,
            "is_ambiguous": self.is_ambiguous,
            "dayfirst_evidence_count": self.dayfirst_evidence_count,
            "monthfirst_evidence_count": self.monthfirst_evidence_count,
            "ambiguous_count": self.ambiguous_count,
            "iso_count": self.iso_count,
            "warning": self.warning,
        }


@dataclass(frozen=True)
class ColumnCleaningAudit:
    """Auditoria por coluna de uma operação de limpeza."""

    column: str
    operation: Literal["whitespace", "brl_currency", "mixed_dates"]
    dtype_before: str
    dtype_after: str
    rows_total: int
    rows_affected: int
    nulls_before: int
    nulls_after: int
    nulls_generated: int
    detected_format: DateFormatKind | None = None
    dayfirst_used: bool | None = None
    is_ambiguous: bool = False
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "operation": self.operation,
            "dtype_before": self.dtype_before,
            "dtype_after": self.dtype_after,
            "rows_total": self.rows_total,
            "rows_affected": self.rows_affected,
            "nulls_before": self.nulls_before,
            "nulls_after": self.nulls_after,
            "nulls_generated": self.nulls_generated,
            "detected_format": self.detected_format,
            "dayfirst_used": self.dayfirst_used,
            "is_ambiguous": self.is_ambiguous,
            "warning": self.warning,
        }


@dataclass(frozen=True)
class DeduplicationAudit:
    """Auditoria da etapa de remoção de registros duplicados."""

    key_columns: list[str]
    keep: KeepOption
    rows_before: int
    rows_after: int
    duplicates_removed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "key_columns": list(self.key_columns),
            "keep": self.keep,
            "rows_before": self.rows_before,
            "rows_after": self.rows_after,
            "duplicates_removed": self.duplicates_removed,
        }


@dataclass
class CleaningReport:
    """Relatório completo antes/depois de uma ou mais regras de limpeza."""

    before: DataFrameSnapshot
    after: DataFrameSnapshot
    whitespace_audits: list[ColumnCleaningAudit] = field(default_factory=list)
    currency_audits: list[ColumnCleaningAudit] = field(default_factory=list)
    date_audits: list[ColumnCleaningAudit] = field(default_factory=list)
    deduplication_audit: DeduplicationAudit | None = None
    ambiguous_date_columns: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    executed_script: str = ""

    @property
    def column_audits(self) -> list[ColumnCleaningAudit]:
        return [*self.whitespace_audits, *self.currency_audits, *self.date_audits]

    @property
    def rows_affected(self) -> int:
        return sum(a.rows_affected for a in self.column_audits)

    @property
    def nulls_generated(self) -> int:
        return sum(a.nulls_generated for a in self.column_audits)

    @property
    def duplicates_removed(self) -> int:
        return self.deduplication_audit.duplicates_removed if self.deduplication_audit else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
            "rows_affected": self.rows_affected,
            "nulls_generated": self.nulls_generated,
            "duplicates_removed": self.duplicates_removed,
            "ambiguous_date_columns": list(self.ambiguous_date_columns),
            "warnings": list(self.warnings),
            "whitespace_audits": [a.to_dict() for a in self.whitespace_audits],
            "currency_audits": [a.to_dict() for a in self.currency_audits],
            "date_audits": [a.to_dict() for a in self.date_audits],
            "deduplication_audit": (
                self.deduplication_audit.to_dict() if self.deduplication_audit else None
            ),
            "executed_script": self.executed_script,
        }


@dataclass(frozen=True)
class CleaningDiagnosis:
    """Pré-diagnóstico (dry-run) para validação humana antes de alterar dados."""

    snapshot: DataFrameSnapshot
    whitespace_columns: list[str]
    currency_columns: list[str]
    date_columns: list[str]
    dedup_subset: list[str]
    dedup_keep: KeepOption
    preview_report: CleaningReport
    generated_script: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot": self.snapshot.to_dict(),
            "whitespace_columns": list(self.whitespace_columns),
            "currency_columns": list(self.currency_columns),
            "date_columns": list(self.date_columns),
            "dedup_subset": list(self.dedup_subset),
            "dedup_keep": self.dedup_keep,
            "preview_report": self.preview_report.to_dict(),
            "generated_script": self.generated_script,
        }


def _snapshot_dataframe(df: pd.DataFrame) -> DataFrameSnapshot:
    nulls_by_col = {str(col): int(df[col].isna().sum()) for col in df.columns}
    dtypes = {str(col): str(df[col].dtype) for col in df.columns}
    return DataFrameSnapshot(
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        total_nulls=int(sum(nulls_by_col.values())),
        nulls_by_column=nulls_by_col,
        dtypes=dtypes,
    )


def _validate_columns(df: pd.DataFrame, columns: Sequence[Any]) -> list[Any]:
    seen: list[Any] = []
    missing: list[Any] = []
    for col in columns:
        if col not in df.columns:
            missing.append(col)
        elif col not in seen:
            seen.append(col)
    if missing:
        raise ValueError(f"Coluna(s) não encontrada(s) no DataFrame: {missing}")
    return seen


def _is_text_like_series(series: pd.Series) -> bool:
    return bool(pd.api.types.is_string_dtype(series) or series.dtype == object)


def _is_null_value(value: Any) -> bool:
    if value is None:
        return True
    try:
        res = pd.isna(value)
        return bool(res) if isinstance(res, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def _values_differ(before_val: Any, after_val: Any) -> bool:
    b_null = _is_null_value(before_val)
    a_null = _is_null_value(after_val)
    if b_null and a_null:
        return False
    if b_null != a_null:
        return True
    if type(before_val) is not type(after_val):
        # Ex.: str -> float ou Timestamp -> str conta como transformado
        if isinstance(before_val, str) != isinstance(after_val, str):
            return True
    try:
        return bool(before_val != after_val)
    except (TypeError, ValueError):
        return True


def _count_rows_affected(before: pd.Series, after: pd.Series) -> int:
    if len(before) == 0:
        return 0
    return sum(
        1 for b_val, a_val in zip(before.tolist(), after.tolist()) if _values_differ(b_val, a_val)
    )


def _build_single_step_report(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    *,
    whitespace_audits: list[ColumnCleaningAudit] | None = None,
    currency_audits: list[ColumnCleaningAudit] | None = None,
    date_audits: list[ColumnCleaningAudit] | None = None,
    deduplication_audit: DeduplicationAudit | None = None,
    script: str = "",
) -> CleaningReport:
    ws = whitespace_audits or []
    cur = currency_audits or []
    dt = date_audits or []
    ambiguous_cols = [a.column for a in dt if a.is_ambiguous]
    warnings = [a.warning for a in [*ws, *cur, *dt] if a.warning]
    return CleaningReport(
        before=_snapshot_dataframe(before_df),
        after=_snapshot_dataframe(after_df),
        whitespace_audits=ws,
        currency_audits=cur,
        date_audits=dt,
        deduplication_audit=deduplication_audit,
        ambiguous_date_columns=ambiguous_cols,
        warnings=warnings,
        executed_script=script,
    )


def detect_whitespace_columns(df: pd.DataFrame) -> list[str]:
    """Identifica colunas textuais candidatas à limpeza de espaços."""
    return [col for col in df.columns if _is_text_like_series(df[col])]


def detect_date_format(
    series: pd.Series,
    *,
    ambiguous_dayfirst: bool = True,
) -> DateFormatDetection:
    """Detecta automaticamente o padrão de datas de uma coluna.

    Regras:
    - Primeiro número > 12 (e segundo <= 12) indica `DD/MM/AAAA` (`dayfirst=True`);
    - Segundo número > 12 (e primeiro <= 12) indica `MM/DD/AAAA` (`dayfirst=False`);
    - Quando todas as datas não-ISO têm ambos os componentes <= 12, sinaliza
      como ambígua para revisão humana;
    - Datas ISO (`AAAA-MM-DD`) são contabilizadas separadamente para não gerar
      falsos indícios de `DD/MM/AAAA`.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return DateFormatDetection(
            detected_format="datetime",
            dayfirst=False,
            is_ambiguous=False,
        )

    dayfirst_count = 0
    monthfirst_count = 0
    ambiguous_count = 0
    iso_count = 0

    for val in series.dropna().tolist():
        if not isinstance(val, str):
            continue
        text = val.strip()
        if not text:
            continue

        if _ISO_DATE_RE.match(text):
            iso_count += 1
            continue

        match = _DMY_OR_MDY_RE.match(text)
        if not match:
            continue

        first_num = int(match.group(1))
        second_num = int(match.group(2))

        if first_num > 12 and second_num <= 12:
            dayfirst_count += 1
        elif second_num > 12 and first_num <= 12:
            monthfirst_count += 1
        elif first_num <= 12 and second_num <= 12:
            ambiguous_count += 1

    col_label = str(series.name) if series.name is not None else "data"

    if dayfirst_count > 0 and monthfirst_count > 0:
        chosen_dayfirst = (
            dayfirst_count > monthfirst_count
            if dayfirst_count != monthfirst_count
            else ambiguous_dayfirst
        )
        return DateFormatDetection(
            detected_format="conflicting",
            dayfirst=chosen_dayfirst,
            is_ambiguous=True,
            dayfirst_evidence_count=dayfirst_count,
            monthfirst_evidence_count=monthfirst_count,
            ambiguous_count=ambiguous_count,
            iso_count=iso_count,
            warning=(
                f"Coluna '{col_label}' contém indícios conflitantes de DD/MM/AAAA "
                f"({dayfirst_count}) e MM/DD/AAAA ({monthfirst_count}). "
                f"Conversão aplicada com dayfirst={chosen_dayfirst}; recomenda-se revisão humana."
            ),
        )

    if dayfirst_count > 0:
        return DateFormatDetection(
            detected_format="DD/MM/AAAA",
            dayfirst=True,
            is_ambiguous=False,
            dayfirst_evidence_count=dayfirst_count,
            monthfirst_evidence_count=0,
            ambiguous_count=ambiguous_count,
            iso_count=iso_count,
        )

    if monthfirst_count > 0:
        return DateFormatDetection(
            detected_format="MM/DD/AAAA",
            dayfirst=False,
            is_ambiguous=False,
            dayfirst_evidence_count=0,
            monthfirst_evidence_count=monthfirst_count,
            ambiguous_count=ambiguous_count,
            iso_count=iso_count,
        )

    if ambiguous_count > 0:
        assumed = "DD/MM/AAAA" if ambiguous_dayfirst else "MM/DD/AAAA"
        return DateFormatDetection(
            detected_format="ambiguous",
            dayfirst=ambiguous_dayfirst,
            is_ambiguous=True,
            dayfirst_evidence_count=0,
            monthfirst_evidence_count=0,
            ambiguous_count=ambiguous_count,
            iso_count=iso_count,
            warning=(
                f"Coluna '{col_label}' possui datas ambíguas (todos os dias/meses <= 12). "
                f"Conversão aplicada assumindo {assumed} (dayfirst={ambiguous_dayfirst}); "
                "valide manualmente."
            ),
        )

    if iso_count > 0:
        return DateFormatDetection(
            detected_format="iso",
            dayfirst=False,
            is_ambiguous=False,
            iso_count=iso_count,
        )

    return DateFormatDetection(
        detected_format="unknown",
        dayfirst=ambiguous_dayfirst,
        is_ambiguous=False,
    )


def detect_date_columns(df: pd.DataFrame) -> list[str]:
    """Identifica localmente colunas com padrões de data."""
    detected: list[str] = []
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            detected.append(col)
            continue
        if not _is_text_like_series(series):
            continue

        non_empty = [
            v.strip()
            for v in series.dropna().tolist()
            if isinstance(v, str) and v.strip()
        ]
        if not non_empty:
            continue

        sample = non_empty[:200]
        date_hits = sum(
            1 for text in sample if _ISO_DATE_RE.match(text) or _DMY_OR_MDY_RE.match(text)
        )
        if date_hits > 0 and (date_hits / len(sample)) >= 0.5:
            detected.append(col)
    return detected


def detect_currency_columns(
    df: pd.DataFrame,
    *,
    exclude_columns: Sequence[Any] | None = None,
) -> list[str]:
    """Identifica localmente colunas textuais no padrão de moeda brasileira (`R$`)."""
    excluded = set(exclude_columns or ())
    detected: list[str] = []

    for col in df.columns:
        if col in excluded:
            continue
        series = df[col]
        if not _is_text_like_series(series):
            continue

        non_empty = [
            v.strip()
            for v in series.dropna().tolist()
            if isinstance(v, str) and v.strip()
        ]
        if not non_empty:
            continue

        sample = non_empty[:200]
        col_lower = str(col).strip().lower()
        name_hints_currency = any(hint in col_lower for hint in _CURRENCY_NAME_HINTS)

        has_r_dollar = any(_BRL_SYMBOL_RE.search(text) for text in sample)
        brl_matches = sum(1 for text in sample if _BRL_STRONG_VALUE_RE.match(text))
        has_comma_decimal = any(
            "," in text and _BRL_STRONG_VALUE_RE.match(text) for text in sample
        )

        if has_r_dollar or (
            brl_matches / len(sample) >= 0.5 and (has_comma_decimal or name_hints_currency)
        ):
            detected.append(col)

    return detected


def clean_whitespace(
    df: pd.DataFrame,
    columns: Sequence[Any] | None = None,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Normaliza espaços extras e quebras de linha preservando valores nulos (`NaN`).

    Aplica `str.replace(r'\\s+', ' ', regex=True).str.strip()` sem alterar o
    DataFrame original in-place.
    """
    result = df.copy()
    target_cols = (
        detect_whitespace_columns(result)
        if columns is None
        else _validate_columns(result, columns)
    )

    audits: list[ColumnCleaningAudit] = []
    for col in target_cols:
        before_series = df[col]
        if not _is_text_like_series(before_series):
            continue

        nulls_before = int(before_series.isna().sum())

        if before_series.dtype == object:
            # Em colunas object mistas, preserva valores não-textuais (ex.: int/float) e nulos.
            after_series = before_series.copy()
            str_mask = before_series.map(lambda v: isinstance(v, str))
            if str_mask.any():
                after_series.loc[str_mask] = (
                    before_series.loc[str_mask]
                    .astype("string")
                    .str.replace(r"\s+", " ", regex=True)
                    .str.strip()
                    .astype(object)
                )
        else:
            after_series = before_series.str.replace(r"\s+", " ", regex=True).str.strip()

        result[col] = after_series
        nulls_after = int(after_series.isna().sum())
        rows_affected = _count_rows_affected(before_series, after_series)

        audits.append(
            ColumnCleaningAudit(
                column=str(col),
                operation="whitespace",
                dtype_before=str(before_series.dtype),
                dtype_after=str(after_series.dtype),
                rows_total=int(len(before_series)),
                rows_affected=rows_affected,
                nulls_before=nulls_before,
                nulls_after=nulls_after,
                nulls_generated=max(0, nulls_after - nulls_before),
            )
        )

    report = _build_single_step_report(df, result, whitespace_audits=audits)
    return result, report


def _parse_single_brl_string(text: str) -> float:
    cleaned = _BRL_SYMBOL_RE.sub("", text)
    cleaned = re.sub(r"\s+", "", cleaned)
    cleaned = cleaned.replace(".", "").replace(",", ".")
    if not cleaned:
        return math.nan
    try:
        parsed = float(cleaned)
    except ValueError:
        return math.nan
    return parsed if math.isfinite(parsed) else math.nan


def clean_brl_currency(
    df: pd.DataFrame,
    columns: Sequence[Any] | None = None,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Converte textos em moeda brasileira (`R$`) para `float` mantendo nulos intactos.

    Remove `R$` e espaços, remove `.` (milhar) ANTES de trocar `,` por `.` (decimal)
    e converte para `float`. Valores inválidos viram `NaN` (nunca `0`).
    """
    result = df.copy()
    target_cols = (
        detect_currency_columns(result, exclude_columns=detect_date_columns(result))
        if columns is None
        else _validate_columns(result, columns)
    )

    audits: list[ColumnCleaningAudit] = []
    for col in target_cols:
        before_series = df[col]
        nulls_before = int(before_series.isna().sum())

        if pd.api.types.is_numeric_dtype(before_series) and not pd.api.types.is_bool_dtype(
            before_series
        ):
            after_series = pd.to_numeric(before_series, errors="coerce").astype(float)
        elif before_series.dtype == object:
            # Preserva valores numéricos já tipados dentro de colunas object mistas.
            parsed_values: list[float] = []
            for val in before_series.tolist():
                if _is_null_value(val) or isinstance(val, bool):
                    parsed_values.append(math.nan)
                elif isinstance(val, (int, float, np.integer, np.floating)):
                    fval = float(val)
                    parsed_values.append(fval if math.isfinite(fval) else math.nan)
                elif isinstance(val, str):
                    parsed_values.append(_parse_single_brl_string(val))
                else:
                    parsed_values.append(math.nan)
            after_series = pd.Series(parsed_values, index=before_series.index, dtype="float64")
        else:
            cleaned_text = (
                before_series.astype("string")
                .str.replace(r"(?i)r\s*\$", "", regex=True)
                .str.replace(r"\s+", "", regex=True)
                .str.replace(".", "", regex=False)
                .str.replace(",", ".", regex=False)
            )
            after_series = pd.to_numeric(cleaned_text, errors="coerce").astype("float64")
            after_series = after_series.where(np.isfinite(after_series), np.nan)

        result[col] = after_series
        nulls_after = int(after_series.isna().sum())
        rows_affected = _count_rows_affected(before_series, after_series)

        audits.append(
            ColumnCleaningAudit(
                column=str(col),
                operation="brl_currency",
                dtype_before=str(before_series.dtype),
                dtype_after=str(after_series.dtype),
                rows_total=int(len(before_series)),
                rows_affected=rows_affected,
                nulls_before=nulls_before,
                nulls_after=nulls_after,
                nulls_generated=max(0, nulls_after - nulls_before),
            )
        )

    report = _build_single_step_report(df, result, currency_audits=audits)
    return result, report


def clean_mixed_dates(
    df: pd.DataFrame,
    columns: Sequence[Any] | None = None,
    *,
    ambiguous_dayfirst: bool = True,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Padroniza colunas com datas misturadas para `YYYY-MM-DD`, preservando nulos.

    Detecta automaticamente indícios de `DD/MM/AAAA` (primeiro número > 12),
    `MM/DD/AAAA` (segundo número > 12) ou ambiguidade (todos <= 12), convertendo
    com `pd.to_datetime(..., dayfirst=..., format='mixed', errors='coerce').dt.strftime('%Y-%m-%d')`.
    Datas em formato ISO (`AAAA-MM-DD`) são tratadas com `dayfirst=False` para
    evitar inversão entre mês e dia.
    """
    result = df.copy()
    target_cols = (
        detect_date_columns(result)
        if columns is None
        else _validate_columns(result, columns)
    )

    audits: list[ColumnCleaningAudit] = []
    for col in target_cols:
        before_series = df[col]
        nulls_before = int(before_series.isna().sum())
        detection = detect_date_format(before_series, ambiguous_dayfirst=ambiguous_dayfirst)

        if len(before_series) == 0:
            after_series = pd.Series([], index=before_series.index, dtype="string")
        elif pd.api.types.is_datetime64_any_dtype(before_series):
            after_series = pd.to_datetime(before_series, errors="coerce").dt.strftime("%Y-%m-%d")
        else:
            iso_mask = before_series.map(
                lambda v: isinstance(v, str) and bool(_ISO_DATE_RE.match(v))
            )
            parts: list[pd.Series] = []
            if iso_mask.any():
                iso_input = before_series.loc[iso_mask].astype("string").str.strip()
                iso_dt = pd.to_datetime(
                    iso_input,
                    dayfirst=False,
                    format="mixed",
                    errors="coerce",
                )
                parts.append(iso_dt)
            if (~iso_mask).any():
                other_input = before_series.loc[~iso_mask]
                if other_input.dtype == object:
                    other_input = other_input.map(
                        lambda v: v.strip() if isinstance(v, str) else v
                    )
                else:
                    other_input = other_input.astype("string").str.strip()
                other_dt = pd.to_datetime(
                    other_input,
                    dayfirst=detection.dayfirst,
                    format="mixed",
                    errors="coerce",
                )
                parts.append(other_dt)

            combined_dt = (
                parts[0].reindex(before_series.index)
                if len(parts) == 1
                else pd.concat(parts).reindex(before_series.index)
            )
            after_series = combined_dt.dt.strftime("%Y-%m-%d")

        result[col] = after_series
        nulls_after = int(after_series.isna().sum())
        rows_affected = _count_rows_affected(before_series, after_series)

        audits.append(
            ColumnCleaningAudit(
                column=str(col),
                operation="mixed_dates",
                dtype_before=str(before_series.dtype),
                dtype_after=str(after_series.dtype),
                rows_total=int(len(before_series)),
                rows_affected=rows_affected,
                nulls_before=nulls_before,
                nulls_after=nulls_after,
                nulls_generated=max(0, nulls_after - nulls_before),
                detected_format=detection.detected_format,
                dayfirst_used=detection.dayfirst,
                is_ambiguous=detection.is_ambiguous,
                warning=detection.warning,
            )
        )

    report = _build_single_step_report(df, result, date_audits=audits)
    return result, report


def deduplicate_rows(
    df: pd.DataFrame,
    subset: Sequence[Any] | None = None,
    keep: KeepOption = "first",
    *,
    reset_index: bool = True,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Remove linhas duplicadas por coluna(s)-chave com `keep='first'` ou `keep='last'`."""
    if keep not in ("first", "last"):
        raise ValueError(f"Valor inválido para 'keep': {keep!r}. Use 'first' ou 'last'.")

    validated_subset: list[Any] | None = None
    if subset is not None:
        if len(subset) == 0:
            raise ValueError(
                "Informe ao menos uma coluna-chave em 'subset' ou use subset=None para todas as colunas."
            )
        validated_subset = _validate_columns(df, subset)

    cleaned = df.drop_duplicates(subset=validated_subset, keep=keep).copy()
    if reset_index:
        cleaned = cleaned.reset_index(drop=True)

    key_cols_str = [str(c) for c in (validated_subset if validated_subset is not None else df.columns)]
    dedup_audit = DeduplicationAudit(
        key_columns=key_cols_str,
        keep=keep,
        rows_before=int(len(df)),
        rows_after=int(len(cleaned)),
        duplicates_removed=int(len(df) - len(cleaned)),
    )
    report = _build_single_step_report(df, cleaned, deduplication_audit=dedup_audit)
    return cleaned, report


def generate_cleaning_script(
    *,
    whitespace_columns: Sequence[Any] = (),
    currency_columns: Sequence[Any] = (),
    date_columns: Sequence[Any] = (),
    date_dayfirst_map: dict[str, bool] | None = None,
    dedup_subset: Sequence[Any] | None = None,
    dedup_keep: KeepOption = "first",
    apply_whitespace: bool = True,
    apply_currency: bool = True,
    apply_dates: bool = True,
    apply_deduplication: bool = True,
) -> str:
    """Gera o script Python exato correspondente ao plano de limpeza auditado."""
    lines = [
        "import pandas as pd",
        "from src.cleaner import (",
        "    clean_whitespace,",
        "    clean_brl_currency,",
        "    clean_mixed_dates,",
        "    deduplicate_rows,",
        ")",
        "",
        "df_clean = df.copy()",
    ]

    ws_cols = list(whitespace_columns)
    cur_cols = list(currency_columns)
    dt_cols = list(date_columns)

    if apply_whitespace and ws_cols:
        lines.append(f"df_clean, _ = clean_whitespace(df_clean, columns={ws_cols!r})")
    if apply_currency and cur_cols:
        lines.append(f"df_clean, _ = clean_brl_currency(df_clean, columns={cur_cols!r})")
    if apply_dates and dt_cols:
        if date_dayfirst_map:
            lines.append(f"# Formatos detectados (dayfirst): {date_dayfirst_map!r}")
        lines.append(f"df_clean, _ = clean_mixed_dates(df_clean, columns={dt_cols!r})")
    if apply_deduplication:
        subset_repr = repr(list(dedup_subset)) if dedup_subset is not None else "None"
        lines.append(
            f"df_clean, _ = deduplicate_rows(df_clean, subset={subset_repr}, keep={dedup_keep!r})"
        )

    return "\n".join(lines)


def clean_dataframe(
    df: pd.DataFrame,
    *,
    whitespace_columns: Sequence[Any] | None = None,
    currency_columns: Sequence[Any] | None = None,
    date_columns: Sequence[Any] | None = None,
    dedup_subset: Sequence[Any] | None = None,
    dedup_keep: KeepOption = "first",
    ambiguous_dayfirst: bool = True,
    apply_whitespace: bool = True,
    apply_currency: bool = True,
    apply_dates: bool = True,
    apply_deduplication: bool = True,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Executa o pipeline completo de limpeza em cópia do DataFrame com relatório único."""
    before_snapshot = _snapshot_dataframe(df)
    current = df.copy()

    detected_dates = detect_date_columns(current) if date_columns is None else _validate_columns(current, date_columns)
    detected_currency = (
        detect_currency_columns(current, exclude_columns=detected_dates)
        if currency_columns is None
        else _validate_columns(current, currency_columns)
    )
    detected_ws = (
        detect_whitespace_columns(current)
        if whitespace_columns is None
        else _validate_columns(current, whitespace_columns)
    )

    ws_audits: list[ColumnCleaningAudit] = []
    cur_audits: list[ColumnCleaningAudit] = []
    dt_audits: list[ColumnCleaningAudit] = []
    dedup_audit: DeduplicationAudit | None = None

    if apply_whitespace and detected_ws:
        current, ws_rep = clean_whitespace(current, columns=detected_ws)
        ws_audits = ws_rep.whitespace_audits

    if apply_currency and detected_currency:
        current, cur_rep = clean_brl_currency(current, columns=detected_currency)
        cur_audits = cur_rep.currency_audits

    if apply_dates and detected_dates:
        current, dt_rep = clean_mixed_dates(
            current, columns=detected_dates, ambiguous_dayfirst=ambiguous_dayfirst
        )
        dt_audits = dt_rep.date_audits

    if apply_deduplication:
        current, dedup_rep = deduplicate_rows(current, subset=dedup_subset, keep=dedup_keep)
        dedup_audit = dedup_rep.deduplication_audit

    dayfirst_map = {
        a.column: bool(a.dayfirst_used) for a in dt_audits if a.dayfirst_used is not None
    }
    script = generate_cleaning_script(
        whitespace_columns=detected_ws,
        currency_columns=detected_currency,
        date_columns=detected_dates,
        date_dayfirst_map=dayfirst_map,
        dedup_subset=dedup_subset,
        dedup_keep=dedup_keep,
        apply_whitespace=apply_whitespace,
        apply_currency=apply_currency,
        apply_dates=apply_dates,
        apply_deduplication=apply_deduplication,
    )

    all_audits = [*ws_audits, *cur_audits, *dt_audits]
    report = CleaningReport(
        before=before_snapshot,
        after=_snapshot_dataframe(current),
        whitespace_audits=ws_audits,
        currency_audits=cur_audits,
        date_audits=dt_audits,
        deduplication_audit=dedup_audit,
        ambiguous_date_columns=[a.column for a in dt_audits if a.is_ambiguous],
        warnings=[a.warning for a in all_audits if a.warning],
        executed_script=script,
    )
    return current, report


def analyze_cleaning(
    df: pd.DataFrame,
    *,
    whitespace_columns: Sequence[Any] | None = None,
    currency_columns: Sequence[Any] | None = None,
    date_columns: Sequence[Any] | None = None,
    dedup_subset: Sequence[Any] | None = None,
    dedup_keep: KeepOption = "first",
    ambiguous_dayfirst: bool = True,
) -> CleaningDiagnosis:
    """Executa diagnóstico pré-limpeza (dry-run) sem modificar o DataFrame original."""
    snapshot = _snapshot_dataframe(df)
    _, preview_report = clean_dataframe(
        df,
        whitespace_columns=whitespace_columns,
        currency_columns=currency_columns,
        date_columns=date_columns,
        dedup_subset=dedup_subset,
        dedup_keep=dedup_keep,
        ambiguous_dayfirst=ambiguous_dayfirst,
    )

    ws_cols = [a.column for a in preview_report.whitespace_audits]
    cur_cols = [a.column for a in preview_report.currency_audits]
    dt_cols = [a.column for a in preview_report.date_audits]
    resolved_subset = (
        preview_report.deduplication_audit.key_columns
        if preview_report.deduplication_audit
        else [str(c) for c in df.columns]
    )

    return CleaningDiagnosis(
        snapshot=snapshot,
        whitespace_columns=ws_cols,
        currency_columns=cur_cols,
        date_columns=dt_cols,
        dedup_subset=resolved_subset,
        dedup_keep=dedup_keep,
        preview_report=preview_report,
        generated_script=preview_report.executed_script,
    )
