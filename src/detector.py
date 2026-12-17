"""Módulo de diagnóstico automático local para arquivos tabulares (CSV, TXT, XLSX).

Todo o processamento ocorre 100% localmente, sem envio de dados ou amostras
para APIs externas.
"""

from __future__ import annotations

import codecs
import csv
import io
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Literal

import pandas as pd
from charset_normalizer import from_bytes

SUPPORTED_TEXT_EXTENSIONS = {".csv", ".txt"}
SUPPORTED_EXCEL_EXTENSIONS = {".xlsx"}
SUPPORTED_EXTENSIONS = SUPPORTED_TEXT_EXTENSIONS | SUPPORTED_EXCEL_EXTENSIONS
CANDIDATE_SEPARATORS = [",", ";", "\t", "|"]

SEPARATOR_LABELS = {
    ",": "Vírgula (,)",
    ";": "Ponto e vírgula (;)",
    "\t": "Tabulação (\\t)",
    "|": "Pipe (|)",
}

COMMON_MANUAL_ENCODINGS: tuple[str, ...] = (
    "utf-8",
    "utf-8-sig",
    "cp1252",
    "latin-1",
    "iso-8859-1",
    "cp850",
    "utf-16",
    "utf-16-le",
    "utf-16-be",
    "big5",
    "gb2312",
    "gb18030",
    "shift_jis",
    "euc-jp",
    "euc-kr",
)

_CJK_ENCODINGS: frozenset[str] = frozenset(
    {
        "big5",
        "big5hkscs",
        "cp932",
        "cp949",
        "cp950",
        "euc_jp",
        "euc_jis_2004",
        "euc_jisx0213",
        "euc_kr",
        "gb2312",
        "gbk",
        "gb18030",
        "hz",
        "iso2022_jp",
        "iso2022_jp_1",
        "iso2022_jp_2",
        "iso2022_jp_2004",
        "iso2022_jp_3",
        "iso2022_jp_ext",
        "iso2022_kr",
        "johab",
        "shift_jis",
        "shift_jis_2004",
        "shift_jisx0213",
    }
)


@dataclass(frozen=True)
class RowInconsistency:
    """Representa uma inconsistência estrutural de colunas sem expor valores."""

    line_number: int
    expected_columns: int
    found_columns: int


@dataclass
class FileDiagnosis:
    """Resultado do diagnóstico automático de um arquivo tabular."""

    file_name: str
    file_type: Literal["csv", "txt", "xlsx"]
    file_size_bytes: int
    encoding: str | None = None
    encoding_confidence: float = 0.0
    separator: str | None = None
    separator_confidence: float = 0.0
    header_row: int = 0
    expected_columns: int = 0
    sample_row_count: int = 0
    inconsistent_rows: list[RowInconsistency] = field(default_factory=list)
    sheet_names: list[str] = field(default_factory=list)
    selected_sheet: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def has_inconsistencies(self) -> bool:
        return len(self.inconsistent_rows) > 0


@dataclass(frozen=True)
class ReadingProfile:
    """Perfil de leitura configurável baseado no diagnóstico."""

    profile_id: Literal["auto", "tolerant", "manual"]
    label: str
    description: str
    encoding: str | None
    separator: str | None
    header_row: int
    on_bad_lines: Literal["error", "warn", "skip"] = "error"
    sheet_name: str | None = None
    available_encodings: tuple[str, ...] = ()


def _read_source_bytes(
    source: str | Path | bytes | bytearray | BinaryIO,
    filename: str | None = None,
) -> tuple[bytes, str]:
    """Lê bytes da fonte de entrada e resolve o nome do arquivo."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {path}")
        return path.read_bytes(), filename or path.name

    if isinstance(source, (bytes, bytearray)):
        if not filename:
            raise ValueError("Informe 'filename' ao passar bytes diretamente.")
        return bytes(source), filename

    if hasattr(source, "read"):
        pos = source.tell() if hasattr(source, "tell") else None
        raw = source.read()
        if pos is not None and hasattr(source, "seek"):
            source.seek(pos)
        resolved_name = filename or getattr(source, "name", None)
        if not resolved_name:
            raise ValueError("Não foi possível identificar o nome do arquivo.")
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        return raw, str(resolved_name)

    raise TypeError(f"Tipo de entrada não suportado: {type(source).__name__}")


def _resolve_file_type(file_name: str) -> Literal["csv", "txt", "xlsx"]:
    ext = Path(file_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Extensão '{ext or '(sem extensão)'}' não suportada. Use: {supported}")
    return ext.lstrip(".")  # type: ignore[return-value]


def _is_cjk_encoding(encoding_name: str) -> bool:
    normalized = encoding_name.lower().replace("-", "_")
    return normalized in _CJK_ENCODINGS


def _try_strict_utf8(raw_bytes: bytes, sample_size: int) -> bool:
    """Verifica se a amostra é UTF-8 válido estrito, tolerando corte no fim do buffer."""
    sample = raw_bytes[:sample_size]
    for trim in range(4):
        chunk = sample[: len(sample) - trim] if trim else sample
        try:
            chunk.decode("utf-8", errors="strict")
            # Só aceita corte se realmente havia mais bytes além do limite da amostra.
            return trim == 0 or len(raw_bytes) > sample_size
        except UnicodeDecodeError as exc:
            if exc.reason == "unexpected end of data" and len(raw_bytes) > sample_size and trim < 3:
                continue
            return False
    return False


def _has_invalid_control_chars(text: str, *, allow_c1: bool = False) -> bool:
    for ch in text:
        code = ord(ch)
        if code < 0x20 and ch not in ("\t", "\n", "\r"):
            return True
        if code == 0x7F:
            return True
        if not allow_c1 and 0x80 <= code <= 0x9F:
            return True
    return False


def _is_cp1252_or_latin1_compatible(sample: bytes) -> str | None:
    """Retorna 'cp1252' ou 'latin-1' se os bytes forem texto ocidental válido."""
    try:
        decoded = sample.decode("cp1252", errors="strict")
        if not _has_invalid_control_chars(decoded):
            return "cp1252"
    except UnicodeDecodeError:
        pass

    try:
        decoded_latin1 = sample.decode("iso-8859-1", errors="strict")
        if not _has_invalid_control_chars(decoded_latin1, allow_c1=False):
            return "latin-1"
    except UnicodeDecodeError:
        pass

    return None


def detect_encoding(raw_bytes: bytes, sample_size: int = 131_072) -> tuple[str, float, list[str]]:
    """Detecta localmente o encoding de bytes de texto."""
    warnings: list[str] = []
    if not raw_bytes:
        warnings.append("Arquivo vazio; assumindo UTF-8.")
        return "utf-8", 1.0, warnings

    if raw_bytes.startswith(codecs.BOM_UTF8):
        try:
            raw_bytes[:sample_size].decode("utf-8-sig", errors="strict")
            return "utf-8-sig", 1.0, warnings
        except UnicodeDecodeError:
            warnings.append("BOM UTF-8 encontrado, mas há bytes inválidos para UTF-8.")

    if raw_bytes.startswith(codecs.BOM_UTF16_LE):
        return "utf-16-le", 1.0, warnings
    if raw_bytes.startswith(codecs.BOM_UTF16_BE):
        return "utf-16-be", 1.0, warnings

    sample = raw_bytes[:sample_size]

    # 1. Tenta UTF-8 estrito primeiro.
    if _try_strict_utf8(raw_bytes, sample_size):
        is_pure_ascii = all(b < 128 for b in sample)
        confidence = 0.90 if is_pure_ascii else 0.98
        return "utf-8", confidence, warnings

    western_compat = _is_cp1252_or_latin1_compatible(sample)

    # 2. Detector automático, rejeitando CJK/falsos positivos quando incompatível ou com baixa confiança.
    matches = from_bytes(sample)
    has_null_bytes = b"\x00" in sample
    filtered_matches = []
    for match in matches:
        norm_enc = match.encoding.lower().replace("-", "_")
        if norm_enc.startswith(("utf_16", "utf_32")) and not has_null_bytes:
            continue
        if _is_cjk_encoding(match.encoding):
            low_confidence = match.chaos > 0.15 or match.coherence < 0.5
            if low_confidence or western_compat is not None:
                continue
        if western_compat is not None and (match.chaos > 0.05 or (match.coherence == 0.0 and match.language == "Unknown")):
            continue
        filtered_matches.append(match)

    if filtered_matches:
        preferred_order = {
            "utf_8": 0,
            "utf-8": 0,
            "cp1252": 1,
            "windows-1252": 1,
            "latin_1": 2,
            "iso8859-1": 2,
            "iso8859_1": 2,
            "iso-8859-1": 2,
            "cp850": 3,
        }
        best = filtered_matches[0]
        tied = [
            m
            for m in filtered_matches
            if abs(m.chaos - best.chaos) <= 0.005
            and (best.coherence - m.coherence) <= 0.01
        ]
        if tied:
            tied.sort(key=lambda m: preferred_order.get(m.encoding.lower(), 100))
            best = tied[0]

        detected = best.encoding.lower()
        if detected == "ascii":
            detected = "utf-8"
        elif detected in {"latin_1", "iso8859-1", "iso8859_1", "iso-8859-1"}:
            # Em bases em português no Windows, cp1252 é superconjunto comum de latin-1.
            detected = "cp1252"

        confidence = round(max(0.0, min(1.0, 1.0 - best.chaos)), 2)
        try:
            sample.decode(detected)
            return detected, confidence, warnings
        except (UnicodeDecodeError, LookupError):
            pass

    # 3. Fallback principal para cp1252 / latin-1.
    for fallback in ("cp1252", "latin-1"):
        try:
            sample.decode(fallback, errors="strict")
            warnings.append(
                f"Encoding não identificado com alta confiança pelo detector; usando '{fallback}'."
            )
            return fallback, 0.75 if fallback == western_compat else 0.5, warnings
        except UnicodeDecodeError:
            continue

    warnings.append("Falha na decodificação padrão; usando 'latin-1' como fallback seguro.")
    return "latin-1", 0.3, warnings


def _score_separator(lines: list[str], sep: str) -> tuple[int, float, int]:
    """Avalia consistência de colunas para um separador usando csv.reader."""
    try:
        parsed = list(csv.reader(lines, delimiter=sep))
    except csv.Error:
        return 0, 0.0, 0

    col_counts = [len(row) for row in parsed if row]
    if not col_counts:
        return 0, 0.0, 0

    counts_gt_one = [c for c in col_counts if c > 1]
    if not counts_gt_one:
        return 1, 0.0, 0

    freq = Counter(counts_gt_one)
    modal_cols, modal_hits = freq.most_common(1)[0]
    consistency = modal_hits / len(col_counts)
    return modal_cols, consistency, modal_hits


def detect_separator(text_sample: str) -> tuple[str, float, list[str]]:
    """Detecta o separador mais provável combinando csv.Sniffer e heurística de colunas."""
    warnings: list[str] = []
    lines = [line for line in text_sample.splitlines() if line.strip()][:80]
    if not lines:
        warnings.append("Sem linhas não vazias para detectar separador; assumindo ','.")
        return ",", 0.0, warnings

    sniffed_sep: str | None = None
    try:
        dialect = csv.Sniffer().sniff("\n".join(lines[:30]), delimiters="".join(CANDIDATE_SEPARATORS))
        if dialect.delimiter in CANDIDATE_SEPARATORS:
            sniffed_sep = dialect.delimiter
    except csv.Error:
        sniffed_sep = None

    scores: list[tuple[float, int, int, str]] = []
    for sep in CANDIDATE_SEPARATORS:
        modal_cols, consistency, modal_hits = _score_separator(lines, sep)
        if modal_cols > 1:
            bonus = 0.08 if sep == sniffed_sep else 0.0
            scores.append((consistency + bonus, modal_hits, modal_cols, sep))

    if not scores:
        fallback_sep = sniffed_sep or ","
        warnings.append(
            "Apenas 1 coluna detectada na amostra; verifique se o separador é diferente dos padrões."
        )
        return fallback_sep, 0.35 if sniffed_sep else 0.25, warnings

    scores.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    best_score, _, _, best_sep = scores[0]
    confidence = round(min(1.0, best_score), 2)
    return best_sep, confidence, warnings


def _analyze_text_structure(
    text: str,
    separator: str,
    max_lines: int = 1000,
    max_inconsistency_examples: int = 20,
) -> tuple[int, int, int, list[RowInconsistency]]:
    """Identifica a linha provável de cabeçalho e inconsistências de largura de coluna."""
    all_lines = text.splitlines()
    non_empty_indices = [idx for idx, line in enumerate(all_lines[:max_lines]) if line.strip()]
    if not non_empty_indices:
        return 0, 0, 0, []

    sample_lines = [all_lines[idx] for idx in non_empty_indices]
    parsed_rows = list(csv.reader(sample_lines, delimiter=separator))

    col_counts = [len(row) for row in parsed_rows]
    multi_col_counts = [c for c in col_counts if c > 1]
    if multi_col_counts:
        expected_cols = Counter(multi_col_counts).most_common(1)[0][0]
    else:
        expected_cols = Counter(col_counts).most_common(1)[0][0]

    header_pos = 0
    for pos, count in enumerate(col_counts):
        if count == expected_cols:
            header_pos = pos
            break

    header_row_index = non_empty_indices[header_pos]
    inconsistencies: list[RowInconsistency] = []
    for pos in range(header_pos, len(parsed_rows)):
        found_cols = len(parsed_rows[pos])
        if found_cols != expected_cols:
            if len(inconsistencies) < max_inconsistency_examples:
                inconsistencies.append(
                    RowInconsistency(
                        line_number=non_empty_indices[pos] + 1,
                        expected_columns=expected_cols,
                        found_columns=found_cols,
                    )
                )

    return header_row_index, expected_cols, len(parsed_rows) - header_pos, inconsistencies


def _diagnose_xlsx(raw_bytes: bytes, file_name: str, file_size: int) -> FileDiagnosis:
    """Diagnostica estrutura básica de arquivos Excel (.xlsx) localmente."""
    import openpyxl

    warnings: list[str] = []
    wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
    try:
        sheet_names = list(wb.sheetnames)
        if not sheet_names:
            warnings.append("Planilha sem abas visíveis.")
            return FileDiagnosis(
                file_name=file_name,
                file_type="xlsx",
                file_size_bytes=file_size,
                sheet_names=[],
                warnings=warnings,
            )

        first_sheet = sheet_names[0]
        ws = wb[first_sheet]
        row_lengths: list[tuple[int, int]] = []
        for idx, row in enumerate(ws.iter_rows(values_only=True)):
            if idx >= 500:
                break
            if any(cell is not None and str(cell).strip() != "" for cell in row):
                # Conta até a última célula preenchida para não inflar por formatação vazia à direita.
                last_non_empty = max(
                    i for i, cell in enumerate(row) if cell is not None and str(cell).strip() != ""
                )
                row_lengths.append((idx, last_non_empty + 1))

        if not row_lengths:
            warnings.append(f"A aba '{first_sheet}' está vazia.")
            return FileDiagnosis(
                file_name=file_name,
                file_type="xlsx",
                file_size_bytes=file_size,
                sheet_names=sheet_names,
                selected_sheet=first_sheet,
                warnings=warnings,
            )

        expected_cols = Counter(length for _, length in row_lengths).most_common(1)[0][0]
        header_row = next(
            (idx for idx, length in row_lengths if length == expected_cols),
            row_lengths[0][0],
        )
        inconsistencies = [
            RowInconsistency(line_number=idx + 1, expected_columns=expected_cols, found_columns=length)
            for idx, length in row_lengths
            if idx >= header_row and length != expected_cols
        ][:20]

        return FileDiagnosis(
            file_name=file_name,
            file_type="xlsx",
            file_size_bytes=file_size,
            header_row=header_row,
            expected_columns=expected_cols,
            sample_row_count=len([1 for idx, _ in row_lengths if idx >= header_row]),
            inconsistent_rows=inconsistencies,
            sheet_names=sheet_names,
            selected_sheet=first_sheet,
            warnings=warnings,
        )
    finally:
        wb.close()


def diagnose_file(
    source: str | Path | bytes | bytearray | BinaryIO,
    filename: str | None = None,
) -> FileDiagnosis:
    """Executa diagnóstico automático completo (encoding, separador, cabeçalho e inconsistências)."""
    raw_bytes, resolved_name = _read_source_bytes(source, filename=filename)
    file_type = _resolve_file_type(resolved_name)
    file_size = len(raw_bytes)

    if file_type == "xlsx":
        return _diagnose_xlsx(raw_bytes, resolved_name, file_size)

    encoding, enc_conf, enc_warnings = detect_encoding(raw_bytes)
    text_sample = raw_bytes[:262_144].decode(encoding, errors="replace")
    separator, sep_conf, sep_warnings = detect_separator(text_sample)
    header_row, expected_cols, sample_rows, inconsistencies = _analyze_text_structure(
        text_sample, separator
    )

    warnings = [*enc_warnings, *sep_warnings]
    if header_row > 0:
        warnings.append(
            f"Possíveis linhas de título/metadados antes do cabeçalho (linha sugerida: {header_row + 1})."
        )
    if inconsistencies:
        warnings.append(
            f"Detectadas {len(inconsistencies)} linha(s) na amostra com quantidade de colunas diferente de {expected_cols}."
        )

    return FileDiagnosis(
        file_name=resolved_name,
        file_type=file_type,
        file_size_bytes=file_size,
        encoding=encoding,
        encoding_confidence=enc_conf,
        separator=separator,
        separator_confidence=sep_conf,
        header_row=header_row,
        expected_columns=expected_cols,
        sample_row_count=sample_rows,
        inconsistent_rows=inconsistencies,
        warnings=warnings,
    )


def suggest_reading_profiles(diagnosis: FileDiagnosis) -> list[ReadingProfile]:
    """Gera os 3 perfis interativos de leitura com base no diagnóstico."""
    sep_label = SEPARATOR_LABELS.get(diagnosis.separator or "", repr(diagnosis.separator))
    if diagnosis.file_type == "xlsx":
        return [
            ReadingProfile(
                profile_id="auto",
                label="Leitura Automática Detectada",
                description=f"Aba '{diagnosis.selected_sheet or ''}' com cabeçalho na linha {diagnosis.header_row + 1}.",
                encoding=None,
                separator=None,
                header_row=diagnosis.header_row,
                on_bad_lines="error",
                sheet_name=diagnosis.selected_sheet,
            ),
            ReadingProfile(
                profile_id="tolerant",
                label="Leitura Tolerante",
                description="Lê a planilha mantendo células vazias/irregulares para tratamento posterior.",
                encoding=None,
                separator=None,
                header_row=diagnosis.header_row,
                on_bad_lines="skip",
                sheet_name=diagnosis.selected_sheet,
            ),
            ReadingProfile(
                profile_id="manual",
                label="Configuração Manual",
                description="Permite escolher manualmente a aba e a linha de cabeçalho.",
                encoding=None,
                separator=None,
                header_row=diagnosis.header_row,
                on_bad_lines="error",
                sheet_name=diagnosis.selected_sheet,
            ),
        ]

    return [
        ReadingProfile(
            profile_id="auto",
            label="Leitura Automática Detectada",
            description=(
                f"Encoding {diagnosis.encoding}, separador {sep_label}, "
                f"cabeçalho na linha {diagnosis.header_row + 1}."
            ),
            encoding=diagnosis.encoding,
            separator=diagnosis.separator,
            header_row=diagnosis.header_row,
            on_bad_lines="error",
        ),
        ReadingProfile(
            profile_id="tolerant",
            label="Leitura Tolerante (Ignorando Linhas Quebradas)",
            description=(
                f"Usa {diagnosis.encoding} e {sep_label}, ignorando linhas malformadas durante a leitura."
            ),
            encoding=diagnosis.encoding,
            separator=diagnosis.separator,
            header_row=diagnosis.header_row,
            on_bad_lines="skip",
        ),
        ReadingProfile(
            profile_id="manual",
            label="Leitura com Configuração Manual",
            description="Permite ajustar manualmente encoding, separador e linha de cabeçalho.",
            encoding=diagnosis.encoding,
            separator=diagnosis.separator,
            header_row=diagnosis.header_row,
            on_bad_lines="error",
            available_encodings=COMMON_MANUAL_ENCODINGS,
        ),
    ]


def load_with_profile(
    source: str | Path | bytes | bytearray | BinaryIO,
    profile: ReadingProfile,
    filename: str | None = None,
) -> pd.DataFrame:
    """Carrega o arquivo tabular em DataFrame conforme o perfil de leitura escolhido."""
    raw_bytes, resolved_name = _read_source_bytes(source, filename=filename)
    file_type = _resolve_file_type(resolved_name)

    if file_type == "xlsx":
        return pd.read_excel(
            io.BytesIO(raw_bytes),
            sheet_name=profile.sheet_name or 0,
            header=profile.header_row,
            engine="openpyxl",
        )

    return pd.read_csv(
        io.BytesIO(raw_bytes),
        encoding=profile.encoding or "utf-8",
        sep=profile.separator or ",",
        header=profile.header_row,
        on_bad_lines=profile.on_bad_lines,
        engine="python" if profile.on_bad_lines == "skip" else "c",
    )
