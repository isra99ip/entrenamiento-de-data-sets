"""Limpieza inicial de datasets de Booking y TripAdvisor sin dependencias externas."""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


LOGGER = logging.getLogger(__name__)
ALLOWED_TYPES = {
    "hotel",
    "hostal",
    "b&b",
    "departamento turistico",
    "departamento turístico",
    "lodge",
    "apart-hotel",
}
ADDRESS_ABBREVIATIONS = {
    "av.": "avenida",
    "jr.": "jirón",
    "urb.": "urbanización",
    "cll": "calle",
}


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def latest_raw_file(source: str, base_dir: Path = Path("data/raw")) -> Path | None:
    source_dir = base_dir / source
    dated_dirs = sorted([d for d in source_dir.iterdir() if d.is_dir()]) if source_dir.exists() else []
    if not dated_dirs:
        return None
    candidate = dated_dirs[-1] / f"{source}_raw.jsonl"
    return candidate if candidate.exists() else None


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def normalize_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.strip().split())


def normalize_address(text: str) -> str:
    lower = text.lower()
    for abbr, replacement in ADDRESS_ABBREVIATIONS.items():
        lower = lower.replace(abbr, replacement)
    return lower


def filter_records(records: Iterable[Dict[str, object]], source: str, district_filter: str) -> List[Dict[str, object]]:
    cleaned: List[Dict[str, object]] = []
    district_lower = district_filter.lower()
    for record in records:
        nombre_norm = normalize_text(record.get("nombre_comercial"))
        direccion_norm = normalize_address(normalize_text(record.get("direccion_raw")))
        tipo_norm = normalize_text(record.get("tipo_establecimiento")).lower()
        distrito_norm = normalize_text(record.get("distrito")).lower()

        if not nombre_norm or not direccion_norm:
            continue
        if district_lower not in distrito_norm and "cusco" not in direccion_norm:
            continue
        if tipo_norm not in ALLOWED_TYPES:
            continue

        enriched = dict(record)
        enriched["nombre_normalizado"] = nombre_norm.lower()
        enriched["direccion_normalizada"] = direccion_norm
        enriched["tipo_normalizado"] = tipo_norm
        enriched["source"] = source
        cleaned.append(enriched)
    # Duplicados intra-fuente
    seen: Dict[Tuple[str, str], int] = {}
    for rec in cleaned:
        key = (rec.get("nombre_normalizado", ""), rec.get("distrito", "").lower())
        seen[key] = seen.get(key, 0) + 1
    for rec in cleaned:
        key = (rec.get("nombre_normalizado", ""), rec.get("distrito", "").lower())
        rec["duplicado_intra_fuente"] = seen.get(key, 0) > 1
    return cleaned


def write_csv(records: List[Dict[str, object]], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for rec in records for k in rec.keys()}) if records else []
    with destination.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def process_source(source: str, district_filter: str) -> Tuple[List[Dict[str, object]], int]:
    file_path = latest_raw_file(source)
    if not file_path:
        LOGGER.warning("No se encontraron archivos raw para %s", source)
        return [], 0
    raw_records = read_jsonl(file_path)
    cleaned_records = filter_records(raw_records, source, district_filter)
    return cleaned_records, len(raw_records)


def main(district_filter: str = "cusco") -> None:
    setup_logging()
    LOGGER.info("Inicio de limpieza inicial para distrito '%s'", district_filter)

    booking_clean, raw_booking = process_source("booking", district_filter)
    tripadvisor_clean, raw_tripadvisor = process_source("tripadvisor", district_filter)

    write_csv(booking_clean, Path("data/staging/booking_clean.csv"))
    write_csv(tripadvisor_clean, Path("data/staging/tripadvisor_clean.csv"))

    LOGGER.info(
        "Resumen limpieza: N_raw_booking=%s, N_clean_booking=%s, N_raw_tripadvisor=%s, N_clean_tripadvisor=%s",
        raw_booking,
        len(booking_clean),
        raw_tripadvisor,
        len(tripadvisor_clean),
    )


if __name__ == "__main__":
    main()
