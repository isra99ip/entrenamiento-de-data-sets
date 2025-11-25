import argparse
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

ALLOWED_TYPES = {
    "hotel",
    "hostal",
    "b&b",
    "bed_and_breakfast",
    "departamento",
    "departamento turistico",
    "departamento turístico",
    "lodge",
}

ABBREVIATIONS = {
    r"\bav\.\b": "avenida",
    r"\bjr\.\b": "jirón",
    r"\bcll\.\b": "calle",
}


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def normalize_text(value: str) -> str:
    text = value.strip().lower()
    for pattern, replacement in ABBREVIATIONS.items():
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"\s+", " ", text)
    return text


def load_jsonl_files(source: str) -> List[Dict]:
    raw_dir = Path("data") / "raw" / source
    files = sorted(raw_dir.rglob("*.jsonl"))
    records: List[Dict] = []
    for file in files:
        with file.open("r", encoding="utf-8") as fh:
            for line in fh:
                records.append(json.loads(line))
    return records


def apply_filters(records: List[Dict], district: str) -> List[Dict]:
    district_norm = normalize_text(district)
    filtered: List[Dict] = []
    for record in records:
        nombre = normalize_text(str(record.get("nombre_comercial", "")))
        direccion = normalize_text(str(record.get("direccion_raw", "")))
        ubicacion = normalize_text(str(record.get("ubicacion_referencia", "")))
        tipo = normalize_text(str(record.get("tipo_establecimiento", "")))

        if not nombre or not direccion:
            continue
        if ALLOWED_TYPES and tipo not in ALLOWED_TYPES:
            continue
        if district_norm not in ubicacion:
            continue

        clean_record = dict(record)
        clean_record["nombre_normalizado"] = nombre
        clean_record["direccion_normalizada"] = direccion
        clean_record["distrito_normalizado"] = ubicacion
        filtered.append(clean_record)

    duplicate_counter = Counter(
        f"{r['nombre_normalizado']}_{r['distrito_normalizado']}" for r in filtered
    )
    for record in filtered:
        key = f"{record['nombre_normalizado']}_{record['distrito_normalizado']}"
        record["duplicate_in_source"] = duplicate_counter[key] > 1
    return filtered


def save_clean(records: List[Dict], output_path: Path) -> None:
    if not records:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(records[0].keys())
    with output_path.open("w", encoding="utf-8") as fh:
        fh.write(",".join(fieldnames) + "\n")
        for record in records:
            row = [str(record.get(field, "")).replace("\n", " ") for field in fieldnames]
            fh.write(",".join(row) + "\n")


def null_percentage(records: List[Dict], field: str) -> float:
    if not records:
        return 0.0
    missing = sum(1 for r in records if r.get(field) in (None, ""))
    return (missing / len(records)) * 100


def summarize(raw_records: List[Dict], clean_records: List[Dict], source: str) -> Dict:
    summary = {
        "source": source,
        "raw_count": len(raw_records),
        "clean_count": len(clean_records),
        "nulls_raw": {
            field: null_percentage(raw_records, field)
            for field in ["calificacion_promedio", "numero_de_resenas", "direccion_raw", "nombre_comercial"]
        },
        "nulls_clean": {
            field: null_percentage(clean_records, field)
            for field in ["calificacion_promedio", "numero_de_resenas", "direccion_raw", "nombre_comercial"]
        },
    }
    return summary


def process_source(source: str, district: str, output_path: Path) -> Dict:
    raw_records = load_jsonl_files(source)
    clean_records = apply_filters(raw_records, district)
    save_clean(clean_records, output_path)
    report = summarize(raw_records, clean_records, source)
    logging.info(
        "%s: %s registros limpios de %s crudos",
        source.capitalize(),
        len(clean_records),
        len(raw_records),
    )
    return {"raw": raw_records, "clean": clean_records, "report": report}


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Limpieza inicial de datos de hospedajes")
    parser.add_argument("district", help="Distrito de interés, p.ej. 'Cusco distrito'")
    args = parser.parse_args()

    logging.info("Iniciando limpieza para distrito: %s", args.district)

    booking = process_source("booking", args.district, Path("data/staging/booking_clean.csv"))
    tripadvisor = process_source(
        "tripadvisor", args.district, Path("data/staging/tripadvisor_clean.csv")
    )

    report_path = Path("data/staging/quality_report.json")
    report_path.write_text(
        json.dumps([booking["report"], tripadvisor["report"]], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logging.info("Reporte de calidad guardado en %s", report_path)


if __name__ == "__main__":
    main()
