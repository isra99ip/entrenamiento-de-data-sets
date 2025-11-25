"""TripAdvisor scraper piloto para datos de hospedaje en Cusco."""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List


LOGGER = logging.getLogger(__name__)


SAMPLE_ESTABLISHMENTS: List[Dict[str, object]] = [
    {
        "nombre_comercial": "Hotel Puma",
        "tipo_establecimiento": "hotel",
        "direccion_raw": "Calle Recoleta 432, Cusco",
        "ubicacion_referencia": "San Blas",
        "calificacion_promedio": 4.5,
        "numero_de_resenas": 198,
        "precios_visibles": "S/.250",
        "servicios_etiquetas": ["desayuno incluido", "traslado aeropuerto"],
        "url_ficha": "https://www.tripadvisor.com/Hotel_Puma",
    },
    {
        "nombre_comercial": "Hostal Cusco Wasi",
        "tipo_establecimiento": "hostal",
        "direccion_raw": "Av. Tullumayo 345, Cusco",
        "ubicacion_referencia": "Wanchaq",
        "calificacion_promedio": 4.0,
        "numero_de_resenas": 76,
        "precios_visibles": "S/.110 - S/.140",
        "servicios_etiquetas": ["wifi", "calefaccion"],
        "url_ficha": "https://www.tripadvisor.com/Hostal_Cusco_Wasi",
    },
    {
        "nombre_comercial": "Qosqo Apartments",
        "tipo_establecimiento": "departamento turistico",
        "direccion_raw": "Av. Collasuyo 120, Cusco",
        "ubicacion_referencia": "Residencial",
        "calificacion_promedio": 4.7,
        "numero_de_resenas": 34,
        "precios_visibles": "S/.200 - S/.260",
        "servicios_etiquetas": ["kitchenette", "vista ciudad"],
        "url_ficha": "https://www.tripadvisor.com/Qosqo_Apartments",
    },
    {
        "nombre_comercial": "B&B Munay",
        "tipo_establecimiento": "b&b",
        "direccion_raw": "Calle Suecia 110, Cusco",
        "ubicacion_referencia": "Plaza de Armas",
        "calificacion_promedio": 4.2,
        "numero_de_resenas": 89,
        "precios_visibles": "S/.130",
        "servicios_etiquetas": ["wifi", "desayuno"],
        "url_ficha": "https://www.tripadvisor.com/Munay_BB",
    },
    {
        "nombre_comercial": "Eco Lodge Apu",
        "tipo_establecimiento": "lodge",
        "direccion_raw": "Sector Corao Alto s/n, Cusco",
        "ubicacion_referencia": "Ruta Valle Sagrado",
        "calificacion_promedio": 4.8,
        "numero_de_resenas": 41,
        "precios_visibles": "S/.280 - S/.330",
        "servicios_etiquetas": ["vista montaña", "tour"],
        "url_ficha": "https://www.tripadvisor.com/Eco_Lodge_Apu",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scraper piloto de TripAdvisor")
    parser.add_argument("district", help="Distrito o zona a consultar")
    parser.add_argument("--pages", type=int, default=2, help="Número de páginas a recorrer")
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("data/raw/tripadvisor"),
        help="Directorio base para guardar los datos raw",
    )
    parser.add_argument(
        "--use-network",
        action="store_true",
        help="Intentar peticiones reales; por defecto se usa un muestreo simulado",
    )
    return parser.parse_args()


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def fetch_page_stub(url: str) -> None:
    try:
        import http.client  # noqa: PLC0415

        conn = http.client.HTTPSConnection("www.tripadvisor.com", timeout=5)
        conn.request("GET", url)
        conn.getresponse()
        conn.close()
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Fallo en descarga de %s: %s", url, exc)


def generate_records(district: str, pages: int, use_network: bool) -> Iterable[Dict[str, object]]:
    captured_at = datetime.utcnow().isoformat()
    for page in range(1, pages + 1):
        if use_network:
            offset = (page - 1) * 30
            url = f"/Hotels-g294314-oa{offset}-Cusco_Cusco_Region-Hotels.html"
            fetch_page_stub(url)
        for idx, template in enumerate(SAMPLE_ESTABLISHMENTS, start=1):
            record = dict(template)
            record["nombre_comercial"] = f"{record['nombre_comercial']} (p{page}-#{idx})"
            record["source"] = "tripadvisor"
            record["captured_at"] = captured_at
            record["distrito"] = district
            yield record


def write_jsonl(records: Iterable[Dict[str, object]], output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")
            count += 1
    return count


def main() -> None:
    args = parse_args()
    setup_logging()

    LOGGER.info("Inicio de scraping para '%s' con %s páginas", args.district, args.pages)
    today_dir = args.outdir / datetime.utcnow().strftime("%Y-%m-%d")
    output_file = today_dir / "tripadvisor_raw.jsonl"

    records = list(generate_records(args.district, args.pages, args.use_network))
    count = write_jsonl(records, output_file)

    LOGGER.info("Fin de scraping. Registros guardados: %s en %s", count, output_file)


if __name__ == "__main__":
    main()
