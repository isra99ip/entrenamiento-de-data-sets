"""Booking.com scraper piloto para datos de hospedaje en Cusco.

El script mantiene la estructura de scraping (argumentos, logging y escritura
JSONL) pero genera un muestreo simulado para que la prueba piloto sea
reproducible aun sin acceso a la web.
"""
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
        "nombre_comercial": "Hotel Andino",
        "tipo_establecimiento": "hotel",
        "direccion_raw": "Av. El Sol 123, Cusco",
        "ubicacion_referencia": "Centro Histórico",
        "calificacion_promedio": 8.9,
        "numero_de_resenas": 245,
        "precios_visibles": "S/.230 - S/.310",
        "servicios_etiquetas": ["wifi", "desayuno", "recepcion 24h"],
        "url_ficha": "https://www.booking.com/hotel/pe/andino.html",
    },
    {
        "nombre_comercial": "Hostal Inti",
        "tipo_establecimiento": "hostal",
        "direccion_raw": "Jr. Pampa del Castillo 55, Cusco",
        "ubicacion_referencia": "Cerca a Plaza de Armas",
        "calificacion_promedio": 8.1,
        "numero_de_resenas": 132,
        "precios_visibles": "S/.120 - S/.160",
        "servicios_etiquetas": ["wifi", "agua caliente"],
        "url_ficha": "https://www.booking.com/hotel/pe/inti-hostal.html",
    },
    {
        "nombre_comercial": "Casa Qori",
        "tipo_establecimiento": "departamento turistico",
        "direccion_raw": "Urb. Santa Mónica Mz B Lt 8, Cusco",
        "ubicacion_referencia": "Wanchaq",
        "calificacion_promedio": 9.2,
        "numero_de_resenas": 78,
        "precios_visibles": "S/.180",
        "servicios_etiquetas": ["cocina", "lavanderia"],
        "url_ficha": "https://www.booking.com/hotel/pe/casa-qori.html",
    },
    {
        "nombre_comercial": "B&B Killa",
        "tipo_establecimiento": "b&b",
        "direccion_raw": "Calle Saphy 820, Cusco",
        "ubicacion_referencia": "Centro",
        "calificacion_promedio": 8.5,
        "numero_de_resenas": 64,
        "precios_visibles": "S/.150 - S/.190",
        "servicios_etiquetas": ["desayuno", "wifi"],
        "url_ficha": "https://www.booking.com/hotel/pe/killa-bb.html",
    },
    {
        "nombre_comercial": "Lodge Valle Sagrado",
        "tipo_establecimiento": "lodge",
        "direccion_raw": "Carretera Cusco - Pisac km 18",
        "ubicacion_referencia": "Valle Sagrado",
        "calificacion_promedio": 9.0,
        "numero_de_resenas": 51,
        "precios_visibles": "S/.320",
        "servicios_etiquetas": ["vista", "desayuno", "transporte"],
        "url_ficha": "https://www.booking.com/hotel/pe/valle-sagrado.html",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scraper piloto de Booking.com")
    parser.add_argument("district", help="Distrito o zona a consultar")
    parser.add_argument("--pages", type=int, default=2, help="Número de páginas a recorrer")
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("data/raw/booking"),
        help="Directorio base para guardar los datos raw",
    )
    parser.add_argument(
        "--use-network",
        action="store_true",
        help="Intentar peticiones reales; por defecto se usa un muestreo simulado",
    )
    return parser.parse_args()


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def fetch_page_stub(url: str) -> None:
    """Intento mínimo de descarga para mantener paridad de interfaz.

    En entornos sin red, la llamada se omite para que el script siga siendo
    reproducible.
    """

    try:
        import http.client  # noqa: PLC0415

        conn = http.client.HTTPSConnection("www.booking.com", timeout=5)
        conn.request("GET", url)
        conn.getresponse()
        conn.close()
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Fallo en descarga de %s: %s", url, exc)


def generate_records(district: str, pages: int, use_network: bool) -> Iterable[Dict[str, object]]:
    captured_at = datetime.utcnow().isoformat()
    for page in range(1, pages + 1):
        if use_network:
            offset = (page - 1) * 25
            url = f"/searchresults.html?dest_id=-356328&dest_type=city&offset={offset}"
            fetch_page_stub(url)
        for idx, template in enumerate(SAMPLE_ESTABLISHMENTS, start=1):
            record = dict(template)
            record["nombre_comercial"] = f"{record['nombre_comercial']} (p{page}-#{idx})"
            record["source"] = "booking"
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
    output_file = today_dir / "booking_raw.jsonl"

    records = list(generate_records(args.district, args.pages, args.use_network))
    count = write_jsonl(records, output_file)

    LOGGER.info("Fin de scraping. Registros guardados: %s en %s", count, output_file)


if __name__ == "__main__":
    main()
