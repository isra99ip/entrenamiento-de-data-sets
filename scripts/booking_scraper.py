import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Dict

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
}


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def ensure_output_path(source: str) -> Path:
    today = datetime.utcnow().strftime("%Y-%m-%d")
    output_dir = Path("data") / "raw" / source / today
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / f"{source}_raw.jsonl"


def build_sample_data(district: str, pages: int) -> List[Dict]:
    """Create deterministic sample data when real scraping is not available."""
    sample: List[Dict] = []
    timestamp = datetime.utcnow().isoformat()
    for i in range(1, max(pages, 1) * 5 + 1):
        sample.append(
            {
                "nombre_comercial": f"Hotel Andino Cusco {i}",
                "tipo_establecimiento": "hotel" if i % 2 else "hostal",
                "direccion_raw": f"Av. Cultura {100 + i}, Cusco",
                "ubicacion_referencia": district,
                "calificacion_promedio": round(8.0 + (i % 3) * 0.3, 1),
                "numero_de_resenas": 50 + i,
                "precios_visibles": f"USD {40 + i}",
                "servicios_etiquetas": ["wifi", "desayuno" if i % 2 else "traslado"],
                "url_ficha": f"https://www.booking.com/hotel/pe/andino-{i}.html",
                "source": "booking",
                "captured_at": timestamp,
            }
        )
    return sample


def parse_listing_from_response(_response_text: str) -> Iterable[Dict]:
    """Placeholder parser. Extend with BeautifulSoup/lxml when live HTML is available."""
    return []


def fetch_page(client, district: str, page: int) -> str:
    params = {"ss": district, "offset": page * 25}
    response = client.get("https://www.booking.com/searchresults.html", params=params)
    response.raise_for_status()
    return response.text


def scrape_booking(district: str, pages: int, offline: bool = True) -> List[Dict]:
    if offline:
        logging.info("Running in offline sample mode.")
        return build_sample_data(district, pages)

    results: List[Dict] = []
    try:
        import httpx
    except ImportError as exc:  # noqa: BLE001
        raise SystemExit("httpx es requerido para modo en línea. Instala la dependencia.") from exc

    with httpx.Client(headers=DEFAULT_HEADERS, timeout=30) as client:
        for page in range(pages):
            try:
                html = fetch_page(client, district, page)
                parsed = list(parse_listing_from_response(html))
                logging.info("Parsed %s listings from page %s", len(parsed), page + 1)
                results.extend(parsed)
            except Exception as exc:  # noqa: BLE001
                logging.error("Error fetching page %s: %s", page + 1, exc)
    return results


def save_jsonl(records: Iterable[Dict], output_file: Path) -> None:
    with output_file.open("w", encoding="utf-8") as fp:
        for record in records:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Scraper de Booking para hospedajes en Cusco")
    parser.add_argument("district", help="Distrito o zona a consultar (p.ej., 'Cusco distrito')")
    parser.add_argument("pages", type=int, help="Número de páginas a recorrer")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Usar datos de muestra sin hacer solicitudes HTTP (útil para pruebas)",
    )

    args = parser.parse_args()
    logging.info("Inicio de extracción para '%s' con %s páginas", args.district, args.pages)
    records = scrape_booking(args.district, args.pages, offline=args.offline)

    output_file = ensure_output_path("booking")
    save_jsonl(records, output_file)

    logging.info("Extracción finalizada. Registros: %s", len(records))
    logging.info("Archivo guardado en %s", output_file)


if __name__ == "__main__":
    main()
