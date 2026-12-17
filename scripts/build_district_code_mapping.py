"""Bangun tabel referensi ``kecamatan -> district_code`` 6 digit.

Sumber terbuka: https://wilayah.id (kode wilayah Kemendagri/BPS).
Kode bertitik seperti ``35.78.01`` dinormalisasi menjadi ``357801`` agar selaras
dengan kontrak ``ShippingRequestSchema`` (6 digit, mis. ``317404``).

Pemakaian:
    python scripts/build_district_code_mapping.py --output data/district_code_mapping.json

Skrip ini hanya mengambil data publik; tidak ada kredensial yang dibutuhkan.
Jika sumber tidak dapat dijangkau, file lama (bila ada) tidak ditimpa.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

BASE_URL = "https://wilayah.id/api"
MAX_WORKERS = 8
TIMEOUT_SEC = 25
RETRIES = 3


def _get_json(url: str) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(RETRIES):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "procurement-recommender/1.0"}
            )
            with urllib.request.urlopen(request, timeout=TIMEOUT_SEC) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("data"), list):
                return payload
            raise ValueError("Format respons tidak dikenal")
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Gagal mengambil {url}: {last_error}")


def build_mapping() -> list[dict[str, str]]:
    provinces = _get_json(f"{BASE_URL}/provinces.json")["data"]
    regencies: list[tuple[str, str, str]] = []  # (code, name, province)
    for province in provinces:
        data = _get_json(f"{BASE_URL}/regencies/{province['code']}.json")["data"]
        for regency in data:
            regencies.append((regency["code"], regency["name"], province["name"]))
        print(f"provinsi {province['code']} {province['name']}: {len(data)} kab/kota", flush=True)

    rows: list[dict[str, str]] = []

    def fetch_districts(item: tuple[str, str, str]) -> list[dict[str, str]]:
        code, name, province = item
        data = _get_json(f"{BASE_URL}/districts/{code}.json")["data"]
        result = []
        for district in data:
            district_code = str(district["code"]).replace(".", "").strip()
            if len(district_code) != 6 or not district_code.isdigit():
                continue
            result.append(
                {
                    "district_code": district_code,
                    "district_name": str(district["name"]).strip(),
                    "city": name,
                    "province": province,
                }
            )
        return result

    completed = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(fetch_districts, item): item for item in regencies}
        for future in as_completed(futures):
            item = futures[future]
            try:
                rows.extend(future.result())
            except Exception as exc:  # noqa: BLE001
                print(f"LEWAT {item[0]} {item[1]}: {exc}", flush=True)
            completed += 1
            if completed % 50 == 0:
                print(f"progres {completed}/{len(regencies)} kab/kota", flush=True)

    rows.sort(key=lambda row: (row["province"], row["city"], row["district_name"]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="data/district_code_mapping.json",
        help="Path file mapping (default: data/district_code_mapping.json)",
    )
    args = parser.parse_args()
    rows = build_mapping()
    if not rows:
        raise SystemExit("Tidak ada data kecamatan yang berhasil diambil; file tidak ditulis.")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "https://wilayah.id (kode wilayah Kemendagri/BPS)",
        "format": "district_code 6 digit tanpa titik",
        "districts": rows,
    }
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"Tersimpan: {output} ({len(rows)} kecamatan)")


if __name__ == "__main__":
    main()
