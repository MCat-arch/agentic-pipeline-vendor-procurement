"""Reverse geocoding Nominatim + lookup kode wilayah (docs/04 §3.1).

Kode wilayah TIDAK PERNAH dibangkitkan dari angka koordinat. Bila tabel
referensi lokal tidak tersedia atau nama wilayah tidak cocok, ``district_code``
dibiarkan ``None`` dengan ``mapping_source="unmapped"``.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import httpx

from app.services.quota_service import QuotaService, get_quota_service

TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
_PREFIXES = (
    "kecamatan",
    "kelurahan",
    "desa",
    "kota administrasi",
    "kota",
    "kabupaten administrasi",
    "kabupaten",
    "kab",
    "kec",
)


class NominatimError(RuntimeError):
    """Kegagalan layanan Nominatim."""


def normalize_region_name(value: Optional[str]) -> str:
    if not value:
        return ""
    text = str(value).lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    changed = True
    while changed and text:
        changed = False
        for prefix in _PREFIXES:
            if text == prefix:
                return ""
            if text.startswith(prefix + " "):
                text = text[len(prefix) + 1 :].strip()
                changed = True
                break
    return text


def _entry_code(entry: Any) -> Optional[str]:
    if isinstance(entry, str):
        return entry.strip() or None
    if isinstance(entry, dict):
        for key in ("district_code", "code", "id", "kemendagri_code", "bps_code"):
            value = entry.get(key)
            if value not in (None, ""):
                return str(value).strip()
    return None


def _build_lookup(mapping: Any) -> dict[str, dict[str, Optional[str]]]:
    """Dukung mapping dict (kec|kota -> code) maupun list objek wilayah."""
    exact: dict[str, Optional[str]] = {}
    district_only: dict[str, Optional[str]] = {}

    def add(district: Any, city: Any, code: Any) -> None:
        if code in (None, ""):
            return
        d_norm = normalize_region_name(district)
        c_norm = normalize_region_name(city)
        code_str = str(code).strip()
        if not d_norm and not c_norm:
            return
        if c_norm:
            key = f"{d_norm}|{c_norm}"
            exact[key] = code_str
        if d_norm:
            if d_norm in district_only:
                # Nama kecamatan ambigu lintas kota: jangan menebak.
                district_only[d_norm] = None
            else:
                district_only[d_norm] = code_str

    if isinstance(mapping, dict) and isinstance(mapping.get("districts"), list):
        mapping = mapping["districts"]
    if isinstance(mapping, dict) and isinstance(mapping.get("mapping"), (dict, list)):
        mapping = mapping["mapping"]

    if isinstance(mapping, list):
        for item in mapping:
            if not isinstance(item, dict):
                continue
            add(
                item.get("district_name") or item.get("kecamatan") or item.get("district"),
                item.get("city") or item.get("kota") or item.get("regency"),
                _entry_code(item),
            )
    elif isinstance(mapping, dict):
        for key, entry in mapping.items():
            if isinstance(key, str) and "|" in key:
                district, city = key.split("|", 1)
                add(district, city, _entry_code(entry))
            elif isinstance(entry, dict):
                add(
                    entry.get("district_name")
                    or entry.get("kecamatan")
                    or entry.get("district")
                    or key,
                    entry.get("city") or entry.get("kota") or entry.get("regency"),
                    _entry_code(entry),
                )
            elif "|" in str(key):
                district, city = str(key).split("|", 1)
                add(district, city, entry)
            else:
                add(key, None, entry)
    return {"exact": exact, "district_only": district_only}


def _load_mapping_file(path: Optional[str]) -> tuple[Any, Optional[str]]:
    if not path:
        return None, None
    file_path = Path(path)
    if not file_path.is_file():
        return None, None
    try:
        data = json.loads(file_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None, None
    source_name = file_path.name
    return data, f"local_reference:{source_name}"


class DistrictTool:
    """Resolve koordinat → nama wilayah → kode wilayah dari tabel referensi lokal."""

    provider_name = "nominatim"

    def __init__(
        self,
        *,
        base_url: str = "https://nominatim.openstreetmap.org",
        user_agent: str = "procurement-recommender/1.0",
        timeout_sec: float = 8.0,
        min_interval_sec: float = 1.0,
        max_retries: int = 1,
        retry_backoff_sec: float = 0.2,
        cache_repository: Optional[Any] = None,
        cache_ttl_hours: int = 720,
        mapping: Optional[Any] = None,
        mapping_path: Optional[str] = None,
        client: Optional[httpx.AsyncClient] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        quota_service: Optional[QuotaService] = None,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.user_agent = (user_agent or "").strip()
        self.timeout_sec = float(timeout_sec)
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_sec = float(retry_backoff_sec)
        self.cache = cache_repository
        self.cache_ttl_hours = max(1, int(cache_ttl_hours))
        self._client = client
        self._transport = transport
        self.quota = quota_service or get_quota_service()
        self._monotonic = monotonic
        self._sleep = sleep
        self._rate_lock = asyncio.Lock()
        self._last_request_at: Optional[float] = None

        file_mapping, file_source = _load_mapping_file(mapping_path)
        chosen = mapping if mapping is not None else file_mapping
        self._lookup = _build_lookup(chosen) if chosen is not None else {
            "exact": {},
            "district_only": {},
        }
        if chosen is None:
            self.mapping_source = "unmapped"
        elif mapping is not None:
            self.mapping_source = "injected_local_mapping"
        else:
            self.mapping_source = file_source or "local_reference"

    @property
    def has_mapping_table(self) -> bool:
        return bool(self._lookup["exact"] or self._lookup["district_only"])

    def _lookup_code(
        self, district_name: Optional[str], city: Optional[str]
    ) -> tuple[Optional[str], str]:
        d_norm = normalize_region_name(district_name)
        c_norm = normalize_region_name(city)
        if not d_norm:
            return None, "unmapped"
        if c_norm:
            code = self._lookup["exact"].get(f"{d_norm}|{c_norm}")
            if code:
                return code, self.mapping_source
        code = self._lookup["district_only"].get(d_norm)
        if code:
            return code, self.mapping_source
        return None, "unmapped"

    async def _respect_rate_limit(self) -> None:
        if self.min_interval_sec <= 0:
            return
        async with self._rate_lock:
            now = self._monotonic()
            if self._last_request_at is not None:
                remaining = self.min_interval_sec - (now - self._last_request_at)
                if remaining > 0:
                    await self._sleep(remaining)
                    now = self._monotonic()
            self._last_request_at = now

    def _make_client(self) -> httpx.AsyncClient:
        if self._client is not None:
            return self._client
        return httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout_sec), transport=self._transport
        )

    async def _reverse_geocode(
        self,
        latitude: float,
        longitude: float,
        *,
        request_id: Optional[str] = None,
        cache_key: Optional[str] = None,
    ) -> dict[str, Any]:
        if not self.user_agent:
            raise NominatimError("NOMINATIM_USER_AGENT wajib diisi")
        url = f"{self.base_url}/reverse"
        params = {
            "format": "jsonv2",
            "lat": f"{float(latitude):.7f}",
            "lon": f"{float(longitude):.7f}",
            "addressdetails": "1",
            "accept-language": "id",
        }
        headers = {"User-Agent": self.user_agent, "Accept": "application/json"}
        owns_client = self._client is None
        for index in range(self.max_retries + 1):
            has_more = index < self.max_retries
            await self._respect_rate_limit()
            try:
                client = self._make_client()
                try:
                    response = await client.get(
                        url, params=params, headers=headers, timeout=self.timeout_sec
                    )
                finally:
                    if owns_client:
                        await client.aclose()
            except httpx.TimeoutException as exc:
                if has_more:
                    self.quota.record(
                        provider="nominatim",
                        vendor_id=cache_key,
                        request_id=request_id,
                        status="retry",
                        metadata={"reason": "timeout"},
                    )
                    if self.retry_backoff_sec > 0:
                        await self._sleep(self.retry_backoff_sec)
                    continue
                self.quota.record(
                    provider="nominatim",
                    vendor_id=cache_key,
                    request_id=request_id,
                    status="timeout",
                )
                raise NominatimError("NOMINATIM_TIMEOUT") from exc
            except httpx.HTTPError as exc:
                if has_more:
                    self.quota.record(
                        provider="nominatim",
                        vendor_id=cache_key,
                        request_id=request_id,
                        status="retry",
                        metadata={"reason": type(exc).__name__},
                    )
                    if self.retry_backoff_sec > 0:
                        await self._sleep(self.retry_backoff_sec)
                    continue
                self.quota.record(
                    provider="nominatim",
                    vendor_id=cache_key,
                    request_id=request_id,
                    status="failed",
                    metadata={"reason": type(exc).__name__},
                )
                raise NominatimError("NOMINATIM_NETWORK_ERROR") from exc

            if response.status_code in TRANSIENT_STATUS_CODES and has_more:
                self.quota.record(
                    provider="nominatim",
                    vendor_id=cache_key,
                    request_id=request_id,
                    status="retry",
                    metadata={"http_status": response.status_code},
                )
                if self.retry_backoff_sec > 0:
                    await self._sleep(self.retry_backoff_sec)
                continue
            if response.status_code >= 400:
                self.quota.record(
                    provider="nominatim",
                    vendor_id=cache_key,
                    request_id=request_id,
                    status="failed",
                    metadata={"http_status": response.status_code},
                )
                raise NominatimError(f"NOMINATIM_HTTP_{response.status_code}")
            try:
                data = response.json()
            except ValueError as exc:
                self.quota.record(
                    provider="nominatim",
                    vendor_id=cache_key,
                    request_id=request_id,
                    status="failed",
                    metadata={"reason": "invalid_json"},
                )
                raise NominatimError("NOMINATIM_INVALID_RESPONSE") from exc
            if not isinstance(data, dict):
                self.quota.record(
                    provider="nominatim",
                    vendor_id=cache_key,
                    request_id=request_id,
                    status="failed",
                    metadata={"reason": "invalid_response"},
                )
                raise NominatimError("NOMINATIM_INVALID_RESPONSE")
            self.quota.record(
                provider="nominatim",
                vendor_id=cache_key,
                request_id=request_id,
                status="success",
            )
            return data
        raise NominatimError("NOMINATIM_NETWORK_ERROR")

    async def resolve(
        self,
        *,
        latitude: float,
        longitude: float,
        cache_key: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Reverse geocode + lookup kode; hasil disimpan di cache MongoDB bila ada."""
        key = cache_key or f"geo:{float(latitude):.5f},{float(longitude):.5f}"
        if self.cache is not None:
            try:
                cached = await self.cache.get_result(key, "district")
            except Exception:  # noqa: BLE001 - cache gagal tidak boleh memblokir lookup
                cached = None
            if cached and isinstance(cached.get("payload"), dict):
                payload = dict(cached["payload"])
                payload["from_cache"] = True
                return payload

        raw = await self._reverse_geocode(
            latitude, longitude, request_id=request_id, cache_key=key
        )
        address = raw.get("address") if isinstance(raw.get("address"), dict) else {}
        # Nominatim dapat mengembalikan kelurahan di ``village`` dan kecamatan
        # di ``municipality`` (mis. Ketabang / Genteng di Surabaya). Tabel
        # referensi memakai nama kecamatan, jadi semua kandidat dicoba berurutan
        # dan hanya kode yang benar-benar ada di tabel yang dipakai.
        primary_order = (
            "city_district",
            "district",
            "suburb",
            "village",
            "town",
            "quarter",
            "borough",
            "municipality",
        )
        # Urutan lookup: nama kecamatan (municipality) didahulukan sebelum
        # kelurahan (village) karena tabel referensi memakai nama kecamatan.
        lookup_order = (
            "city_district",
            "district",
            "suburb",
            "municipality",
            "village",
            "town",
            "quarter",
            "borough",
        )
        primary_names = [
            str(address[field]).strip()
            for field in primary_order
            if address.get(field) and str(address[field]).strip()
        ]
        district_name = primary_names[0] if primary_names else None
        candidates: list[str] = []
        for field in lookup_order:
            value = address.get(field)
            if value:
                text = str(value).strip()
                if text and text not in candidates:
                    candidates.append(text)
        city = None
        for field in ("city", "regency", "county", "state_district", "municipality"):
            value = address.get(field)
            if value:
                city = str(value).strip()
                break
        if not district_name:
            district_name = city
        state = address.get("state") or address.get("region")
        postcode = address.get("postcode")

        district_code: Optional[str] = None
        mapping_source = "unmapped"
        matched_district_name: Optional[str] = None
        for candidate in candidates or ([district_name] if district_name else []):
            code, source = self._lookup_code(candidate, city)
            if code:
                district_code, mapping_source = code, source
                matched_district_name = candidate
                break
        resolved_at = datetime.now(timezone.utc)
        payload: dict[str, Any] = {
            "district_name": district_name,
            "matched_district_name": matched_district_name,
            "city": city,
            "state": state,
            "postcode": postcode,
            "district_code": district_code,
            "mapping_source": mapping_source,
            "resolved_at": resolved_at.isoformat(),
            "from_cache": False,
        }
        if self.cache is not None:
            try:
                await self.cache.save_result(
                    vendor_id=key,
                    task_type="district",
                    payload={
                        k: v for k, v in payload.items() if k != "from_cache"
                    },
                    expires_at=resolved_at + timedelta(hours=self.cache_ttl_hours),
                    provenance={
                        "source_type": "nominatim+local_mapping",
                        "source_url": self.base_url,
                        "retrieved_at": resolved_at.isoformat(),
                    },
                )
            except Exception:  # noqa: BLE001 - cache opsional
                pass
        return payload
