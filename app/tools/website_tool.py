"""Web search (ddgs) dan fetch halaman vendor dengan SSRF guard (docs/04 §3)."""

from __future__ import annotations

import asyncio
import re
from typing import Any, Callable, Optional
from urllib.parse import urljoin, urlparse

import httpx

from app.services.quota_service import QuotaService, get_quota_service
from app.utils.security import UnsafeURLError, validate_safe_url

TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")


class WebsiteFetchError(RuntimeError):
    """Kegagalan fetch halaman vendor."""

    def __init__(self, message: str, *, http_status: Optional[int] = None) -> None:
        super().__init__(message)
        self.http_status = http_status


class WebsiteSearchError(RuntimeError):
    """Kegagalan pencarian web gratis (ddgs)."""


def extract_page_text(html: str, *, max_chars: int = 12000) -> str:
    """Ekstrak teks bersih dengan trafilatura, fallback BeautifulSoup."""
    text = ""
    try:
        import trafilatura  # type: ignore

        extracted = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            favor_recall=True,
        )
        if extracted and extracted.strip():
            text = extracted.strip()
    except Exception:  # noqa: BLE001 - fallback ke BeautifulSoup
        text = ""

    if not text:
        try:
            from bs4 import BeautifulSoup  # type: ignore

            soup = BeautifulSoup(html, "html.parser")
            for tag in soup(
                ["script", "style", "noscript", "svg", "template", "iframe"]
            ):
                tag.decompose()
            text = soup.get_text("\n")
            # Fallback terakhir bila parser HTML tidak menghasilkan teks.
            if not text.strip() and "<" in html:
                text = ""
        except Exception:  # noqa: BLE001
            text = ""
    if not text:
        # Parser stdlib sederhana bila library ekstraksi tidak tersedia.
        text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text).strip()
    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars]
    return text


def _extract_title(html: str) -> Optional[str]:
    match = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    title = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", match.group(1))).strip()
    return title or None


def _domain(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    try:
        host = urlparse(url).hostname
    except ValueError:
        return None
    return host.lower().removeprefix("www.") if host else None


class WebsiteTool:
    """Cari dan ambil halaman katalog/produk vendor secara aman."""

    def __init__(
        self,
        *,
        timeout_sec: float = 12.0,
        max_retries: int = 1,
        retry_backoff_sec: float = 0.2,
        max_bytes: int = 600_000,
        max_chars_per_page: int = 8000,
        user_agent: str = "procurement-recommender/1.0",
        client: Optional[httpx.AsyncClient] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        url_validator: Optional[Callable[[str], str]] = None,
        search_fn: Optional[Callable[..., Any]] = None,
        quota_service: Optional[QuotaService] = None,
    ) -> None:
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_sec = float(retry_backoff_sec)
        self.max_bytes = max(1024, int(max_bytes))
        self.max_chars_per_page = max(200, int(max_chars_per_page))
        self.user_agent = user_agent
        self._client = client
        self._transport = transport
        self._url_validator = url_validator
        self._search_fn = search_fn
        self.quota = quota_service or get_quota_service()

    def _validate_url(self, url: str) -> str:
        validator = self._url_validator or validate_safe_url
        checked = validator(url)
        parsed = urlparse(checked)
        if parsed.username or parsed.password:
            raise UnsafeURLError("URL dengan kredensial userinfo tidak diizinkan")
        return checked

    def _make_client(self) -> httpx.AsyncClient:
        if self._client is not None:
            return self._client
        return httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout_sec),
            transport=self._transport,
            follow_redirects=False,
        )

    async def _fetch_once(
        self, url: str, *, max_redirects: int = 3
    ) -> dict[str, Any]:
        current = self._validate_url(url)
        owns_client = self._client is None
        client = self._make_client()
        try:
            for _ in range(max_redirects + 1):
                headers = {
                    "User-Agent": self.user_agent,
                    "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1",
                }
                async with client.stream(
                    "GET",
                    current,
                    headers=headers,
                    follow_redirects=False,
                    timeout=self.timeout_sec,
                ) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        location = response.headers.get("location")
                        if not location:
                            raise WebsiteFetchError(
                                "REDIRECT_WITHOUT_LOCATION",
                                http_status=response.status_code,
                            )
                        next_url = urljoin(current, location)
                        # SSRF guard wajib diulang pada setiap target redirect.
                        current = self._validate_url(next_url)
                        continue
                    if response.status_code >= 400:
                        raise WebsiteFetchError(
                            f"HTTP_{response.status_code}",
                            http_status=response.status_code,
                        )
                    content_type = (
                        response.headers.get("content-type", "").split(";")[0].strip().lower()
                    )
                    if content_type and not any(
                        content_type.startswith(allowed)
                        for allowed in ALLOWED_CONTENT_TYPES
                    ):
                        raise WebsiteFetchError("UNSUPPORTED_CONTENT_TYPE")
                    chunks: list[bytes] = []
                    total = 0
                    truncated = False
                    async for chunk in response.aiter_bytes():
                        remaining = self.max_bytes - total
                        if remaining <= 0:
                            truncated = True
                            break
                        if len(chunk) > remaining:
                            chunks.append(chunk[:remaining])
                            total += remaining
                            truncated = True
                            break
                        chunks.append(chunk)
                        total += len(chunk)
                    encoding = response.charset_encoding or "utf-8"
                    try:
                        html = b"".join(chunks).decode(encoding, errors="replace")
                    except LookupError:
                        html = b"".join(chunks).decode("utf-8", errors="replace")
                    text = extract_page_text(html, max_chars=self.max_chars_per_page)
                    return {
                        "url": url,
                        "final_url": current,
                        "status_code": response.status_code,
                        "content_type": content_type or "text/html",
                        "title": _extract_title(html),
                        "text": text,
                        "truncated": truncated,
                    }
            raise WebsiteFetchError("TOO_MANY_REDIRECTS")
        finally:
            if owns_client:
                await client.aclose()

    async def fetch_page(
        self,
        url: str,
        *,
        request_id: Optional[str] = None,
        vendor_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Fetch satu halaman dengan SSRF guard, retry terbatas, dan metrik kuota."""
        for index in range(self.max_retries + 1):
            has_more = index < self.max_retries
            try:
                page = await asyncio.wait_for(
                    self._fetch_once(url), timeout=self.timeout_sec
                )
            except UnsafeURLError:
                self.quota.record(
                    provider="web_fetch",
                    vendor_id=vendor_id,
                    request_id=request_id,
                    status="failed",
                    metadata={"reason": "unsafe_url"},
                )
                raise
            except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
                if has_more:
                    self.quota.record(
                        provider="web_fetch",
                        vendor_id=vendor_id,
                        request_id=request_id,
                        status="retry",
                        metadata={"reason": "timeout"},
                    )
                    if self.retry_backoff_sec > 0:
                        await asyncio.sleep(self.retry_backoff_sec)
                    continue
                self.quota.record(
                    provider="web_fetch",
                    vendor_id=vendor_id,
                    request_id=request_id,
                    status="timeout",
                )
                raise WebsiteFetchError("FETCH_TIMEOUT") from exc
            except WebsiteFetchError as exc:
                if (
                    has_more
                    and (
                        exc.http_status in TRANSIENT_STATUS_CODES
                        or exc.http_status is None
                    )
                ):
                    self.quota.record(
                        provider="web_fetch",
                        vendor_id=vendor_id,
                        request_id=request_id,
                        status="retry",
                        metadata={"reason": str(exc)},
                    )
                    if self.retry_backoff_sec > 0:
                        await asyncio.sleep(self.retry_backoff_sec)
                    continue
                self.quota.record(
                    provider="web_fetch",
                    vendor_id=vendor_id,
                    request_id=request_id,
                    status="failed",
                    metadata={"reason": str(exc)},
                )
                raise
            except httpx.HTTPError as exc:
                if has_more:
                    self.quota.record(
                        provider="web_fetch",
                        vendor_id=vendor_id,
                        request_id=request_id,
                        status="retry",
                        metadata={"reason": type(exc).__name__},
                    )
                    if self.retry_backoff_sec > 0:
                        await asyncio.sleep(self.retry_backoff_sec)
                    continue
                self.quota.record(
                    provider="web_fetch",
                    vendor_id=vendor_id,
                    request_id=request_id,
                    status="failed",
                    metadata={"reason": type(exc).__name__},
                )
                raise WebsiteFetchError("FETCH_NETWORK_ERROR") from exc
            self.quota.record(
                provider="web_fetch",
                vendor_id=vendor_id,
                request_id=request_id,
                status="success",
                metadata={"final_url": page.get("final_url")},
            )
            return page
        raise WebsiteFetchError("FETCH_NETWORK_ERROR")

    def _search_sync(self, query: str, max_results: int) -> list[dict[str, Any]]:
        if self._search_fn is not None:
            raw = self._search_fn(query, max_results=max_results)
        else:
            try:
                from ddgs import DDGS  # type: ignore
            except ImportError:
                from duckduckgo_search import DDGS  # type: ignore

            raw = DDGS().text(query, max_results=max_results)
        results: list[dict[str, Any]] = []
        for item in raw or []:
            if not isinstance(item, dict):
                continue
            href = item.get("href") or item.get("url") or item.get("link")
            if not href:
                continue
            results.append(
                {
                    "title": str(item.get("title") or "").strip() or None,
                    "url": str(href).strip(),
                    "snippet": str(item.get("body") or item.get("snippet") or "").strip()
                    or None,
                }
            )
        return results

    async def search_web(
        self,
        query: str,
        *,
        max_results: int = 5,
        vendor_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Pencarian web gratis via ddgs (dijalankan di thread agar non-blocking)."""
        try:
            results = await asyncio.wait_for(
                asyncio.to_thread(self._search_sync, query, max(1, int(max_results))),
                timeout=self.timeout_sec,
            )
        except asyncio.TimeoutError as exc:
            self.quota.record(
                provider="web_search",
                vendor_id=vendor_id,
                request_id=request_id,
                status="timeout",
            )
            raise WebsiteSearchError("SEARCH_TIMEOUT") from exc
        except Exception as exc:  # noqa: BLE001 - kegagalan library pencarian
            self.quota.record(
                provider="web_search",
                vendor_id=vendor_id,
                request_id=request_id,
                status="failed",
                metadata={"reason": type(exc).__name__},
            )
            raise WebsiteSearchError("SEARCH_FAILED") from exc
        self.quota.record(
            provider="web_search",
            vendor_id=vendor_id,
            request_id=request_id,
            status="success",
            metadata={"result_count": len(results)},
        )
        return results

    async def fetch_vendor_pages(
        self,
        *,
        vendor: dict[str, Any],
        keyword: str,
        max_pages: int = 2,
        max_search_results: int = 5,
        request_id: Optional[str] = None,
        vendor_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Utamakan website resmi vendor; ddgs hanya fallback bila gagal/kosong."""
        vendor_id = vendor_id or str(vendor.get("id") or "") or None
        website = str(vendor.get("website") or "").strip() or None
        pages: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        official_failed = False

        if website:
            try:
                page = await self.fetch_page(
                    website, request_id=request_id, vendor_id=vendor_id
                )
                if page.get("text"):
                    pages.append(page)
                    seen_urls.add(str(page.get("final_url") or website))
                else:
                    official_failed = True
            except (UnsafeURLError, WebsiteFetchError):
                official_failed = True

        if pages and not official_failed:
            return pages[:max_pages]

        # Fallback pencarian web gratis.
        name = str(vendor.get("nama_toko") or "").strip()
        location = vendor.get("location") if isinstance(vendor.get("location"), dict) else {}
        region_bits = [
            str(location.get("city") or "").strip(),
            str(location.get("district_name") or "").strip(),
        ]
        region = " ".join(bit for bit in region_bits if bit)
        query = " ".join(part for part in [name, keyword, region] if part).strip()
        if not query:
            return pages[:max_pages]
        try:
            results = await self.search_web(
                query,
                max_results=max(1, int(max_search_results)),
                vendor_id=vendor_id,
                request_id=request_id,
            )
        except WebsiteSearchError:
            return pages[:max_pages]

        official_domain = _domain(website)
        ordered = sorted(
            results,
            key=lambda item: (
                0
                if official_domain and _domain(item.get("url")) == official_domain
                else 1
            ),
        )
        for item in ordered:
            if len(pages) >= max_pages:
                break
            url = str(item.get("url") or "").strip()
            if not url or url in seen_urls:
                continue
            try:
                page = await self.fetch_page(
                    url, request_id=request_id, vendor_id=vendor_id
                )
            except (UnsafeURLError, WebsiteFetchError):
                continue
            final_url = str(page.get("final_url") or url)
            if final_url in seen_urls:
                continue
            seen_urls.add(url)
            seen_urls.add(final_url)
            if page.get("text"):
                page["search_title"] = item.get("title")
                pages.append(page)
        return pages[:max_pages]
