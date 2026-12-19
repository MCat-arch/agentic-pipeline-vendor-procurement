"""Test serializer respons publik ringkas rekomendasi."""

from __future__ import annotations

import json

from app.services.response_formatter import format_public_recommendation_response


def internal_response():
    return {
        "request_id": "req-123",
        "status": "partial_success",
        "recommendations": [
            {
                "vendor_id": "V1",
                "rank": 1,
                "ranking_score": 0.901843,
                "curation_status": "VALID",
                "vendor": {
                    "id": "V1",
                    "keyword": "sarung",
                    "nama_toko": "Surya Baru",
                    "jarak": 2.32,
                    "review": 4.4,
                    "review_count": 179,
                    "review_summary": "Pelanggan menilai harga terjangkau dan pelayanan baik.",
                    "review_user": [
                        {
                            "nama": "Aisyah Ridho",
                            "rating": 4,
                            "isi_review": "Review mentah yang tidak boleh tampil.",
                            "tanggal_review": "2026-01-31T05:55:00Z",
                        }
                    ],
                    "telephone": "0811",
                    "website": "https://vendor-fallback.example",
                    "location": {
                        "latitude": -7.24,
                        "longitude": 112.74,
                        "address": "Alamat internal",
                    },
                },
                "business_enrichment": {
                    "status": "success",
                    "formatted_address": "Jl. Contoh No. 11, Surabaya",
                    "phone": "0812-0000-1111",
                    "website": "https://vendor.example",
                    "business_status": "OPERATIONAL",
                    "district_code": "357812",
                    "district_name": "Pabean Cantian",
                },
                "product_enrichment": {
                    "match_status": "partially_matched",
                    "matched_product_name": "Sarung Katun",
                    "unit_price": None,
                    "weight_per_unit_gram": None,
                    "stock_status": None,
                },
                "shipping": {
                    "status": "available",
                    "provider": "api_co_id",
                    "rates": [
                        {"courier_name": "Kurir A", "service_name": "REG", "total_price": 10000.0, "etd": "3-4"},
                        {"courier_name": "Kurir B", "service_name": "EZ", "total_price": 5000.0, "etd": "2-3"},
                        {"courier_name": "Kurir C", "service_name": "BEST", "total_price": 5000.0, "etd": "1-2"},
                        {"courier_name": "Kurir D", "service_name": "CARGO", "total_price": 20000.0, "etd": None},
                        {"courier_name": "Kurir E", "service_name": "ONS", "total_price": 7000.0, "etd": "2-3"},
                    ],
                },
            },
            {
                "vendor_id": "V2",
                "rank": 2,
                "ranking_score": 0.890731,
                "curation_status": "VALID",
                "vendor": {
                    "id": "V2",
                    "keyword": "sarung",
                    "nama_toko": "Mili rezeki",
                    "jarak": 4.68,
                    "review": 4.9,
                    "review_count": 190,
                    "review_summary": "Pelanggan menilai harga murah dan pelayanan ramah.",
                    "review_user": None,
                    "telephone": "0813",
                    "website": None,
                    "location": {
                        "latitude": -7.28,
                        "longitude": 112.73,
                        "address": None,
                    },
                },
                "business_enrichment": {
                    "status": "success",
                    "formatted_address": None,
                    "phone": None,
                    "website": "https://mili.example",
                },
                "product_enrichment": {
                    "match_status": "not_found",
                    "matched_product_name": None,
                    "unit_price": None,
                    "weight_per_unit_gram": None,
                    "stock_status": None,
                },
                "shipping": {
                    "status": "available",
                    "rates": [
                        {"courier_name": "Kurir B", "service_name": "REG", "total_price": 6000.0, "etd": "1-2"}
                    ],
                },
            },
        ],
        "explanation": {
            "summary": "Dua vendor direkomendasikan berdasarkan jarak dan rating.",
            "vendor_explanations": [
                "Skor tinggi dengan jarak dekat dan rating baik.",
                "Harga murah dengan rating tinggi.",
            ],
            "limitations": ["Data produk belum lengkap."],
        },
        "metadata": {
            "fallback_executed": False,
            "retrieval": {"raw_count": 30},
            "curation": {"status_counts": {"VALID": 25}},
            "ranking": {"frozen_signature": [["V1", 1, 0.901843]]},
            "enrichment": {"all_tasks_success": False},
            "synthesis": {"source": "llm"},
            "error_count": 0,
            "errors": [],
        },
        "created_at": "2026-12-18T10:18:45Z",
    }


def test_public_response_is_compact_and_keeps_required_fields():
    full = internal_response()
    public = format_public_recommendation_response(full)

    assert set(public) == {
        "request_id",
        "status",
        "message",
        "summary",
        "vendors",
        "metadata",
    }
    assert public["request_id"] == "req-123"
    assert public["status"] == "partial_success"
    assert public["message"] == "Rekomendasi vendor berhasil dibuat."
    assert public["summary"] == {
        "total_vendors": 2,
        "recommendation": "Dua vendor direkomendasikan berdasarkan jarak dan rating.",
    }
    assert public["metadata"] == {
        "business_enrichment": "success",
        "product_enrichment": "partial",
        "shipping_enrichment": "success",
    }

    assert [v["vendor_id"] for v in public["vendors"]] == ["V1", "V2"]
    assert [v["rank"] for v in public["vendors"]] == [1, 2]
    assert [v["ranking_score"] for v in public["vendors"]] == [0.901843, 0.890731]
    expected_vendor_keys = {
        "vendor_id",
        "rank",
        "name",
        "category",
        "ranking_score",
        "location",
        "contact",
        "business",
        "product",
        "shipping",
        "reason",
    }
    for vendor in public["vendors"]:
        assert set(vendor) == expected_vendor_keys

    v1, v2 = public["vendors"]
    assert v1["name"] == "Surya Baru"
    assert v1["category"] == "sarung"
    assert v1["location"] == {
        "address": "Jl. Contoh No. 11, Surabaya",
        "distance_km": 2.32,
    }
    assert v1["contact"] == {
        "phone": "0812-0000-1111",
        "website": "https://vendor.example",
    }
    assert v1["business"] == {
        "rating": 4.4,
        "review_count": 179,
        "review_summary": "Pelanggan menilai harga terjangkau dan pelayanan baik.",
    }
    assert v1["product"] == {
        "match_status": "partially_matched",
        "product_name": "Sarung Katun",
        "price": None,
        "weight": None,
        "stock": None,
    }
    assert v1["shipping"]["status"] == "available"
    assert v1["shipping"]["cheapest_options"] == [
        {"courier": "Kurir C", "service": "BEST", "total_price": 5000.0, "etd": "1-2"},
        {"courier": "Kurir B", "service": "EZ", "total_price": 5000.0, "etd": "2-3"},
        {"courier": "Kurir E", "service": "ONS", "total_price": 7000.0, "etd": "2-3"},
    ]
    assert v1["reason"] == "Skor tinggi dengan jarak dekat dan rating baik."

    # Fallback ke data vendor bila business enrichment tidak punya nilai.
    assert v2["location"] == {"address": None, "distance_km": 4.68}
    assert v2["contact"] == {"phone": "0813", "website": "https://mili.example"}
    assert v2["product"] == {
        "match_status": "not_found",
        "product_name": None,
        "price": None,
        "weight": None,
        "stock": None,
    }
    assert v2["shipping"]["cheapest_options"] == [
        {"courier": "Kurir B", "service": "REG", "total_price": 6000.0, "etd": "1-2"}
    ]

    serialized = json.dumps(public, ensure_ascii=False)
    for forbidden in (
        "review_user",
        "isi_review",
        "tanggal_review",
        "Aisyah Ridho",
        "Review mentah",
        "fallback_executed",
        "frozen_signature",
        "status_counts",
        "raw_count",
        "limitations",
        "vendor_explanations",
        "created_at",
    ):
        assert forbidden not in serialized


def test_public_response_error_and_empty_states_hide_internal_errors():
    full = {
        "request_id": "req-error",
        "status": "processing_error",
        "recommendations": [],
        "explanation": None,
        "metadata": {
            "errors": [
                {
                    "node": "recommend",
                    "type": "processing_error",
                    "message": "detail internal rahasia",
                }
            ],
            "error_count": 1,
            "retrieval": {"secret": "x"},
        },
        "created_at": "2026-12-18T10:18:45Z",
    }
    public = format_public_recommendation_response(full)

    assert public == {
        "request_id": "req-error",
        "status": "processing_error",
        "message": "Pipeline rekomendasi gagal diproses.",
        "summary": {"total_vendors": 0, "recommendation": None},
        "vendors": [],
        "metadata": {
            "business_enrichment": None,
            "product_enrichment": None,
            "shipping_enrichment": None,
        },
    }
    serialized = json.dumps(public, ensure_ascii=False)
    assert "rahasia" not in serialized
    assert "errors" not in serialized


def test_public_response_shipping_without_rates_is_empty_and_status_preserved():
    full = internal_response()
    rec = full["recommendations"][0]
    rec["shipping"] = {"status": "skipped", "reason": "PROVIDER_NOT_CONFIGURED", "rates": []}
    full["recommendations"] = [rec]
    public = format_public_recommendation_response(full)

    assert public["vendors"][0]["shipping"] == {
        "status": "skipped",
        "cheapest_options": [],
    }
    assert public["metadata"]["shipping_enrichment"] == "skipped"
    assert "PROVIDER_NOT_CONFIGURED" not in json.dumps(public)


def test_public_response_caps_narrative_sentences():
    full = internal_response()
    full["explanation"]["summary"] = (
        "Kalimat pertama. Kalimat kedua. Kalimat ketiga. Kalimat keempat."
    )
    full["explanation"]["vendor_explanations"] = [
        "Kalimat pertama. Kalimat kedua. Kalimat ketiga.",
        "Alasan singkat.",
    ]
    public = format_public_recommendation_response(full)

    assert public["summary"]["recommendation"] == (
        "Kalimat pertama. Kalimat kedua. Kalimat ketiga."
    )
    assert public["vendors"][0]["reason"] == "Kalimat pertama. Kalimat kedua."
    assert public["vendors"][1]["reason"] == "Alasan singkat."


def test_public_reason_distance_matches_structured_location_distance():
    full = internal_response()
    full["explanation"]["vendor_explanations"][1] = (
        "Berjarak 3.8 km dari lokasi Anda dengan rating yang baik."
    )
    public = format_public_recommendation_response(full)

    vendor = public["vendors"][1]
    assert vendor["location"]["distance_km"] == 4.68
    assert vendor["reason"] == (
        "Berjarak 4.68 km dari lokasi Anda dengan rating yang baik."
    )
    assert "3.8 km" not in vendor["reason"]

    full["explanation"]["vendor_explanations"][1] = (
        "Berjarak 4,68 km dari lokasi Anda dengan rating yang baik."
    )
    unchanged = format_public_recommendation_response(full)["vendors"][1]
    assert unchanged["reason"] == (
        "Berjarak 4,68 km dari lokasi Anda dengan rating yang baik."
    )


def test_public_shipping_keeps_provider_service_name_verbatim():
    full = internal_response()
    full["recommendations"][0]["shipping"]["rates"] = [
        {
            "courier_name": "SiCepat",
            "service_name": "Harga Mulai Lima Ribu",
            "total_price": 5100.0,
            "etd": "3-5",
        }
    ]
    public = format_public_recommendation_response(full)

    assert public["vendors"][0]["shipping"]["cheapest_options"] == [
        {
            "courier": "SiCepat",
            "service": "Harga Mulai Lima Ribu",
            "total_price": 5100.0,
            "etd": "3-5",
        }
    ]
