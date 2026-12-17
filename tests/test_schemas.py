from datetime import datetime, timezone
import pytest
from pydantic import ValidationError

from app.schemas import (
    ApiResponseStatus,
    GeoPoint,
    LocationInput,
    ProductQuery,
    RankingWeights,
    ShippingPreference,
    ShippingRateOption,
    ShippingRequestSchema,
    ShippingResponseSchema,
    ShippingStatus,
    UserRequestSchema,
    VendorLocation,
    VendorSchema,
)


def test_user_request_valid_with_total_weight():
    req = UserRequestSchema(
        product=ProductQuery(category="sarung", keyword="sarung katun", quantity=50),
        user_location=LocationInput(latitude=-7.25, longitude=112.75),
        shipping=ShippingPreference(enabled=True, total_weight_gram=15000.0),
    )
    assert req.product.quantity == 50
    assert req.shipping.total_weight_gram == 15000.0
    assert req.top_k == 3


def test_ranking_weights_must_sum_to_one():
    with pytest.raises(ValidationError):
        RankingWeights(distance=0.5, rating=0.5, review_count=0.5)


def test_top_k_cannot_exceed_three():
    with pytest.raises(ValidationError):
        UserRequestSchema(
            product=ProductQuery(category="kardus", keyword="kardus packing"),
            user_location=LocationInput(latitude=-7.25, longitude=112.75),
            top_k=5,
        )


def test_vendor_schema_13_columns():
    vendor = VendorSchema(
        id="VND-46668936",
        keyword="sarung",
        nama_toko="Aisyah Sarung Premium",
        tipe_toko="Toko Pakaian",
        keakuratan=1.0,
        jarak=1.99,
        review=5.0,
        review_count=23,
        review_user=[{"nama": "Nanda", "rating": 5, "isi_review": "bagus"}],
        jam_buka="Senin: 08.00-17.00",
        website=None,
        telephone="0812-2246-0886",
        link_gmaps="https://maps.google.com/?q=-7.23,112.75",
        place_id="ChIJqd4v7iz51y0RKWlRBH3yQUU",
        source="internal_db",
        location=VendorLocation(
            latitude=-7.2346838,
            longitude=112.7576228,
            geo=GeoPoint(coordinates=[112.7576228, -7.2346838]),
        ),
        vector_score=0.92,
    )
    assert vendor.id == "VND-46668936"
    assert vendor.location.geo.coordinates == [112.7576228, -7.2346838]


def test_shipping_api_co_id_schema():
    req = ShippingRequestSchema(
        vendor_id="VND-46668936",
        origin_district_code="317404",
        destination_district_code="327301",
        weight_kg=1.0,
        item_value=100000.0,
        insurance=False,
        idempotency_key="abc123",
    )
    resp = ShippingResponseSchema(
        status=ShippingStatus.AVAILABLE,
        quote_id="q_8f3c1a9e2b7d4c05",
        rates=[
            ShippingRateOption(
                courier_code="jne",
                courier_name="JNE Express",
                service_code="REG",
                service_name="Reguler",
                etd="1-3",
                is_cheapest=True,
                is_fastest=False,
                price=10000.0,
                handling_fee=500.0,
                total_price=10500.0,
            )
        ],
        quoted_at=datetime.now(timezone.utc),
    )
    assert req.origin_district_code == "317404"
    assert resp.rates[0].total_price == 10500.0
    assert ApiResponseStatus.SUCCESS.value == "success"
