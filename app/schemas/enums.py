from enum import Enum


class CurationStatus(str, Enum):
    VALID = "VALID"
    INVALID = "INVALID"
    UNCERTAIN = "UNCERTAIN"


class ProductMatchStatus(str, Enum):
    MATCHED = "matched"
    PARTIALLY_MATCHED = "partially_matched"
    NOT_MATCHED = "not_matched"
    NOT_FOUND = "not_found"


class EnrichmentTaskStatus(str, Enum):
    SUCCESS = "success"
    SKIPPED = "skipped"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class ShippingStatus(str, Enum):
    AVAILABLE = "available"
    SKIPPED = "skipped"
    NOT_REQUESTED = "not_requested"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class ApiResponseStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    NO_RECOMMENDATION = "no_recommendation"
    VALIDATION_ERROR = "validation_error"
    PROCESSING_ERROR = "processing_error"
