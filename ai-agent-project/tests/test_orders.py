from pathlib import Path

import pytest

from app.orders import (
    OrderNotFoundError,
    OrderStore,
    normalize_order_id,
)


ORDERS_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "orders.json"
)


@pytest.fixture
def store():
    return OrderStore(ORDERS_PATH)


def test_normalize_order_id():
    assert normalize_order_id(
        "ord-1007"
    ) == "ORD-1007"

    assert normalize_order_id(
        " ORD-1007 "
    ) == "ORD-1007"

    assert normalize_order_id(
        "ORD 1007"
    ) == "ORD-1007"


def test_lookup_existing_order(store):
    result = store.lookup("ord-1007")

    assert result["order_id"] == "ORD-1007"
    assert "status" in result
    assert "items" in result


def test_unknown_order(store):
    with pytest.raises(OrderNotFoundError):
        store.lookup("ORD-999999")


def test_internal_fields_are_not_exposed(store):
    result = store.lookup("ORD-1005")

    serialized = str(result).lower()

    assert "internal" not in serialized
    assert "warehouse" not in serialized
    assert "risk" not in serialized


def test_cancelled_order_status_is_authoritative(store):
    result = store.lookup("ORD-1004")

    assert result["status"].lower() == "cancelled"


def test_missing_eta_is_not_invented(store):
    result = store.lookup("ORD-1011")

    assert "estimated_delivery" not in result