from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


class OrderNotFoundError(Exception):
    """Raised when an order cannot be found."""


def normalize_order_id(order_id: str) -> str:
    """
    Normalize harmless formatting differences in an order ID.

    Examples:
        "ord-1007" -> "ORD-1007"
        " ORD-1007 " -> "ORD-1007"
        "ORD 1007" -> "ORD-1007"
    """
    if not isinstance(order_id, str):
        raise ValueError("order_id must be a string")

    normalized = order_id.strip().upper()
    normalized = re.sub(r"\s+", "-", normalized)

    return normalized


class OrderStore:
    """
    Deterministic order lookup layer.

    Raw order records never leave this class.
    Only customer-safe fields are exposed to the agent.
    """

    def __init__(self, orders_path: str | Path):
        self.orders_path = Path(orders_path)

        with self.orders_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict) or not isinstance(
            data.get("orders"), list
        ):
            raise ValueError(
                "orders.json must contain an 'orders' list"
            )

        self._orders: dict[str, dict[str, Any]] = {}

        for order in data["orders"]:
            order_id = normalize_order_id(order["order_id"])
            self._orders[order_id] = order

    def lookup(self, order_id: str) -> dict[str, Any]:
        """
        Return only fields that are safe for the customer-facing agent.
        """

        normalized_id = normalize_order_id(order_id)

        order = self._orders.get(normalized_id)

        if order is None:
            raise OrderNotFoundError(
                f"Order {normalized_id} was not found."
            )

        return self._customer_safe_view(order)

    @staticmethod
    def _customer_safe_view(
        order: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Construct an allow-listed response.

        Never expose the raw order dictionary.
        """

        result: dict[str, Any] = {
            "order_id": normalize_order_id(order["order_id"]),
            "status": order.get("status"),
            "items": [],
        }

        if "membership_tier" in order:
            result["membership_tier"] = order["membership_tier"]

        for item in order.get("items", []):
            safe_item = {
                "name": item.get("name"),
                "quantity": item.get("quantity"),
            }

            if "final_sale" in item:
                safe_item["final_sale"] = item["final_sale"]

            result["items"].append(safe_item)

        for field in (
            "shipped_at",
            "carrier",
            "tracking_number",
            "estimated_delivery",
        ):
            if order.get(field) is not None:
                result[field] = order[field]

        return result