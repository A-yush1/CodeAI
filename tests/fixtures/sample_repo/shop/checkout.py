"""Turning a cart into an order."""

import shop.pricing as pricing
from shop.cart import Cart


def checkout(cart: Cart) -> dict[str, float]:
    total = cart.total()
    return {"total": total, "tax_rate": pricing.TAX_RATE}


def quote(amount: float) -> float:
    return pricing.apply_tax(amount)
