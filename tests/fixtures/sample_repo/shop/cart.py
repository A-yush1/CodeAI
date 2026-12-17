"""The shopping cart."""

from shop.pricing import apply_tax, discount

from .models import Item


class Cart:
    """Holds items and prices them."""

    def __init__(self) -> None:
        self.items: list[Item] = []

    def add(self, item: Item) -> None:
        self.items.append(item)

    def subtotal(self) -> float:
        return sum(item.line_total() for item in self.items)

    def total(self, coupon: float | None = None) -> float:
        """Subtotal, less any coupon, plus tax."""
        amount = self.subtotal()
        if coupon:
            amount = discount(amount, coupon)
        return apply_tax(amount)
