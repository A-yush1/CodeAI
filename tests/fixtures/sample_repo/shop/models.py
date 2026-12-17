"""Data types."""

from dataclasses import dataclass


@dataclass
class Item:
    """One line in a cart."""

    name: str
    price: float
    qty: int = 1

    def line_total(self) -> float:
        return self.price * self.qty
