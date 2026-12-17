"""Tax and discount rules."""

TAX_RATE = 0.18


def apply_tax(amount: float) -> float:
    """Add sales tax, rounded to cents."""
    return round(amount * (1 + TAX_RATE), 2)


def discount(amount: float, percent: float) -> float:
    """Take a percentage off, never below zero."""
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    return max(amount * (1 - percent / 100), 0.0)
