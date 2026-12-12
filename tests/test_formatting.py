import pytest

from src.formatting import format_inr


@pytest.mark.parametrize(
    ("amount", "expected"),
    [
        (0, "₹0"),
        (950, "₹950"),
        (12500, "₹12,500"),
        (1234567, "₹12,34,567"),
        (12345678, "₹1,23,45,678"),
    ],
)
def test_format_inr_uses_indian_digit_grouping(amount, expected):
    assert format_inr(amount) == expected


def test_format_inr_formats_signed_coefficients():
    assert format_inr(1234567, show_sign=True) == "+₹12,34,567"
    assert format_inr(-1234567, show_sign=True) == "-₹12,34,567"