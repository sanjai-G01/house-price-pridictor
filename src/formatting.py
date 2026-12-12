def format_inr(amount: float, show_sign: bool = False) -> str:
    rounded = int(round(amount))
    sign = "-" if rounded < 0 else "+" if show_sign else ""
    digits = str(abs(rounded))
    if len(digits) > 3:
        groups = [digits[-3:]]
        prefix = digits[:-3]
        while prefix:
            groups.insert(0, prefix[-2:])
            prefix = prefix[:-2]
        digits = ",".join(groups)
    return f"{sign}₹{digits}"