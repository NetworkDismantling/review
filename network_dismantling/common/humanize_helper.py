"""Short names of large numbers. Edited from the `humanize` package."""

powers = [10 ** x for x in (3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 100)]
human_powers = (
    "K",
    "M",
    "B",
    "trillion",
    "quadrillion",
    "quintillion",
    "sextillion",
    "septillion",
    "octillion",
    "nonillion",
    "decillion",
    "googol",
)


def intword(value, format="%.1f"):
    """Converts a large integer to a friendly text representation.
    Works best for numbers over 1 million. For example, 1000000 becomes "1.0 million",
    1200000 becomes "1.2 million" and "1200000000" becomes "1.2 billion". Supports up to
    decillion (33 digits) and googol (100 digits).
    Args:
        value (int, float, string): Integer to convert.
        format (str): to change the number of decimal or general format of the number
            portion.
    Returns:
        str: friendly text representation as a string, unless the value passed could not
        be coaxed into an int.
    """
    try:
        value = int(value)
    except (TypeError, ValueError):
        return value

    if value < powers[0]:
        return str(value)

    for ordinal, power in enumerate(powers[1:], 1):
        if value < power:
            chopped = value / float(powers[ordinal - 1])
            if float(format % chopped) == float(10 ** 3):
                chopped = value / float(powers[ordinal])
                human_power = human_powers[ordinal]
            else:
                human_power = human_powers[ordinal - 1]

            human_value = format % chopped

            return "{}{}".format(human_value.rstrip("0").rstrip("."), human_power)

    return str(value)
