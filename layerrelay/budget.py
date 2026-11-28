"""Parse the intermediate-weight pool limit in bytes."""
import re


def parse_budget(value):
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    if isinstance(value, str):
        value = value.strip().lower()
        if value == "auto":
            return value
        match = re.fullmatch(r"([1-9][0-9]*)\s*(mb|gb|mib|gib)", value)
        if match:
            scales = {"mb": 10**6, "gb": 10**9, "mib": 2**20, "gib": 2**30}
            return int(match[1]) * scales[match[2]]
    raise ValueError("Expected auto, a positive byte count, or a size such as 512MB or 1GiB")
