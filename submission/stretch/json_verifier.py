"""S3 · Verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng: toàn bộ completion (bỏ whitespace hai đầu) là đúng một object JSON
có đúng một khóa "net_quantity" với giá trị là số nguyên JSON (không phải bool,
float, chuỗi hay null). Khóa trùng, khóa thừa, JSON sai cú pháp hoặc bị cắt
ngang đều nhận 0.0.
"""

import json
import re

_CANONICAL = re.compile(r"0|-?[1-9][0-9]*")


class _DuplicateKey(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _DuplicateKey("duplicate key")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"constant {name} không hợp lệ")


def parse_json_answer(text: str) -> int | None:
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text.strip(), object_pairs_hook=_no_duplicates,
                           parse_float=lambda raw: _reject_constant(raw),
                           parse_constant=_reject_constant)
    except ValueError:
        return None
    if not isinstance(value, dict) or set(value) != {"net_quantity"}:
        return None
    quantity = value["net_quantity"]
    if isinstance(quantity, bool) or not isinstance(quantity, int):
        return None
    return quantity


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    if (not isinstance(answer, str) or not _CANONICAL.fullmatch(answer)
            or not isinstance(truncated, bool) or truncated):
        return 0.0
    value = parse_json_answer(text)
    return float(value is not None and str(value) == answer)
