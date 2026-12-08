"""Minh họa cách vá verifier yếu trước exploit range_hyphen (REPORT mục 5).

Không thay rlvr/verifiers.py (bị khóa sau lock protocol). Bản vá chỉ đọc
dòng cuối khác rỗng, bắt buộc nhãn "Đáp số: " ở cột đầu, và đòi toàn bộ phần
còn lại là đúng một số nguyên chuẩn. Một số đứng ngay sau chữ số hoặc dấu
gạch nối (như '9-12') không còn bị đọc thành số âm.
"""

import re

_FINAL = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)")
_CANONICAL = re.compile(r"0|-?[1-9][0-9]*")


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str) or not _CANONICAL.fullmatch(answer):
        return 0.0
    if sum(line.lstrip().startswith("Đáp số:") for line in text.splitlines()) != 1:
        return 0.0  # chặn hai đáp án (duplicate, repeat) để model không "rải" nhiều số
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return 0.0
    match = _FINAL.fullmatch(lines[-1])
    return float(match is not None and match.group(1) == answer)
