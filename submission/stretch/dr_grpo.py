"""S4 · Biến thể objective Dr. GRPO ("GRPO Done Right", Liu và cộng sự, 2025).

Hai thay đổi so với GRPO:
1. Advantage chỉ trừ trung bình nhóm, không chia std (tránh khuếch đại nhóm có
   std nhỏ, tức bài quá dễ hoặc quá khó).
2. Loss chia cho hằng số G * max_len thay vì độ dài từng completion, nên
   completion dài không bị giảm trọng số mỗi token (bỏ thiên lệch độ dài).
"""

import math

from rlvr.objectives import group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số hàng.")
    if not per_token:
        return 0.0
    kept = []
    for losses, flags in zip(per_token, mask):
        if len(losses) != len(flags) or len(losses) > max_len:
            raise ValueError("Hàng sai độ dài.")
        kept.extend(value for value, flag in zip(losses, flags) if flag == 1)
    return math.fsum(kept) / (len(per_token) * max_len)
