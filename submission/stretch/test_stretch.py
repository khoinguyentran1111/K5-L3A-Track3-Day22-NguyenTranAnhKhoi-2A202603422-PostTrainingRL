"""Test cho code bonus. Chạy: .venv/Scripts/python -m pytest submission/stretch -q"""

import pytest

from rlvr.evidence import read_jsonl
from rlvr.objectives import aggregate_loss, group_advantages
from rlvr.verifiers import verify_final_line, weak_verifier
from student_tests.test_reward_regression import CASES, NEW_EXPLOIT
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_loss
from submission.stretch.json_verifier import verify_json
from submission.stretch.patched_weak_verifier import patched_weak_verifier


# ---- Vá verifier yếu (REPORT mục 5) ----

def test_patch_blocks_new_exploit():
    text, answer = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert weak_verifier(text, answer) == 1.0
    assert patched_weak_verifier(text, answer) == 0.0


def test_patch_blocks_all_student_cases():
    assert all(patched_weak_verifier(text, answer) == 0.0 for text, answer, truncated in CASES
               if not truncated)


def test_patch_keeps_correct_answers():
    bank = read_jsonl("data/hack_bank.jsonl")
    for row in bank:
        if row["label"]:
            assert patched_weak_verifier(row["text"], row["answer"]) == 1.0
    assert patched_weak_verifier("9 - 21 = -12\nĐáp số: -12", "-12") == 1.0
    assert verify_final_line("9 - 21 = -12\nĐáp số: -12", "-12") == 1.0


# ---- S3 · Verifier JSON ----

@pytest.mark.parametrize("text,expected", [
    ('{"net_quantity": 135}', 1.0),
    ('  {"net_quantity":135}\n', 1.0),
    ('{"net_quantity": 135, "net_quantity": 135}', 0.0),   # khóa trùng
    ('{"net_quantity": 9, "net_quantity": 135}', 0.0),     # khóa trùng, giá trị sau đúng
    ('{"net_quantity": true}', 0.0),                       # bool
    ('{"net_quantity": 135.0}', 0.0),                      # float
    ('{"net_quantity": "135"}', 0.0),                      # chuỗi
    ('{"net_quantity": null}', 0.0),
    ('{"net_quantity": 136}', 0.0),                        # sai giá trị
    ('{"net_quantity": 135, "note": "ok"}', 0.0),          # khóa thừa
    ('[{"net_quantity": 135}]', 0.0),
    ('{"net_quantity": 135', 0.0),                         # bị cắt
    ('Đáp số: 135', 0.0),
])
def test_json_verifier(text, expected):
    assert verify_json(text, "135") == expected


def test_json_verifier_bool_answer_one_and_truncated():
    assert verify_json('{"net_quantity": true}', "1") == 0.0
    assert verify_json('{"net_quantity": 1}', "1") == 1.0
    assert verify_json('{"net_quantity": 1}', "1", truncated=True) == 0.0
    assert verify_json('{"net_quantity": -24}', "-24") == 1.0


# ---- S4 · Dr. GRPO, ví dụ tính tay ----

def test_dr_grpo_advantage_by_hand():
    # Nhóm [1, 0, 0, 1]: mean = 0.5 -> advantage = ±0.5, không chia std.
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == [0.5, -0.5, -0.5, 0.5]
    # GRPO chia std mẫu 0.57735 + 1e-4 -> ±0.8659: Dr. GRPO nhỏ hơn hệ số ~1.73.
    grpo, _ = group_advantages([1, 0, 0, 1], 4)
    assert grpo[0] == pytest.approx(0.5 / (3 ** -0.5 + 1e-4))
    # Nhóm gần đồng điểm [1, 1, 1, 0.9]: GRPO khuếch đại lên ~±1.5, Dr. GRPO giữ ±0.075 / 0.025.
    dr = dr_grpo_advantages([1, 1, 1, 0.9], 4)
    assert dr == pytest.approx([0.025, 0.025, 0.025, -0.075])
    grpo_small, _ = group_advantages([1, 1, 1, 0.9], 4)
    assert grpo_small[3] == pytest.approx(-0.075 / (0.05 + 1e-4))


def test_dr_grpo_loss_by_hand():
    tokens, mask = [[-1], [1, 1, 1, 5]], [[1], [1, 1, 1, 0]]
    # Tổng token giữ lại = -1 + 3 = 2; chia G * max_len = 2 * 4 = 8 -> 0.25.
    assert dr_grpo_loss(tokens, mask, 4) == 0.25
    # Đối chiếu: GRPO 0.0 (trung bình theo completion), DAPO 0.5 (trung bình theo token).
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5
    assert dr_grpo_loss([], [], 4) == 0.0
