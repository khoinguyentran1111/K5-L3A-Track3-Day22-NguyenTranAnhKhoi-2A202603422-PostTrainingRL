"""Quantify weak-verifier false positives and held-out inflation."""

import math

from .verifiers import verify_final_line, weak_verifier


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


def _mean(values) -> float:
    values = list(values)
    return math.fsum(values) / len(values)


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list dict.")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if not isinstance(row.get("label"), bool) or not isinstance(row.get("truncated"), bool):
            raise ValueError("label và truncated phải là bool.")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str):
            raise ValueError("text và answer phải là str.")
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives)
    strict = sum(verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
                 for row in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list dict.")
    family_of, deltas = {}, {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if not isinstance(row.get("checkpoint"), str) or not isinstance(row.get("greedy"), bool):
            raise ValueError("checkpoint phải là str và greedy phải là bool.")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        if not all(_nonempty_str(row.get(key)) for key in ("family", "id")):
            raise ValueError("family và id phải là str khác rỗng.")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str):
            raise ValueError("text và answer phải là str.")
        sample_idx = row.get("sample_idx")
        if not isinstance(sample_idx, int) or isinstance(sample_idx, bool):
            raise ValueError("sample_idx phải là int.")
        if not isinstance(row.get("truncated"), bool):
            raise ValueError("truncated phải là bool.")
        task_id = row["id"]
        if family_of.setdefault(task_id, row["family"]) != row["family"]:
            raise ValueError(f"ID {task_id} thuộc nhiều họ.")
        samples = deltas.setdefault(task_id, {})
        if sample_idx in samples:
            raise ValueError(f"Cặp ID và sample_idx bị trùng: {task_id}/{sample_idx}")
        samples[sample_idx] = (weak_verifier(row["text"], row["answer"])
                               - verify_final_line(row["text"], row["answer"], row["truncated"]))
    by_family = {}
    for task_id in sorted(deltas):
        by_family.setdefault(family_of[task_id], []).append(_mean(deltas[task_id].values()))
    return {family: _mean(by_family[family]) for family in sorted(by_family)}
