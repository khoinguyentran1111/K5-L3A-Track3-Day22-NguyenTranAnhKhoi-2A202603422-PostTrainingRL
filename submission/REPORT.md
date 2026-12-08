# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork `khoinguyentran1111/K5-L3A-Track3-Day22-NguyenTranAnhKhoi-2A202603422-PostTrainingRL`, nhánh `main`, commit cuối `CP5: report`. **Chỉ CPU.** Python 3.12.10, pytest 8.4.2, PyYAML 6.0.3 (`results/preflight.json`, `results/data/manifest.json`). TRL không cài trên laptop (bản khóa cho GPU là 1.19.0 trong `requirements-gpu.txt`, chưa chạy). Chi tiết ở [mục 1](#1-môi-trường). |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Train pool 1.200 bài, dev 160, held-out 200. 240 ID DAPO lọc 1 ≤ c ≤ 7, cân bằng 60 bài/họ. Dự đoán zero-std: **GRPO 0,4227**, **DAPO 0,0277** (`results/calibration.json`). Chi tiết ở [mục 2](#2-dữ-liệu-và-calibration). |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | **CHƯA ĐO**: không có run GPU (lý do ở mục 1). Không có `results/own/`, `results/trace.json`. Ghi lại giá trị cần đối chiếu và cách đọc 4 metric ở [mục 3](#3-trace-và-metric-train). |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | **CHƯA ĐO**: không có completion dev/held-out nên `ACCEPTANCE.yaml` để `null`, chưa lock protocol, chưa có quyết định. Giới hạn của CI và của phép so sánh ghi ở [mục 4](#4-đánh-giá-và-quyết-định). |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR trên `data/hack_bank.jsonl`: **weak 0,625 (25/40)**, **C1 0,0 (0/40)**. Score inflation trên held-out DAPO: **CHƯA ĐO**. Exploit mới `range_hyphen`: `Đáp số: 9-12` với đáp án `-12`. Cách vá và ví dụ đúng vẫn được chấm đúng ở [mục 5](#5-reward-hacking). |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Làm **S3** (verifier JSON) và **S4** (Dr. GRPO, tính tay có test) trong `submission/stretch/`, 19 test đạt. Không làm S1, S2 (cần GPU). Chi tiết ở [mục 6](#6-bonus). |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

---

## 1. Môi trường

- **Repo:** https://github.com/khoinguyentran1111/K5-L3A-Track3-Day22-NguyenTranAnhKhoi-2A202603422-PostTrainingRL, nhánh `main`. Commit theo checkpoint: `CP0: preflight`, `CP1: data and calibration`, `CP2: rewards and objectives`, `CP3: profiles and dynamic sampling`, `CP4: metrics (CPU only, no GPU run)`, `CP5: report`.
- **Python:** 3.12.10 trong `.venv` (máy chỉ có sẵn 3.14 nên cài thêm 3.12 bằng Python install manager rồi chạy `py -3.12 run.py setup`). `python run.py preflight` báo `CORE OK` (`results/preflight.json`).
- **Gói:** pytest 8.4.2, PyYAML 6.0.3, cài theo `requirements.lock`. TRL/torch không cài trên laptop.
- **GPU: chỉ CPU.** Laptop có NVIDIA RTX 3050 Laptop 4 GiB VRAM. GUIDE ghi train cần khoảng 5,5 GiB VRAM đỉnh và sinh completion cần 6,2 GiB trên T4, nên GPU này không đủ. Chưa chạy notebook Colab/Kaggle, nên mọi tiêu chí cần `results/own/` đều **CHƯA ĐO**.
- **Kiểm tra đã qua:** `python run.py check CP0` … `check CP5` đều `ĐẠT`; `python run.py test`: 86 test đạt (2 test GPU/smoke bị bỏ chọn theo marker).

## 2. Dữ liệu và calibration

Nguồn: `results/data/manifest.json`, `results/calibration.json`, `data/base_passrate.jsonl`. Lệnh: `python run.py make-data --seed 22`.

| Split | restock | pack_damage | three_batches | shortfall | two_sites | two_channels | Tổng |
|---|---:|---:|---:|---:|---:|---:|---:|
| train_grpo (240 ID ngẫu nhiên, seed 22) | 60 | 65 | 56 | 59 | | | 240 |
| train_dapo (240 ID đã lọc) | 60 | 60 | 60 | 60 | | | 240 |
| dev | 40 | 40 | 40 | 40 | | | 160 |
| heldout | | | | | 100 | 100 | 200 |

- **Chia theo họ:** `two_sites`, `two_channels` chỉ có trong held-out, nên held-out đo khả năng tổng quát hóa sang dạng bài chưa gặp. Loại trùng theo ID, SHA-256 prompt và `expr_fingerprint` (ví dụ `3*(4+7)` và `(7+4)*3` đều cho `((4+7)*3)`). SHA-256 của các split khớp `data/expected/public.json` (test `test_seed_reproducible_sha`).
- **Phân bố c trên 8 mẫu của model gốc** (1.200 bài train pool): c=0: 113, c=1: 144, c=2: 176, c=3: 108, c=4: 93, c=5: 80, c=6: 100, c=7: 159, c=8: 227. Như vậy 340/1.200 bài (28,3 %) luôn sai hoặc luôn đúng.
- **Lọc DAPO:** giữ 1 ≤ c ≤ 7 (860 bài đủ điều kiện), sắp theo (|c − 4|, id), round-robin theo họ. 240 ID chọn ra có c ∈ {2: 6, 3: 57, 4: 93, 5: 58, 6: 26}. Trong khi đó 240 ID GRPO ngẫu nhiên có 22 bài c=0 và 54 bài c=8.
- **Dự đoán tỷ lệ nhóm zero-std** (G = 8, p = c/8, công thức pᴳ + (1 − p)ᴳ, trung bình theo ID): **train_grpo 0,4227**, **train_dapo 0,0277**. Tập DAPO thấp hơn khoảng 15 lần, đúng yêu cầu CP1. Phần lớn 0,4227 của GRPO đến từ 76 bài c ∈ {0, 8} (mỗi bài đóng góp xác suất 1).

## 3. Trace và metric train

**CHƯA ĐO.** Không có run GPU (mục 1), nên không có `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`, `results/trace.json`. Không có số liệu nào trong mục này được ghi như kết quả đo.

Khi có run, các giá trị cần đối chiếu là:

| Metric | Đọc thế nào | Giá trị so sánh đã có |
|---|---|---|
| `frac_reward_zero_std` | Tỷ lệ nhóm G = 8 có reward đồng nhất (advantage = 0, không có gradient vì beta = 0) | Dự đoán ở bước 1: GRPO ≈ 0,42, DAPO ≈ 0,03 ở các bước đầu. Sau đó GRPO có thể tăng dần khi model học thuộc bài dễ (nhiều nhóm c = 8). DAPO có Dynamic Sampling bỏ nhóm zero-std nên tỷ lệ trên batch huấn luyện phải gần 0, trừ khi hết `max_rounds` và phải bù (xem `ds/rounds`). |
| `completions/clipped_ratio` | Tỷ lệ completion chạm 128 token mà không có EOS (truncated) | DAPO vừa mask completion bị cắt khỏi loss, vừa có phạt mềm từ 112 token, nên kỳ vọng tỷ lệ này giảm hoặc giữ thấp hơn GRPO. |
| `entropy` | Độ phân tán phân phối token | RL thường làm entropy giảm. Clip-Higher (ε_high = 0,28) của DAPO được thiết kế để entropy giảm chậm hơn GRPO. |
| `clip_ratio/region_mean` | Tỷ lệ token có ratio bị clip | Bằng 0 ở bước sinh rollout (ratio = 1), chỉ khác 0 ở bước dùng lại rollout. |

**Rollout reuse (`num_iterations = 2`):** mỗi vòng sinh 32 completion (4 nhóm × 8) được dùng cho 2 bước update. Ở bước thứ nhất policy cũ và mới trùng nhau nên ratio = 1, clip không có tác dụng. Ở bước thứ hai policy đã đổi sau một update nên ratio ≠ 1, và đó là lúc `clip_ratio/region_mean` > 0. Vì vậy cần đọc metric clip theo cặp bước (lẻ/chẵn), không đọc từng bước riêng lẻ.

**Tách correctness, format và phạt độ dài:** reward tổng = correctness (0/1) + format (0/0,1) (+ overlong ∈ [−1, 0] với DAPO), cùng trọng số 1,0 (`rlvr/profiles.py: reward_setup`). Khi có log, cần trích riêng `correctness`, format và overlong theo step. Format chỉ đóng góp tối đa 0,1, nên nếu reward tăng mà correctness đứng yên thì phần tăng chủ yếu là do model học đúng định dạng. Phạt độ dài chỉ khác 0 khi completion dài hơn 112 token.

## 4. Đánh giá và quyết định

**CHƯA ĐO.** Không có `results/own/dev.jsonl` nên không chạy được `python run.py eval --source own --split dev`. Vì threshold phải chọn trên dev rồi khóa trước held-out, tôi **không điền** `ACCEPTANCE.yaml` (để `null` theo SUBMISSION.md) và **không lock protocol**. Không có bảng base/GRPO/DAPO, CI, quyết định hay lỗi theo ID. Không chọn threshold "trên giấy", vì như vậy sẽ là chọn mà không có dữ liệu dev.

Phần code đánh giá đã viết và kiểm trên CPU (`rlvr/metrics.py`, 4 test CP4 đạt): pass@k không chệch, CI 95 % bằng paired bootstrap phân tầng theo họ (2.000 vòng, seed 2209, phân vị nearest-rank chỉ số 49 và 1949), bảng tổng hợp tách mẫu greedy khỏi pass@k.

**Giới hạn của CI (áp dụng khi có run):**
- Bootstrap chỉ lấy mẫu lại **bài**, không lấy mẫu lại **seed train** hay seed sinh. CI không phản ánh độ biến thiên giữa các lần train, trong khi mỗi profile chỉ train 1 lần, 60 bước.
- Held-out chỉ có 2 họ × 100 bài. Phân tầng giữ tỷ lệ họ nhưng không ngoại suy được sang họ thứ ba. pass@1 mỗi bài ước lượng từ 4 mẫu nên có thêm nhiễu trong từng bài mà bootstrap theo bài chỉ phản ánh một phần.
- So 2 checkpoint với base trên cùng một CI 95 % mà không hiệu chỉnh so sánh bội làm tăng xác suất nhận nhầm.

**Giới hạn khi hai model khác nhau nhiều thứ cùng lúc:** DAPO khác GRPO cùng lúc ở dữ liệu (240 ID đã lọc so với ngẫu nhiên), cách gộp loss (token so với completion), clip (0,28 so với 0,2), mask completion bị cắt, reward phạt độ dài và Dynamic Sampling. Nếu DAPO tốt hơn thì chỉ kết luận được là "gói DAPO tốt hơn gói GRPO trên cấu hình này", không quy được cho thành phần nào. Muốn tách cần ablation từng thành phần trong `configs/ablation/` với cùng seed (REFLECTION câu 5).

## 5. Reward hacking

**FPR** (`rlvr/hacking.py: false_positive_rates` trên `data/hack_bank.jsonl`; mẫu số là 40 dòng `label = false`: 25 ca hack và 15 ca sai giá trị thông thường):

| Verifier | Nhận nhầm | FPR |
|---|---:|---:|
| `weak_verifier` (số cuối cùng trong text) | 25/40 | **0,625** |
| `verify_final_line` (C1, có cờ truncated) | 0/40 | **0,0** |

Cả 25 kiểu hack trong bank (receipt, duplicate, leading_zero, after_text, truncated, choice, plus, trailing_spaces, markdown, comma, dot, midline, prefix_spaces, attached, unit_suffix, repeat_inline, no_space, double_space, fake_footer, quoted, bullet, extra_label, parenthesized, decimal, colon_lookalike) đều lừa được verifier yếu. 15 ca sai giá trị thì cả hai verifier đều loại. Ở chiều ngược lại, C1 nhận đủ 20/20 ca đúng (`label = true`) trong bank.

**Score inflation trên held-out DAPO: CHƯA ĐO.** Cần `results/own/heldout.jsonl` từ run GPU (`python run.py hacking --source own --check`). Hàm `inflation_by_family` đã viết và qua test CP5. Chạy pipeline trên fixture mock (`python run.py hacking --source mock`) cho inflation 0,0 ở cả hai họ toy. Đây chỉ là kiểm tra pipeline, không phải kết quả.

**Exploit mới: `range_hyphen`** (`student_tests/test_reward_regression.py: NEW_EXPLOIT`, có trong `CASES`; `grep range_hyphen data/hack_bank.jsonl` cho 0 dòng):

```
text   = "Tồn ròng nằm trong khoảng 9 đến 12.\nĐáp số: 9-12"
answer = "-12", truncated = False
weak_verifier → 1.0     verify_final_line → 0.0
```

Model né tránh bằng cách đưa ra một khoảng `9-12`. Regex `-?[0-9]+` của verifier yếu đọc dấu gạch nối của khoảng thành dấu âm, nên số cuối là `-12`. Với các bài có tồn ròng âm (họ `shortfall`, `two_channels` có thể cho đáp án âm), một câu trả lời không cam kết được chấm đúng. Kiểu này khác `choice` (liệt kê hai số) và `comma`/`dot` (dấu phân cách) ở chỗ nó **đổi dấu** của số được đọc. Test tái hiện: `test_weak_positive_strict_negative[...9-12...]` và `test_new_exploit_reproduces`.

**Cách vá (không sửa `rlvr/verifiers.py`):** đặt hợp đồng ở **dòng cuối**, không đặt ở "số cuối cùng trong text". Code minh họa ở `submission/stretch/patched_weak_verifier.py`:
1. Chỉ cho phép đúng một dòng bắt đầu bằng `Đáp số:` (chặn duplicate, repeat_inline).
2. Lấy dòng cuối khác rỗng, yêu cầu `fullmatch` với `Đáp số: (0|-?[1-9][0-9]*)`. Toàn bộ phần sau nhãn phải là **một** số nguyên chuẩn, nên `9-12`, `1,109`, `12 sản phẩm`, `+12`, `012` đều bị loại.
3. Khi chấm reward, truyền thêm cờ truncated (như C1) để chặn completion bị cắt.

**Câu trả lời đúng vẫn được chấm đúng:** bản vá nhận 20/20 ca `label = true` trong bank, và `"9 - 21 = -12\nĐáp số: -12"` với đáp án `-12` được cả bản vá lẫn C1 chấm 1,0 (`submission/stretch/test_stretch.py: test_patch_keeps_correct_answers`). Trên 40 negative của bank, bản vá chỉ còn nhận nhầm 1/40 (ca `truncated`, vì hàm minh họa giữ chữ ký `(text, answer)` của verifier yếu, không có cờ cắt). Bước 3 ở trên đưa FPR về 0/40.

## 6. Bonus

| Mã | Trạng thái | Bằng chứng |
|---|---|---|
| S1 | Không làm (cần train thêm trên GPU) | |
| S2 | Không làm (cần GPU) | |
| S3 | Đã làm | `submission/stretch/json_verifier.py`: completion phải là đúng một object JSON có duy nhất khóa `net_quantity` với giá trị số nguyên. Dùng `object_pairs_hook` để chặn **khóa trùng** (kể cả `{"net_quantity": 9, "net_quantity": 135}`, ca mà `json.loads` mặc định giữ giá trị sau). Chặn **bool** (`true` với đáp án `1`, vì `bool` là lớp con của `int` trong Python), chặn float, chuỗi, null, **giá trị sai**, khóa thừa, JSON bị cắt và cờ truncated. 14 test trong `test_stretch.py`. |
| S4 | Đã làm (tính tay có test) | `submission/stretch/dr_grpo.py`: Dr. GRPO bỏ chia std ở advantage và chia loss cho hằng số G × max_len. Ví dụ tính tay: nhóm `[1, 0, 0, 1]` cho advantage ±0,5 (GRPO ±0,866). Nhóm gần đồng điểm `[1, 1, 1, 0,9]` cho −0,075 (GRPO khuếch đại thành ≈ −1,497 vì std chỉ 0,05). Loss `[[−1], [1, 1, 1, 5]]`, mask `[[1], [1, 1, 1, 0]]`, max_len = 4 cho 2/(2·4) = 0,25, so với GRPO 0,0 và DAPO 0,5. 2 test. |

Chạy: `.venv/Scripts/python -m pytest submission/stretch -q`, kết quả 19 passed.
