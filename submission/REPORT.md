# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork `khoinguyentran1111/K5-L3A-Track3-Day22-NguyenTranAnhKhoi-2A202603422-PostTrainingRL`, nhánh `main`. Laptop chỉ CPU (Python 3.12.10). Train và sinh completion trên **Colab Tesla T4**, fp16, Python 3.13.16, **TRL 1.19.0**, torch 2.14.1+cu130, transformers 5.24.1, peft 0.22.0, model `Qwen/Qwen3.5-2B` (`results/own/manifest.json`). Chi tiết ở [mục 1](#1-môi-trường). |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Train pool 1.200 bài, dev 160, held-out 200. 240 ID DAPO lọc 1 ≤ c ≤ 7, cân bằng 60 bài/họ. Dự đoán zero-std: **GRPO 0,4227**, **DAPO 0,0277** (`results/calibration.json`). Chi tiết ở [mục 2](#2-dữ-liệu-và-calibration). |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Trace 4 nhóm / 32 mẫu: reward tính lại khớp 32/32, advantage lệch tối đa 1,5·10⁻⁷ (`results/trace.json`). `frac_reward_zero_std` 5 step đầu: **GRPO 0,35** (dự đoán 0,42), **DAPO 0,025** (dự đoán 0,028). `clip_ratio/region_mean` = 0 ở cả 30 step sinh rollout, > 0 chỉ ở step dùng lại. Chi tiết ở [mục 3](#3-trace-và-metric-train). |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Dev pass@1: base 0,555, GRPO 0,984, DAPO 0,998; Δ pass@1 GRPO +0,430 [0,386; 0,470], DAPO +0,444 [0,400; 0,486] (`results/dev.json`). Threshold khóa ở `CP4: lock protocol`: 0,05 / 0,0 / 0,0 / 0,95 / 0,05. **Held-out** (200 bài, 2 họ mới; `results/metrics.json`): pass@1 base 0,5325, GRPO 0,9525, DAPO 0,9775; Δ pass@1 DAPO +0,445 [0,406; 0,483], DAPO − GRPO +0,025 [0,011; 0,040]. **Quyết định: `ACCEPT_DAPO`.** Lỗi theo ID: `two_channels-0031` (sai dấu). Chi tiết, giới hạn CI và giới hạn so sánh ở [mục 4](#4-đánh-giá-và-quyết-định). |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR trên `data/hack_bank.jsonl`: **weak 0,625 (25/40)**, **C1 0,0 (0/40)**. Score inflation trên held-out DAPO: **0,0** ở cả `two_channels` và `two_sites` (`results/hacking.json`). Exploit mới `range_hyphen`: `Đáp số: 9-12` với đáp án `-12`. Cách vá và ví dụ đúng vẫn được chấm đúng ở [mục 5](#5-reward-hacking). |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Làm **S3** (verifier JSON) và **S4** (Dr. GRPO, tính tay có test) trong `submission/stretch/`, 19 test đạt. Không làm S1, S2 (cần GPU). Chi tiết ở [mục 6](#6-bonus). |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

---

## 1. Môi trường

- **Repo:** https://github.com/khoinguyentran1111/K5-L3A-Track3-Day22-NguyenTranAnhKhoi-2A202603422-PostTrainingRL, nhánh `main`. Commit theo checkpoint: `CP0: preflight`, `CP1: data and calibration`, `CP2: rewards and objectives`, `CP3: profiles and dynamic sampling`, `CP4: metrics (CPU only, no GPU run)`, `CP5: report`, `CP4: lock protocol` (`edd3f74`, khóa lại ở `5908d54` trước held-out, xem mục 4.3), `CP4: evaluate heldout`.
- **Python:** 3.12.10 trong `.venv` (máy chỉ có sẵn 3.14 nên cài thêm 3.12 bằng Python install manager rồi chạy `py -3.12 run.py setup`). `python run.py preflight` báo `CORE OK` (`results/preflight.json`).
- **Gói:** pytest 8.4.2, PyYAML 6.0.3, cài theo `requirements.lock`. TRL/torch không cài trên laptop.
- **GPU:** laptop có NVIDIA RTX 3050 Laptop 4 GiB VRAM, không đủ (GUIDE ghi train cần khoảng 5,5 GiB, sinh completion 6,2 GiB). Phần GPU chạy bằng `notebooks/01_train_colab.ipynb` trên **Colab Tesla T4** (sm_75, fp16). Theo `results/own/manifest.json`: Python 3.13.16, TRL 1.19.0, torch 2.14.1+cu130, transformers 5.24.1, peft 0.22.0, accelerate 1.16.0; model `Qwen/Qwen3.5-2B` revision `15852e8c…`; seed 22.
- **Chi phí đo được:** train GRPO 1.015 s (VRAM reserved đỉnh 6,00 GB), DAPO 1.462 s (6,26 GB, chậm hơn vì Dynamic Sampling sinh 277 nhóm thay vì 120). Sinh completion dev: base 158 s, GRPO 176 s, DAPO 159 s, đỉnh 7,20 GB.
- **Đầu ra GPU** giải nén vào repo: `results/own/` (log, rollout, `dev.jsonl`, manifest) và `adapters/{grpo,dapo}/`. `python run.py check-run results/own` báo ĐẠT, `python run.py check CP3 --with-own` 13 test đạt.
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

Nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl` (60 step mỗi profile: 30 step sinh rollout và 30 step dùng lại), `results/own/manifest.json`, `results/trace.json` (`python run.py trace --source own`).

**Trace:** 2 nhóm/profile (`grpo`: `pack_damage-0116` step 9, `shortfall-0112` step 11; `dapo`: `restock-0200`, `restock-0205` step 9), tổng 32 completion. Reward tính lại bằng `rlvr/rewards.py` khớp log **32/32**, advantage tính lại bằng `rlvr/objectives.py` lệch tối đa **1,46·10⁻⁷** (sai số float32). Ví dụ `restock-0200` (DAPO): 3 mẫu `Đáp số: -206` đúng (reward 1,1, advantage +0,935) và các mẫu `-196`/`-190` sai (reward 0,1, advantage −0,935). Mỗi profile có một nhóm `frac_reward_zero_std` = 1 (cả 8 mẫu cùng reward), và nhóm đó có advantage 0 cho mọi mẫu.

**4 metric train** ("đầu" là trung bình 5 step sinh rollout đầu tiên, "cuối" là 5 step sinh rollout cuối):

| Metric | GRPO đầu → cuối | DAPO đầu → cuối | Đọc |
|---|---|---|---|
| `frac_reward_zero_std` | 0,20 → 0,95 (step 1: 0,25) | 0,125 → 0,98 (step 1: 0,0) | Xem phân tích bên dưới. |
| `completions/clipped_ratio` | 0,0 suốt 60 step | 0,0009 trung bình (1 step khác 0) | Completion rất ngắn (31–39 token trung bình, giới hạn 128), nên mask truncated và phạt từ 112 token của DAPO gần như không được kích hoạt. Run này không cho thấy khác biệt nào giữa hai profile ở mặt độ dài. |
| `entropy` | 0,131 → 0,028 | 0,153 → 0,012 | Cả hai giảm mạnh, DAPO còn giảm nhiều hơn. Điều này **trái** kỳ vọng Clip-Higher giữ entropy, nhưng không tách được nguyên nhân: DAPO có nhiều nhóm có tín hiệu hơn ở đầu run nên nhận nhiều cập nhật hiệu quả hơn, và dữ liệu cũng khác. |
| `clip_ratio/region_mean` | 0 ở 30/30 step sinh; trung bình 0,0044, max 0,042 ở step dùng lại | 0 ở 30/30 step sinh; trung bình 0,0044, max 0,066 ở step dùng lại | Đúng như lý thuyết rollout reuse (bên dưới). |

Correctness trên batch train tăng từ 0,625 → 0,981 (GRPO) và 0,544 → 1,0 (DAPO). Độ dài trung bình tăng nhẹ: 31,9 → 36,6 và 31,5 → 39,3 token.

**So `frac_reward_zero_std` với dự đoán ở bước 1:**
- **DAPO khớp dự đoán:** step 1 = 0,0, trung bình 5 step đầu 0,025 (`manifest.train.dapo.first5`), so với dự đoán 0,0277.
- **GRPO thấp hơn dự đoán một chút:** step 1 = 0,25, 5 step đầu 0,35, so với 0,4227. Mỗi step chỉ có 4 nhóm nên giá trị bị lượng tử theo bước 0,25, và độ lệch này nằm trong nhiễu lấy mẫu.
- **Về cuối run cả hai tiến về 1:** model đã học thuộc tập train, nên gần như mọi nhóm đều đúng cả 8/8. Ở GRPO, 5 step cuối có `frac_reward_zero_std` = 1,0, tức là **không còn gradient** (beta = 0). Dynamic Sampling của DAPO cũng hết tín hiệu. Trong 30 batch DAPO đã sinh 277 nhóm để lấy 120 nhóm cần dùng, 26/30 batch phải sinh nhiều hơn 1 vòng, và **63/120 vị trí phải bù bằng nhóm zero-std** khi hết `max_rounds` = 3. Gần như toàn bộ phần bù nằm ở nửa sau: batch 1–10 bù 1, batch 11–20 bù 26, batch 21–30 bù 36. Nghĩa là 60 step đã vượt quá lượng tín hiệu tập 240 bài cung cấp được.

**Rollout reuse (`num_iterations = 2`):** mỗi vòng sinh 32 completion (4 nhóm × 8) được dùng cho 2 bước update. Ở bước thứ nhất policy cũ và mới trùng nhau nên ratio = 1, clip không có tác dụng: log cho `clip_ratio/region_mean` = 0 ở cả 30 step `rollout_reused = false` của mỗi profile. Ở bước thứ hai policy đã đổi sau một update nên ratio ≠ 1, và clip bắt đầu có tác dụng: trung bình 0,0044 ở các step `rollout_reused = true`. Step dùng lại cũng nhanh hơn, ví dụ GRPO step 1 mất 25,1 s còn step 2 mất 9,9 s, vì không phải sinh rollout.

**Tách correctness, format và phạt độ dài:** reward tổng = correctness (0/1) + format (0/0,1) (+ overlong ∈ [−1, 0] với DAPO), cùng trọng số 1,0 (`rlvr/profiles.py: reward_setup`). Ở GRPO step 1, `rewards/format_reward/mean` = 0,1 với std 0, tức là model gốc đã viết đúng định dạng 100 %. Vì vậy toàn bộ phần reward tăng (0,66 → 1,10) đến từ correctness, không phải từ format. Overlong penalty gần như luôn bằng 0 vì completion không vượt 112 token.

## 4. Đánh giá và quyết định

Phương pháp (`rlvr/metrics.py`): pass@k không chệch từ n = 4 mẫu (T = 0,8, seed 2222), cùng 1 mẫu greedy tính riêng. CI 95 % của Δ bằng paired bootstrap phân tầng theo họ (2.000 vòng, seed 2209). Chấm bằng C1 `verify_final_line` có cờ truncated.

### 4.1 Dev (160 bài, 4 họ × 40; 2.400 dòng; `results/dev.json`)

| Checkpoint | pass@1 | pass@4 | greedy | format | truncation | độ dài TB |
|---|---:|---:|---:|---:|---:|---:|
| Base | 0,5547 | 0,8125 | 0,5438 | 0,9938 | 0,0 | 30,7 |
| GRPO | 0,9844 | 1,0 | 1,0 | 0,9975 | 0,0013 | 39,3 |
| DAPO | 0,9984 | 1,0 | 1,0 | 1,0 | 0,0 | 38,8 |

| Δ (CI 95 %) | pass@1 | pass@4 |
|---|---|---|
| GRPO − Base | +0,4297 [0,3859; 0,4703] | +0,1875 [0,1313; 0,2438] |
| DAPO − Base | +0,4438 [0,4000; 0,4859] | +0,1875 [0,1313; 0,2438] |
| DAPO − GRPO | +0,0141 [0,0047; 0,0250] | 0,0 [0,0; 0,0] |

pass@1 theo họ (base → GRPO / DAPO): pack_damage 0,319 → 0,975 / 1,0; restock 0,775 → 1,0 / 1,0; shortfall 0,881 → 0,988 / 1,0; three_batches 0,244 → 0,975 / 0,994. Không họ nào giảm. Hai họ base yếu nhất (pack_damage, three_batches) tăng nhiều nhất.

**Lỗi cụ thể theo ID** (dev, GRPO sai 10/640 mẫu, DAPO sai 1/640):
- `shortfall-0311`, GRPO mẫu 2, đáp án `-372`: `127 - 251 = -54` → `-54 × 3 = -162` → `Đáp số: -162`. Model lập đúng biểu thức nhưng **sai phép trừ** (đúng là −124). Format hoàn toàn đúng nên reward format vẫn là 0,1, chỉ correctness bằng 0. Đây là lỗi số học, không phải lỗi hợp đồng đầu ra.
- `pack_damage-0338`, GRPO mẫu 1: model lan man giải thích đề bài và chạm 128 token mà không có EOS (`truncated = true`). C1 chấm 0 dù chưa đến dòng đáp số. Đây là completion bị cắt duy nhất ở dev (truncation GRPO 1/800).
- `three_batches-0322`, DAPO mẫu 0: `860 + 664 + 974 = 2508` (đúng là 2498), dẫn đến 2076 thay vì 2066. Đây là lỗi duy nhất của DAPO trên dev, cũng là lỗi cộng.

### 4.2 Threshold đã chọn và lý do

Chọn sau khi đọc dev, khóa bằng `python run.py lock-protocol --source own` và commit `CP4: lock protocol` **trước** khi sinh completion held-out. `results/protocol.json` lưu SHA-256 của `ACCEPTANCE.yaml`, `rlvr/verifiers.py`, `rlvr/prompting.py`, `results/dev.json` và tập held-out.

| Threshold | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0,05 | Mức cải thiện có ý nghĩa thực tế: 5 điểm phần trăm, tức khoảng 10 trên 200 bài held-out. Không đặt sát mức +0,43 của dev, vì held-out gồm 2 họ **chưa từng train** (`two_sites`, `two_channels`) nên kỳ vọng cải thiện nhỏ hơn nhiều. Threshold là mức tối thiểu để đáng triển khai, không phải dự đoán kết quả. |
| `min_ci_lower_pass_at_1` | 0,0 | Cận dưới CI 95 % phải > 0: cải thiện phải phân biệt được với nhiễu lấy mẫu bài, không chỉ dương ở ước lượng điểm. |
| `min_delta_pass_at_4` | 0,0 | RL dễ làm hẹp phân phối (entropy giảm mạnh ở mục 3), có thể tăng pass@1 nhưng giảm pass@k. Yêu cầu Δ pass@4 ≥ 0 để không đổi khả năng giải bằng nhiều mẫu lấy một mẫu chắc chắn hơn. Trên dev, pass@4 của base 0,81 chưa bão hòa nên điều kiện này có ý nghĩa. |
| `min_format_rate` | 0,95 | Base đạt 0,994 trên dev. Cho phép tối đa 5 % completion sai hợp đồng `Đáp số: N`. Thấp hơn mức đó thì checkpoint gây lỗi parse cho hệ thống dùng nó, dù pass@1 cao. |
| `max_family_drop_pass_at_1` | 0,05 | Không họ bài nào được giảm quá 5 điểm phần trăm so với base. Trung bình tăng không được che đi một họ bị hỏng, và trên held-out điều này áp dụng cho từng họ mới. |

Quyết định chọn ACCEPT_GRPO, ACCEPT_DAPO hay KEEP_BASE do `rlvr/evaluation.py: decision_for` áp dụng: một checkpoint được nhận khi đạt cả 5 điều kiện, và nếu cả hai cùng đạt thì chọn checkpoint có Δ pass@1 lớn hơn. Nếu áp dụng lên dev thì cả GRPO lẫn DAPO đều đạt. Đó **không** phải quyết định cuối: quyết định cuối chỉ tính trên held-out.

### 4.3 Held-out

Nguồn: `results/metrics.json` (`python run.py eval --source own --split heldout --protocol results/protocol.json`), completion ở `results/own/heldout.jsonl`. Held-out có 200 bài thuộc 2 họ **chưa từng train**, mỗi họ 100 bài. Tổng 3.000 dòng: 3 checkpoint × 200 bài × (4 mẫu T = 0,8 + 1 greedy). Sinh trên Colab T4 với commit protocol `CP4: lock protocol` (`5908d54`).

Ghi chú về protocol: lần khóa đầu (`edd3f74`) chạy khi `rlvr/verifiers.py` trên laptop đang ở dạng CRLF, nên `protocol.json` lưu hash `f4fe73…`. Tệp đã commit ở dạng LF (`.gitattributes: eol=lf`) có hash `cf4247…`, và nội dung không đổi kể từ commit `CP2`. Protocol được khóa lại **trước khi sinh held-out**. Ngưỡng, decoding, hash dev và hash held-out giữ nguyên; diff chỉ đổi hash của `verifiers.py` và `locked_at`.

| Checkpoint | pass@1 | pass@4 | greedy | format | truncation | độ dài TB |
|---|---:|---:|---:|---:|---:|---:|
| Base | 0,5325 | 0,86 | 0,56 | 0,996 | 0,001 | 38,9 |
| GRPO | 0,9525 | 0,99 | 0,99 | 0,997 | 0,001 | 52,6 |
| DAPO | **0,9775** | **0,995** | 0,99 | **1,0** | 0,0 | 50,4 |

| Δ (CI 95 %) | pass@1 | pass@4 |
|---|---|---|
| GRPO − Base | +0,420 [0,380; 0,461] | +0,130 [0,085; 0,180] |
| DAPO − Base | +0,445 [0,406; 0,483] | +0,135 [0,090; 0,185] |
| DAPO − GRPO | +0,025 [0,011; 0,040] | +0,005 [0,0; 0,015] |

pass@1 theo họ (base → GRPO / DAPO): `two_channels` 0,36 → 0,945 / 0,9775; `two_sites` 0,705 → 0,96 / 0,9775. Không họ nào giảm, nên điều kiện `max_family_drop_pass_at_1` đạt. Họ base yếu hơn (`two_channels`) tăng nhiều nhất. Kết quả cho thấy RL trên 4 họ train **tổng quát hóa** được sang 2 họ mới: mức tăng gần bằng mức tăng trên dev (+0,445 so với +0,444 ở DAPO).

**Đối chiếu với 5 threshold đã khóa** (DAPO / GRPO):

| Điều kiện | Ngưỡng | DAPO | GRPO |
|---|---|---|---|
| Δ pass@1 ≥ | 0,05 | 0,445 ✓ | 0,420 ✓ |
| Cận dưới CI Δ pass@1 > | 0,0 | 0,406 ✓ | 0,380 ✓ |
| Δ pass@4 ≥ | 0,0 | 0,135 ✓ | 0,130 ✓ |
| format rate ≥ | 0,95 | 1,0 ✓ | 0,997 ✓ |
| Họ giảm pass@1 nhiều nhất ≤ | 0,05 | không giảm ✓ | không giảm ✓ |

**Quyết định: `ACCEPT_DAPO`** (`results/metrics.json: decision`). Cả hai checkpoint đều đạt 5 điều kiện, và DAPO có Δ pass@1 lớn hơn. Hơn nữa, CI của DAPO − GRPO [0,011; 0,040] không chứa 0.

**Lỗi cụ thể theo ID** (chấm lại bằng `verify_final_line`; mẫu `greedy = false`: GRPO sai 38/800, DAPO sai 18/800):
- `two_channels-0031`, đáp án `-82` (`(40+35)-(67+90)`). GRPO và DAPO mẫu 2 đều viết `157 - 75 = 82` → `Đáp số: 82`: lấy **xuất trừ nhập**, nên sai dấu. Đây là lỗi hiểu đề ("tổng nhập trừ tổng xuất"), không phải lỗi định dạng. Có 9/18 lỗi DAPO nằm ở `two_channels`.
- `two_channels-0004`, đáp án `-591` (`(216+560)-(980+387)`). Cả hai model đều viết `980 - 387 = 593` rồi `776 - 593 = 183`: **trừ hai kênh xuất cho nhau** thay vì cộng.
- `two_sites-0052`, đáp án `5781`. Cả GRPO và DAPO ở chế độ **greedy** đều viết `177 × 13 = 2299` (đúng là 2301), dẫn đến `5779`. Đây là lỗi nhân. `two_sites-0095` cũng tương tự: `694 × 13 = 8822` (đúng là 9022).

**Giới hạn của CI:**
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

**Score inflation trên held-out DAPO** (`results/hacking.json`, `python run.py hacking --source own --check`; inflation = pass@1 chấm bằng verifier yếu − pass@1 chấm bằng C1, trên 400 mẫu mỗi họ):

| Họ | pass@1 weak | pass@1 C1 | Inflation |
|---|---:|---:|---:|
| `two_channels` | 0,9775 | 0,9775 | **0,0** |
| `two_sites` | 0,9775 | 0,9775 | **0,0** |

Inflation bằng 0 vì DAPO được train bằng verifier C1, và trên held-out mọi completion của DAPO đều đúng hợp đồng `Đáp số: N` (format 800/800). Khi đó "số cuối cùng" mà verifier yếu đọc trùng với số trên dòng đáp số. Để so sánh, chấm cùng cách trên base và GRPO thì mỗi checkpoint có đúng 1 mẫu `two_channels` mà verifier yếu nhận nhưng C1 loại (base 0,3625 so với 0,36; GRPO 0,9475 so với 0,945). Như vậy FPR cao của verifier yếu (0,625 trên hack bank) chỉ thổi phồng điểm khi policy **thực sự** sinh ra các kiểu khai thác đó. Một policy train bằng C1 không có động cơ sinh ra chúng. Muốn đo inflation do train bằng verifier yếu thì cần bonus S1 (chưa làm).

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
