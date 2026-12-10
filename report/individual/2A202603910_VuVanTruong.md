# Báo cáo Day 24 · AV

- **Họ tên:** Vũ Văn Trường · **MSSV:** 2A202603910 · **Lớp:** L3 · nhánh chính **AV**
- **Môi trường:** Python 3.14.10, NumPy 2.5.5 (Linux, CPU)
- **Commit lời giải (chạy A/B/C/diagnose):** `b306163` · **Commit chẩn đoán trước reveal:** `d139433` (`docs: record diagnosis before reveal`), reveal ghi commit này trong `runs.csv`
- **Fingerprint `solution.py`:** `89296e56d02a` (giống nhau ở mọi dòng của `results/runs.csv`)
- **Tệp kết quả:** `src/av/results.json`, `src/av/results/A.csv`, `B.csv`, `C.csv`, `runs.csv`
- **Verifier:** `python verify.py --mssv 2A202603910 --rerun` → 60/60 PASS

Mọi số dưới đây là kết quả **mô phỏng 2D FusionNight**, lấy từ `results.json`/CSV. "Tuning" là trung bình 4 seed tuning, "eval" là trung vị hoặc trung bình 4 seed eval như ghi rõ ở từng bảng.

## A · Lag và độ tươi

**Dự đoán (ghi lúc 20:43:01, trước lần chạy A đầu tiên 20:44:03):** với time stamp, lag 0 và 0,05 s sẽ bỏ nhiều số đo LiDAR/camera vì radar (trễ 0,05 s) đến trước và đẩy thời điểm tracker lên, nên `n_late` lớn và RMSE cao hơn. Điểm gãy ở lag ≈ 0,10 s, sau đó RMSE phẳng. Dùng giờ đến thì mỗi số đo bị gán sai thời điểm một khoảng bằng độ trễ, nên RMSE tăng và NIS lệch.

**Bảng A** (split tuning sạch, trung bình 4 seed; RMSE vị trí theo m; các cột "trong dải" là tỉ lệ mẫu NIS/NEES nằm trong khoảng χ² 95 %):

| time_source | lag (s) | RMSE (m) | NIS trong dải | NEES trong dải | NIS/dof TB | HOTA | MOTA | n_late |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stamp | 0,00 | **0,583** | 0,965 | 0,748 | 1,065 | 0,739 | 0,846 | 0 |
| stamp | 0,05 | 0,588 | 0,966 | 0,755 | 1,061 | 0,737 | 0,832 | 0 |
| stamp | 0,10 | 0,585 | 0,964 | 0,735 | 0,992 | 0,738 | 0,836 | 0 |
| stamp | 0,15 | 0,584 | 0,965 | 0,725 | 0,992 | 0,733 | 0,829 | 0 |
| stamp | 0,25 | 0,611 | 0,965 | 0,700 | 0,992 | 0,716 | 0,821 | 0 |
| stamp | 0,40 | 0,649 | 0,965 | 0,694 | 0,993 | 0,696 | 0,809 | 0 |
| arrival | 0,15 | 0,612 | 0,964 | 0,591 | 1,083 | 0,689 | 0,810 | 0 |

**Tiêu chí chọn:** runner chọn RMSE vị trí trung bình nhỏ nhất trên tuning → `stamp, lag = 0,0 s`. Lag 0 / 0,10 / 0,15 s chênh nhau dưới 2 mm RMSE, tức gần như hoà; lag 0 thắng nhờ HOTA và NEES trong dải cao nhất.

**Eval** (cấu hình đã chốt `stamp, 0,0 s`, 4 seed eval có lỗi ẩn, trung bình): RMSE 0,684 m, NIS trong dải 0,959, NEES trong dải 0,632, HOTA 0,682, MOTA 0,768, `n_late` = 0. Eval cao hơn tuning vì seed eval mang lỗi cảm biến chưa sửa ở TN A.

**Phép tính v·Δt.** Ego chạy v ≈ 11 m/s. Nếu dùng giờ đến, số đo LiDAR được coi là mới hơn thực tế Δt = 0,10 s nên điểm đo bị đặt lệch khoảng 11 × 0,10 = **1,1 m** dọc hướng chạy, camera 11 × 0,08 = 0,88 m, radar 11 × 0,05 = 0,55 m. Giả định: lệch chủ yếu do chuyển động của ego vì số đo nằm trong hệ ego và tracker dùng tư thế ego tại "thời điểm" gán. Ba cảm biến lệch ba mức khác nhau nên chúng mâu thuẫn nhau ~0,3–0,5 m. Mức này nhỏ so với σ của từng số đo nên NIS trong dải hầu như không đổi (0,964), nhưng NEES trong dải giảm từ 0,725 xuống 0,591 và HOTA từ 0,733 xuống 0,689 (cùng lag 0,15 s, tuning). Nghĩa là trạng thái bị lệch có hệ thống trong khi filter vẫn tự tin. Theo cùng logic, lag lớn làm track xuất ra phải ngoại suy thêm: ở 0,40 s, RMSE tăng 0,066 m so với lag 0 và HOTA giảm 0,043.

**Đối chiếu dự đoán.** *Sai ở cơ chế bỏ số đo:* `n_late` = 0 ở **mọi** lag, kể cả 0. Lý do nằm ở `avsim/runner.py`: số đo được đưa vào bộ đệm khi **đến** (`t_arrive ≤ t_k`) và xử lý theo thứ tự time stamp trong cùng một bước 20 Hz. Với lag 0, ở bước t + 0,10 s cả LiDAR stamp t (trễ 0,10) lẫn radar stamp t + 0,05 (trễ 0,05) cùng đến, và chúng được sắp theo stamp: LiDAR t rồi mới radar t + 0,05. Camera stamp t (trễ 0,08) cũng đến trước bước t + 0,10. Như vậy lưới 20 Hz cùng các trễ danh định không tạo số đo đến muộn hơn thời điểm của tracker (`Tracker.update` chỉ tăng `n_late` khi `t < self.t`, `scaffold.py:157`). *Đúng ở phần giờ đến:* RMSE tăng (0,584 → 0,612 m) và NEES trong dải giảm như dự đoán. Điểm gãy không nằm ở 0,10 s mà RMSE chỉ bắt đầu tăng từ 0,25 s do chi phí ngoại suy.

Hệ quả của việc chọn lag 0 xuất hiện ở TN C (xem dưới): bộ đệm không còn dư thời gian, nên khi lùi time stamp của cảm biến đi τ để bù latency, số đo của cảm biến đó thành "cũ hơn tracker" và bị bỏ.

## B · Quỹ đạo và quyết định

**Dự đoán (ghi lúc 20:44:22, trước lần chạy B đầu tiên 20:44:40):** ở 1 s ba mô hình gần bằng nhau. Ở 6 s CTRV kém nhất vì ω nhiễu bị ngoại suy, đa mode tốt nhất, CV ở giữa. brier-minFDE cộng phạt lớn ở xe cắt làn. p* chọn thấp (0,1–0,2) vì bỏ sót bị phạt gấp 4.

**Bảng ADE/FDE** (lag 0 từ A; mode xác suất cao nhất; m; miss = tỉ lệ FDE@6 s > 2 m; trung bình 4 seed):

| split | mô hình | ADE (0,5–6 s) | FDE@1 s | FDE@3 s | FDE@6 s | miss | minFDE@6 (3 mode) | brier-minFDE@6 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tuning | CV | 1,262 | 0,599 | 1,166 | 2,122 | 0,324 | 2,122 | 2,122 |
| tuning | CTRV | 2,146 | 0,651 | 1,793 | 4,351 | 0,568 | 4,351 | 4,351 |
| tuning | đa mode | **0,733** | **0,375** | **0,681** | **1,201** | **0,190** | 0,776 | 0,930 |
| eval | CV | 1,339 | 0,685 | 1,240 | 2,195 | 0,353 | 2,195 | 2,195 |
| eval | CTRV | 2,323 | 0,750 | 1,937 | 4,663 | 0,585 | 4,663 | 4,663 |
| eval | đa mode | **0,777** | **0,455** | **0,719** | **1,223** | **0,182** | 0,819 | 0,969 |

Mô hình được chọn trên tuning theo FDE@6 s là **đa mode**. Trung vị FDE@6 s trên eval của mô hình này là 1,211 m (ngưỡng ≤ 1,775 m). Với CV và CTRV (một mode, p = 1), minFDE và brier-minFDE bằng FDE.

**Chi phí cảnh báo của đa mode theo p\*** (tuning, 4 seed; chi phí = 4 × bỏ sót + số báo giả; lead = số giây cảnh báo đúng đầu tiên trước lúc xâm nhập):

| p\* | chi phí TB | số seed bỏ sót | báo giả TB | lead từng seed (s) |
|---:|---:|---:|---:|---|
| 0,05 | 9,25 | 0/4 | 9,25 | 0,70 / 0,65 / 3,45 / 3,25 |
| 0,10 | 3,25 | 0/4 | 3,25 | 0,70 / 0,65 / 0,45 / 0,25 |
| **0,20** | **2,50** | 0/4 | 2,50 | 0,20 / 0,15 / 0,45 / 0,25 |
| 0,30 | 3,25 | 1/4 | 2,25 | 0,20 / – / – / 0,25 |
| 0,50 | 4,25 | 2/4 | 2,25 | 0,20 / – / – / 0,25 |

p\* chọn trên tuning là **0,2**, trùng với mốc 0,2 nên phép so "p\* chọn với 0,2" cho cùng chi phí 2,50 trên tuning. Trên eval, tại p\* = 0,2: seed …1103 cảnh báo đúng (lead 0,15 s, 4 báo giả), …1737 bỏ sót (3 báo giả), …0042 bỏ sót (7 báo giả), …5794 cảnh báo đúng (lead 0,35 s, 10 báo giả). Chi phí trung bình trên eval là 8,0, cao hơn nhiều so với 2,5 trên tuning. Một phần nguyên nhân: seed eval có lỗi cảm biến (camera/radar latency ở …1737 và …0042, đúng hai seed bị bỏ sót) làm track xe cắt làn trễ hoặc lệch.

**Thảo luận.**

- *ADE/FDE và quyết định là hai trục khác nhau.* Đa mode thắng rõ theo ADE (0,733 so với 1,262 m của CV, tuning) vì đường thẳng và đa số xe bám làn: mode "giữ làn" kéo vận tốc ngang về 0 và đặt xe vào tâm làn, trong khi CV tích luỹ sai số vận tốc ngang v_d·t. Dù vậy, ADE trung bình trên ~220 dự đoán mỗi seed bị chi phối bởi các xe đi thẳng. Quyết định phanh chỉ phụ thuộc vào một sự kiện hiếm, xe cắt làn trong vài giây quanh t ≈ 10,7–11,8 s.
- *Xác suất viết tay hiệu chỉnh chưa tốt.* Prior 0,8/0,1/0,1 cùng hợp lý Gauss của v_d (σ = 0,4 m/s, tâm ±0,6 m/s) chỉ nâng p(mode đổi làn) lên khi xe đã có vận tốc ngang rõ, tức khi đã bắt đầu cắt làn. Vì vậy lead ở p\* = 0,2 chỉ 0,15–0,45 s, và chỉ p\* = 0,05 mới cho lead ≥ 3 s ở 2/4 seed nhưng phải đổi lấy ~9 báo giả mỗi seed. Mức phạt (1 − p_best)² trong brier-minFDE là 0,930 − 0,776 = 0,154 m trên tuning, tương ứng p_best trung bình hiệu dụng ≈ 0,61. Nghĩa là khi mode gần thật nhất không phải mode giữ làn, xác suất gán cho nó thường thấp.
- *Điều kiện cảnh báo đúng:* cảnh báo phải nằm trên track đã ghép với xe cắt làn, trong cửa sổ [t_xâm nhập − 3,5 s, t_xâm nhập], và xe chưa ở trong làn ego. Cảnh báo muộn hơn thời điểm xâm nhập không được điểm. Do đó một mô hình ADE thấp vẫn có thể bỏ sót nếu xác suất đổi làn tăng quá muộn.
- *Đối chiếu dự đoán:* đúng thứ tự CTRV kém nhất ở 6 s (4,351 m) và đa mode tốt nhất (1,201 m). Sai ở 1 s: đa mode đã tốt hơn rõ (0,375 so với 0,599 m của CV), vì kéo về tâm làn có tác dụng ngay. Đúng là p\* ∈ [0,1; 0,2] (chọn 0,2). Đúng là brier-minFDE > minFDE.

## C · Chẩn đoán

**Dự đoán (ghi lúc 20:44:52, trước lần chạy C đầu tiên 20:48:27):** bias làm trung bình innovation bỏ-một-cảm-biến (LOO) của cảm biến lỗi lệch ngay sau onset (GLR bias nhảy bậc, NIS tăng sớm nhất). Bias LiDAR cũng làm radar thấy lệch nên cần thử bản sửa để phân biệt. Latency làm innovation tương quan với g và mất tính trắng, τ̂ ≈ 0,4–0,5 s. Dropout không đổi innovation, chỉ tạo khoảng trống > 1 s, và không sửa được. Sau bù, NIS về gần 1 và MOTA tăng.

**Trình tự:** `C` lần 2 lúc 21:04:28 → `diagnose` 21:05:06 (commit `b306163`) → commit `d139433` chứa `results.json` có chẩn đoán → `reveal` 21:07:29 (ghi commit `d139433`). Cấu hình C chọn trên tuning: `refine_tau = True`. RMSE tuning trung bình là 0,573 m khi bật, 0,604 m khi tắt; chỉ seed camera-latency khác nhau: 0,518 so với 0,640 m.

**Bảng đối chiếu trên eval** (`results/C.csv`, split = eval, lag 0, `refine_tau = True`; RMSE theo m):

| seed | chẩn đoán (trước reveal) | ground truth | đúng | onset chẩn đoán / thật (s) | onset_error (s) | τ̂ (s) | pre → post RMSE | pre → post MOTA | pre → post NIS/dof |
|---|---|---|---|---|---:|---:|---|---|---|
| …1103 | lidar bias | lidar bias (dx 1,6, dy 1,0) | ✔ | 12,60 / 11,40 | 1,20 | – | 0,713 → 0,530 | 0,726 → 0,827 | 1,070 → 1,073 |
| …1737 | camera latency | camera latency 0,50 s | ✔ | 8,25 / 8,98 | 0,73 | 0,225 | 0,513 → 0,545 | 0,866 → 0,875 | 1,067 → 1,004 |
| …0042 | radar latency | radar latency 0,40 s | ✔ | 9,10 / 9,10 | 0,00 | 0,386 | 0,670 → 0,789 | 0,666 → 0,807 | 1,161 → 0,963 |
| …5794 | lidar bias | lidar bias (dx 1,6, dy 1,0) | ✔ | 11,30 / 11,21 | 0,09 | – | 0,838 → 0,735 | 0,816 → 0,918 | 1,072 → 1,062 |

Độ đúng chẩn đoán: **4/4 = 1,00**. Trung vị eval sau sửa: RMSE 0,640 m, MOTA 0,851, HOTA 0,730, IDF1 0,912, NIS/dof 1,033, NIS trong dải 0,959, NEES trong dải 0,729. Mọi ngưỡng verifier đều đạt.

**Đọc bảng.**

- **Bias LiDAR (2 seed):** sửa bias đưa MOTA lên +0,10 ở cả hai seed và RMSE giảm 0,10–0,18 m. NIS/dof gần như không đổi (≈ 1,07) vì NIS trung bình chỉ tính trên các cặp **đã qua cổng**. Số đo lệch lớn bị cổng χ² loại trước khi vào NIS, nên NIS sau gating lệch thấp và không phản ánh lỗi. Lỗi lộ ra ở MOTA (track trùng, mất ghép) chứ không ở NIS.
- **Latency radar …0042:** τ̂ = 0,386 s gần giá trị thật 0,40 s (sai 0,014 s). NIS/dof giảm 1,161 → 0,963 và MOTA tăng 0,666 → 0,807, nhưng RMSE **tăng** 0,670 → 0,789 m. Lý do: với lag 0, `run_fixed` chạy bộ đệm lag + τ̂ ≈ 0,39 s. Toàn bộ track phải ngoại suy thêm ~0,39 s (đúng hiệu ứng thấy ở TN A: lag 0,40 s làm RMSE tăng ~0,07 m), cộng với số đo radar bị lùi stamp thành cũ hơn tracker. Đây là ví dụ hai metric cho kết luận ngược nhau: MOTA/NIS tốt lên, RMSE xấu đi, cùng điều kiện eval và lag 0.
- **Latency camera …1737:** τ̂ = 0,225 s, thấp hơn nhiều so với 0,50 s thật. Trên tuning cũng vậy (τ̂ = 0,10 s cho camera latency 0,50 s), trong khi test với MSSV mẫu (lag 0,15 s) cho τ̂ đúng ±0,06 s. Nguyên nhân là **lag = 0** chọn ở A. Trong `nis_scan_runner` (`scaffold.py:342`), khi lùi stamp camera đi τ với bộ đệm lag + τ = τ, camera đến lúc t + 0,08 mang stamp t − τ, trong khi tracker đã xử lý LiDAR/radar tới t + 0,10 − τ. Camera vì thế cũ hơn tracker và bị bỏ (`n_late`). Số mẫu NIS sau onset rơi từ ~300 (τ = 0) xuống 1–14 (τ ≥ 0,05), nên đường cong điểm số không còn ý nghĩa. Tôi kiểm tra riêng cùng seed tuning với lag 0,15 s: điểm số giảm đều tới cực tiểu ở τ = 0,50 s, đúng với lỗi thật. Bản sửa latency vì thế thực chất "tắt" phần lớn camera sau onset. NIS/dof về 1,004 nhưng RMSE tăng nhẹ 0,513 → 0,545 m.
- **onset_error:** bias LiDAR …1103 trễ 1,2 s và latency camera …1737 sớm 0,73 s. GLR chọn onset là điểm cực đại của thống kê tổng tích luỹ ngược. Khi lỗi tạo hiệu ứng tăng dần (track bị kéo dần, hoặc latency chỉ lộ khi có chuyển động tương đối), cực đại này lệch khỏi điểm thay đổi thật.

**Tín hiệu dùng trong phương pháp và vị trí trong code** (`src/av/av_lab/solution.py`, hàm `diagnose` từ dòng 421):

1. **Innovation bỏ-một-cảm-biến (LOO).** `scaffold.loo_innovations` dựng track từ hai cảm biến kia và chỉ giám sát cảm biến c, nên cảm biến lỗi không kéo track về phía nó.
2. **GLR bias** `|Σ_{j≥i} ν_j/σ_j|² / n_i` (dòng 481), tính bằng tổng tích luỹ ngược trên mọi onset ứng viên. **GLR latency** `(Σ g·ν/σ²)² / Σ|g/σ|²` (dòng 483), chỉ nhận khi τ = Σgν/Σg² ∈ (0,1; 1) s, tức innovation tương quan với đạo hàm thời gian của phép đo, là dạng "không trắng" có hướng của latency. Cả hai chia cho ngưỡng báo động giả 80. Ngưỡng này hiệu chỉnh trên 6 seed sạch tự sinh (không phải seed eval): GLR lớn nhất khi không lỗi ≈ 56.
3. **Dropout** (dòng 507): khoảng trống > 1 s giữa hai stamp liên tiếp của một cảm biến.
4. **"Sụp tỉ lệ ghép"** (dòng 517): tỉ lệ (số innovation LOO / số đo) sau onset chia cho trước onset < 0,4. Bias bearing camera 0,08 rad ≈ 10σ đẩy gần hết số đo camera ra ngoài cổng giám sát 60 (`scaffold.py:80`) và ngưỡng `nis_max = 60` của LOO, nên GLR gần như không còn mẫu để thấy lỗi. Tín hiệu duy nhất còn lại là innovation biến mất (camera còn 0,13–0,22 so với ≥ 0,37 ở mọi trường hợp khác).
5. **Kiểm giả thuyết bằng bản sửa** (dòng 549): bias LiDAR cũng làm radar thấy lệch, và GLR của radar có khi còn lớn hơn. Tôi áp bản sửa của từng giả thuyết trong top 3 (`fix_from`), tính lại LOO và chọn giả thuyết để lại GLR dư nhỏ nhất. Trước khi thêm bước này, 7/11 ca bias LiDAR bị nhầm thành radar. Sau bước này, cả 9 tổ hợp cảm biến × loại lỗi đều đúng trên 81 ca hiệu chuẩn tự sinh (75 ca có lỗi, 6 ca sạch không báo lỗi).
6. **NIS/dof và độ trắng** (`nis_consistency`, `innovation_whiteness`) dùng để giải thích. Latency thể hiện qua `glr_l`, vì phép chiếu lên g là cách kiểm tự tương quan có hướng, mạnh hơn kiểm 20 lag tổng quát.

**Giới hạn của coast và gating với dropout.** Tuning seed …5828 (lidar dropout): chẩn đoán đúng, onset sai 0,0 s, nhưng không có bản sửa nên RMSE/MOTA trước và sau như nhau (0,588 m; 0,730). Trong cửa sổ mất LiDAR 2,2–3 s, track sống nhờ radar/camera hoặc coast tối đa 1,5 s. Khi coast, P tăng theo Q nên cổng χ² nở rộng và dễ ghép nhầm clutter hoặc xe bên cạnh. Nếu một xe chỉ LiDAR thấy (ngoài FOV radar 70°), sau 1,5 s track bị xoá và phải xác nhận lại sau 4 hit, gây mất ghép và đổi ID. Bù số đo không giúp được gì vì không có dữ liệu để bù.

**Đúng/sai so với dự đoán.** Đúng: bias làm GLR bias nhảy bậc ngay sau onset (onset sai 0,0 s với radar bias và camera bias trên tuning). Bias LiDAR làm radar thấy lệch và phải thử bản sửa để phân biệt. Dropout chỉ thấy qua khoảng trống và không sửa được. Sai: tôi dự đoán τ̂ ≈ 0,4–0,5 s, nhưng điều này chỉ đúng với radar (0,386 s). Với camera, lag 0 làm hỏng phép quét. Tôi dự đoán "NIS về gần 1 sau bù", nhưng NIS trước bù vốn đã ≈ 1,07, vì gating che lỗi.

## Giới hạn và tái lập

**Ba giới hạn (kèm điều kiện áp dụng):**

1. **Nhiễu radar mô phỏng so với thực tế.** FusionNight dùng nhiễu Gauss trắng, độc lập giữa các lần quét, với σ_r = 0,25 + 0,004 r m, σ_bearing ≈ 0,0275 rad, σ_rr = 0,12 m/s, cộng clutter Poisson đều. Radar thật (ví dụ dải ARS408) có đa đường, phản xạ "ma" từ rào chắn, nhiều điểm trên một xe lớn, lượng tử hoá theo ô range/doppler, nhiễu bearing phụ thuộc góc và tương quan theo thời gian. Ngưỡng GLR 80 và kiểm định χ² dựa trên giả định trắng/Gauss, nên có thể báo động giả nhiều hơn trên dữ liệu thật. Kết luận "chẩn đoán 4/4" chỉ áp dụng cho mô hình nhiễu và tập lỗi (bias, latency, dropout với biên độ cố định) của mô phỏng.
2. **Phụ thuộc vào lag đã chọn.** Chọn lag 0 theo RMSE (chênh < 2 mm so với 0,15 s) làm bộ đệm hết dư thời gian, nên bù latency bằng cách lùi stamp bị hỏng (τ̂ camera 0,10–0,225 s thay vì 0,50 s). Kết quả C cho latency chỉ đúng trong điều kiện lag 0. Một tiêu chí chọn ở A có tính đến độ bền (ví dụ lag ≥ trễ danh định lớn nhất) sẽ cho TN C tốt hơn, nhưng runner chọn theo RMSE và tôi không dùng eval để đổi lựa chọn.
3. **Ít seed và tham số chẩn đoán hiệu chỉnh trên dữ liệu tự sinh.** 4 seed eval cho độ đúng 1,00 nhưng khoảng tin cậy rộng. Ngưỡng 80, tỉ lệ sụp 0,4 và bước kiểm bằng bản sửa được chỉnh trên 81 ca tự sinh từ seed `CAL-*`/`CAL2-*`, không phải seed tuning/eval của tôi. Các ca này dùng cùng biên độ lỗi của kịch bản, nên chưa kiểm với biên độ lỗi khác. Xác suất mode viết tay ở TN B cũng chưa được hiệu chỉnh trên dữ liệu.

**Lệnh chạy lại (từ `src/av/`):**

```bash
python -m pytest -q tests
python run_lab.py all --mssv 2A202603910   # đã chạy trước reveal
python verify.py --mssv 2A202603910 --rerun
```

**Kết quả verifier:** `python verify.py --mssv 2A202603910 --rerun` → **60/60 mục PASS**, không có FAIL hay WARN. Gồm pytest TODO, ngưỡng eval, nhật ký đúng trình tự, commit chẩn đoán trước reveal, và chạy lại A/B/C/diagnose khớp trong dung sai.

**Bonus (mã nguồn):** `ci_fuse` (covariance intersection, chọn ω cực tiểu trace(P) trên lưới 101 điểm), `oosm_reprocess` (chèn số đo muộn vào lịch sử, chạy lại từ snapshot, báo `ValueError` khi số đo nằm ngoài cửa sổ) và `cusum` (CUSUM một phía). Cả ba qua `test_bonus_*` trong `tests/test_todos.py`. Bonus không đổi pipeline chấm A–C.

**Dùng AI:** lời giải, script hiệu chỉnh chẩn đoán và bản nháp báo cáo được thực hiện với hỗ trợ của trợ lý AI (Claude Code). Tôi chịu trách nhiệm giải thích lời giải và các số liệu trên.
