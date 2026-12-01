# Section 3 · Thiết kế Scale 100×: LogiX-VN Parcel Vision Sorting Platform

> Số liệu định lượng dẫn trực tiếp từ `results/s1.json` (Tesla T4, `amp-fp16-cl`) và `results/s2.json` (matrix, Amdahl scaling, shard, autoscaler).

---

## 1. Ứng dụng và Tải (Giả định có nguồn)

- **Người dùng & Luồng xử lý:** Hệ thống camera băng chuyền tại **5 trung tâm phân loại quốc gia** (HCM, HN, DN, CT, HP) của LogiX-VN. Mỗi kiện hàng đi qua camera chụp ảnh `32×32` `uint8` (3 KB) → gửi qua `api-gateway` (IO-bound) → đẩy vào hàng đợi Redis/NATS phân mảnh theo `parcel_id` → tầng `gpu-classifier` gom micro-batch (tối đa 64 ảnh hoặc chờ tối đa 10 ms) chạy ResNet-18 FP16 phân loại 10 nhóm tuyến → 75% kiện tự tin cao (≥ 0.90) trả thẳng mã máng trượt; **25% kiện đặc biệt / tự tin thấp** đi qua tầng `routing-postproc` (Python CPU-bound) để tính tuyến dự phòng.
- **Tải mục tiêu 100×:**
  - Hệ thống pilot 1× trên 1 làn băng chuyền xử lý **40 kiện/giây** giờ cao điểm.
  - Scale **100×** = 100 làn băng chuyền → **$\lambda_{\text{peak}} = 4{,}000\text{ req/s}$**.
  - Hệ số đỉnh/trung bình: **`peak_to_avg = 4.0`** ($\lambda_{\text{avg}} = 1{,}000\text{ req/s}$, tương đương 86.4 triệu kiện/ngày; cao điểm 18:00–22:00 sau chốt đơn).
  - **SLO p95 = 150 ms:** Cần gạt phân loại nằm cách camera 0.5 m trên băng chuyền tốc độ 3 m/s (quỹ thời gian vật lý ~166 ms). Nếu trễ > 150 ms, kiện trượt qua máng và phải hoàn lưu.
- **Kịch bản dự phòng khi giả định sai:** Nếu cao điểm flash-sale tăng gấp 3× ($\lambda = 12{,}000\text{ req/s}$), `maxReplicas` của tầng GPU cho phép scale lên 6–8 T4, kèm cơ chế fast-bypass cho kiện lỗi/trễ để không tắc băng chuyền.

---

## 2. Phân tích Nút thắt (Dẫn chứng từ S1 & S2)

| Tầng | Loại nút thắt | Bằng chứng từ S1 / S2 |
|---|---|---|
| `api-gateway` | **IO-bound** | **S2 Matrix (W3):** `async` đạt **7.53×** (0.90s vs 6.78s tuần tự) với 8 worker, vượt `processes` (5.02×). Do đó tầng gateway dùng async event loop (FastAPI/Uvicorn), không dùng multiprocess nặng. |
| `gpu-classifier` | **GPU-bound** | **S1 (`results/s1.json`):** Khi gỡ PIL CPU và chuyển `uint8` + `FP16 channels_last` lên Tesla T4, thông lượng đạt **`X_gpu = 26,207.28 img/s`** (`p95 = 7.28 ms` ở batch 256, tăng **14.40×** so với baseline; `T_cold = 0.315s`). Nếu giữ tiền xử lý CPU (như `batch-size`), 2 vCPU bị nghẽn ở 2,652 img/s. |
| `routing-postproc` | **CPU-bound (Python thuần)** | **S2 Scaling (W1):** Đường scaling Amdahl cho phần tuần tự **`s ≈ 0.2025`** (`S(4) = 2.96×`, hiệu suất `74%`; nhưng `S(8) = 3.07×`, hiệu suất tụt còn `38%`). Do đó mỗi pod chỉ chạy **4 worker process** thay vì nhồi 8–16 process vào 1 pod lớn, rồi scale ngang bằng nhiều pod. |
| Message Queue | **Data skew** | **S2 Shard (`results/s2/shard.json`):** Chia theo mã kho (`HCM` 45%, `HN` 25%) gây lệch tải nặng; đổi sang `blake2b(parcel_id)` giảm imbalance xuống **1.03×** (0 mất, 0 trùng). |

---

## 3. Sizing (Công thức, Little's Law, Headroom)

Áp dụng $N_{\text{peak}} = \lceil \lambda \cdot \text{share} / (X \cdot \rho) \rceil$ với $\rho = 0.70$, định luật Little $L = \lambda_{\text{tier}} \cdot W$, và headroom khi khởi động lạnh $\lambda \cdot T_{\text{cold}}$:

| Tầng | $\lambda_{\text{tier}}$ (rps) | $X$ / replica (rps) | $\rho$ | `replicas_peak` | `replicas_min` | $W$ (s) | In-flight $L = \lambda W$ | $T_{\text{cold}}$ (s) | Headroom $\lambda \cdot T_{\text{cold}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `api-gateway` | 4,000 | 1,000 | 0.70 | **6** (`⌈5.71⌉`) | 2 | 0.015 | **60.0** | 5.0 | 20,000 req |
| `gpu-classifier` | 4,000 | 2,000* | 0.70 | **3** (`⌈2.86⌉`) | 1 | 0.025 | **100.0** | 15.0** | 60,000 req (1,260 req ở tầng model 0.315s) |
| `routing-postproc` | 1,000 (25%) | 250 | 0.70 | **6** (`⌈5.71⌉`) | 2 | 0.030 | **30.0** | 8.0 | 8,000 req |

*\*Giải thích hệ số an toàn cho $X_{\text{gpu}} = 2{,}000\text{ rps}$:* Mặc dù S1 đo được `26,207 img/s` offline ở batch 256, trong production có dynamic micro-batching nhỏ hơn (batch 32–64 để giữ tổng độ trễ $W = 25\text{ ms} \ll 150\text{ ms}$), RPC framing và jitter mạng. Chọn mức bảo thủ 2,000 rps/T4 (~7.6% đỉnh offline) đảm bảo p95 ổn định và đủ biên hấp thụ burst trong lúc pod mới đang khởi động.
*\*\*Giải thích $T_{\text{cold}}$:* Tầng model load + warmup đo ở S1 là **`0.315s`**, nhưng trên Kubernetes pod GPU mới còn mất ~14.7s kéo image/khởi tạo container & CUDA context → tổng $T_{\text{cold}} \approx 15\text{s}$. Vì 15s × 4,000 rps = 60,000 kiện (không thể đợi scale từ 0), ta giữ `replicas_min = 1` (và pre-warm theo lịch lúc 17:50 trước cao điểm 18:00).

Tổng độ trễ đường găng (worst-case qua cả 3 tầng): $15 + 25 + 30 = 70\text{ ms}$ (còn dư 80 ms biên an toàn so với SLO 150 ms).

---

## 4. Kiến trúc và Tín hiệu Scale

```mermaid
flowchart LR
  CAM["100 Camera Băng Chuyền<br/>(peak 4,000 req/s · uint8 32×32)"] --> GW["api-gateway (Deployment · Async)<br/>2–6 pods · scale: concurrency"]
  GW --> Q1["Queue: parcel-frames<br/>(sharded by blake2b(parcel_id))"]
  Q1 --> GPU["gpu-classifier (InferenceService · T4 FP16)<br/>1–3 pods (max 6) · scale: queue_depth (KEDA)"]
  GPU -->|"75% tự tin ≥ 0.90"| CHUTE["Bộ điều khiển máng trượt<br/>(p95 ~40ms)"]
  GPU -->|"25% ngoại lệ / < 0.90"| Q2["Queue: parcel-exceptions"]
  Q2 --> CPU["routing-postproc (Deployment · 4 proc/pod)<br/>2–6 pods · scale: queue_depth (KEDA)"]
  CPU --> CHUTE
```

- **Tại sao KHÔNG scale tầng GPU/IO theo CPU?** Thực nghiệm S2 (`results/s2.json`) chứng minh trên tác vụ IO/GPU-bound, CPU pod chỉ quanh ~15% ngay cả khi hàng đợi phình tới 1,100 tác vụ — dẫn đến `policy_cpu` không scale lần nào (`p95 wait = 132.0s`, vi phạm SLO 93.5%, `cost = 22,341.8`). Ngược lại, scale theo **`queue_depth`** (`policy_queue`) giảm `p95 wait` xuống **1.0s** (0% vi phạm SLO, `cost = 415.0`, rẻ hơn 53.8×). Do đó `gpu-classifier` và `routing-postproc` đều dùng **KEDA `ScaledObject` theo `queue_depth`** kèm cửa sổ ổn định scale-down (`stabilizationWindowSeconds: 45`).

---

## 5. Lựa chọn GPU, Chia sẻ và Quota (Kueue)

- **Loại & số lượng GPU:** **NVIDIA Tesla T4 (16 GB GDDR6, `sm_75`, FP16 Tensor Cores)**, `1 GPU / replica`, `1–3 GPU` (burst tối đa 6 GPU). T4 có tỷ lệ giá/hiệu năng FP16 tốt nhất cho model vision nhỏ như ResNet-18 (~45 MB weights).
- **Chế độ chia sẻ: `dedicated` (1 GPU nguyên cho mỗi pod serving).**
  - Không chọn **MIG** vì T4 (`sm_75`) không hỗ trợ phần cứng MIG (chỉ có từ Ampere A100/A30/H100 trở lên).
  - Không chọn **time-slicing / MPS** cho production vì time-slicing không cô lập độ trễ p95 (context-switch giữa các pod dễ đẩy p95 vượt SLO 150 ms) và 1 pod T4 đã phục vụ tới 2,000 rps.
- **Đa nhóm & Quota (Kueue):** Cụm GPU dùng chung giữa đội *Serving Production* (ưu tiên cao) và đội *Offline Retraining* (batch job train ResNet-18 cuối ngày). Cấu hình **Kueue `ClusterQueue` + `LocalQueue`**: cấp `nominalQuota: 4` T4 cho `prod-serving` (ưu tiên `preempt` job train khi có flash-sale) và `nominalQuota: 2` T4 cho `offline-train` (cho phép `borrowing` tối đa +2 T4 nhàn rỗi vào ban đêm khi serving chỉ dùng 1 T4).

---

## 6. Manifests Kubernetes (`submission/s3/manifests/`)

1. [01-gateway-deployment.yaml](manifests/01-gateway-deployment.yaml): `Deployment` + `Service` cho tầng `api-gateway` (async IO, `readinessProbe`, giới hạn CPU/RAM).
2. [02-gpu-inference-deployment.yaml](manifests/02-gpu-inference-deployment.yaml): `Deployment` + `Service` cho tầng `gpu-classifier` yêu cầu đúng số nguyên `nvidia.com/gpu: 1`, có `readinessProbe` `/ready` chỉ trả `200 OK` sau khi đã load xong weights FP16 và chạy xong 1 batch warmup.
3. [03-keda-scaledobject-kueue.yaml](manifests/03-keda-scaledobject-kueue.yaml): `ScaledObject` (KEDA scale theo `queue_depth` cho `gpu-classifier` với `stabilizationWindowSeconds: 45`) và `ClusterQueue` / `LocalQueue` (Kueue quản lý quota T4 giữa `prod-serving` và `offline-train`).

---

## 7. Khi hệ thống hỏng (4 tình huống đặc thù)

1. **Bão đơn hàng (3× peak trong 5 phút) làm tràn hàng đợi GPU vượt SLO 150 ms:**
   - *Phát hiện:* Cảnh báo Prometheus `redis_queue_wait_p95_ms > 80ms` hoặc `queue_depth > 2,000` liên tục 10s.
   - *Phản ứng:* KEDA mở rộng `gpu-classifier` tới `maxReplicas = 6`; `api-gateway` bật chế độ fast-bypass đẩy khung hình quá hạn sang máng thủ công để băng chuyền không bị kẹt.
2. **Bụi che ống kính / sụt ánh sáng làm tỷ lệ tự tin thấp (< 0.90) vọt từ 25% lên 80%, đánh sập `routing-postproc`:**
   - *Phát hiện:* Metric `low_confidence_ratio > 0.40` trong 2 phút và `routing_postproc_queue_depth > 500`.
   - *Phản ứng:* Scale `routing-postproc` lên 16 pod, giới hạn timeout 40 ms với máng mặc định và tự động gửi ticket bảo trì vệ sinh camera đúng mã làn bị suy giảm.
3. **Lỗi trọng số FP16 (NaN logits) hoặc CUDA OOM khi nâng cấp model canary trên T4:**
   - *Phát hiện:* `readinessProbe` `/ready` (chạy kiểm thử 1 ảnh `uint8` giả và kiểm tra `torch.isfinite(logits)`) thất bại, hoặc tỷ lệ khớp shadow fp32 tụt dưới 98%.
   - *Phản ứng:* Kubernetes chặn traffic vào pod lỗi, tự động rollback về revision ổn định trước đó, Kueue lập lịch lại sang node T4 lành.
4. **Lệch tải phân mảnh queue khi chia theo mã kho (`HCM` chiếm 45% lưu lượng):**
   - *Phát hiện:* Độ lệch consumer lag giữa các partition > `1.25×`.
   - *Phản ứng:* Áp dụng khóa chia `blake2b(parcel_id)` (từ kết quả S2 shard: imbalance = `1.03×`) để trải đều mọi kiện trên toàn bộ partition.

---

## 8. Chi phí và Phương án Rẻ hơn

- **Đơn giá GPU:** Tesla T4 on-demand ≈ **\$0.35 / GPU-giờ**.
- **GPU-giờ / ngày:**
  - Mức tối thiểu (`replicas_min = 1`): `1 × 24 = 24 GPU-giờ/ngày` (**\$8.40/ngày**).
  - Mức đỉnh cả ngày (`replicas_peak = 3`): `3 × 24 = 72 GPU-giờ/ngày` (**\$25.20/ngày**).
  - Mức vận hành thực tế (4h cao điểm 3 T4 + 20h bình thường 1.2 T4 ≈ **36 GPU-giờ/ngày** = **\$12.60/ngày** tiền GPU).
- **Chi phí trên mỗi 1,000 request:** Với lưu lượng trung bình 1,000 rps = 86.4 triệu request/ngày (86,400k request), tổng chi phí hạ tầng ~\$43.20/ngày (GPU \$12.60 + CPU gateway/postproc/queue \$30.60) → **`$0.0005 / 1,000 request`** (\$0.50 cho mỗi 1 triệu kiện hàng).
- **So sánh phương án rẻ hơn & Điểm hòa vốn:**
  - *Phương án B (Rẻ hơn ~40% tiền GPU):* Dùng **Spot/Preemptible T4** (\$0.12/GPU-giờ) cho 2 replica tăng cường khi cao điểm (giữ 1 replica On-Demand cố định làm nền), kết hợp **ONNX Runtime + INT8 quantization** (tăng gấp ~1.8× thông lượng trên cùng T4).
  - *Cái giá phải trả:* Spot T4 có nguy cơ bị thu hồi với cảnh báo 30 giây (phải chịu thêm `T_cold = 15s` khi khởi động pod thay thế và cần dự phòng fallback sang On-Demand); INT8 cần tập calibration định kỳ và có thể giảm nhẹ độ chính xác (~0.3–0.8% agreement) so với FP16.
  - *Điểm hòa vốn:* Phương án Spot + INT8 có lợi khi lưu lượng vượt ~25 triệu kiện/ngày (khi chi phí GPU vượt quá công sức vận hành pipeline calibration + quản lý preemption).
