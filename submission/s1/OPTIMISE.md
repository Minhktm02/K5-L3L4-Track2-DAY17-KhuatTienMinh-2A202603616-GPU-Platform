# Section 1 · Nhật ký chẩn đoán và tối ưu GPU (`Tesla T4`)

> Nguồn số đo: `results/s1/profile_baseline_summary.json`, `results/s1/bench_*.json`, `results/s1.json`.
> Môi trường: Google Colab Tesla T4 (15,360 MiB, `sm_75`), 2 vCPU, PyTorch `2.14.1+cu130`.

## 1. Bảng tổng hợp kết quả đo qua các tag

| Tag | Train (img/s) | Speed-up Train | Epoch (s) | Loss tail | Infer (img/s) | Speed-up Infer | p50 / p95 (ms) | Cold start (s) | Agreement |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `baseline` | 758.1 | 1.00× | 13.19s | 1.8835 | 1,819.4 | 1.00× | 3.40 / 4.00 | 0.188s | 1.0000 |
| `workers8-nohelp` *(không giúp ích)* | 773.5 | 1.02× | 12.93s | 1.8724 | 1,495.6 | **0.82×** | 4.89 / 9.64 | 0.468s | 1.0000 |
| `batch-size` | 1,634.2 | 2.16× | 6.12s | 2.0600 | 2,652.5 | 1.46× | 23.27 / 31.57 | 0.512s | 1.0000 |
| `gpu-preproc` | 2,183.7 | 2.88× | 4.58s | 1.9021 | 8,363.0 | 4.60× | 27.60 / 29.45 | 0.200s | 0.9975 |
| `amp-fp16-cl` *(export `s1.json`)* | **2,755.4** | **3.63×** | **3.63s** | 2.0987 | **26,207.3** | **14.40×** | 6.79 / **7.28** | **0.315s** | **0.9940** |

*Kiểm tra hợp lệ:* Mọi lượt tối ưu đều `valid = true`, `agreement >= 0.994` (vượt chuẩn `>= 0.98`), và `loss_tail_mean <= 2.0987 <= 1.15 × 1.8835 = 2.1660`.

---

## 2. Chi tiết từng lượt theo chu trình: Nút thắt → Đổi gì → Số trước/sau → Vì sao

### Lượt 0 · `baseline` + `profile` (`results/s1/profile_baseline_summary.json`)
- **Nút thắt quan sát từ profiler:**
  - `waiting for data`: **6.33 ms / step** (~26.6% thời gian mỗi bước chỉ để CPU chạy `PIL.Image.resize(64, 64)` + `ToTensor` + `Normalize` trên 16 ảnh đơn luồng).
  - `move + compute`: **17.48 ms / step** (~73.4%), nhưng batch chỉ có **16 ảnh 64×64** — quá nhỏ so với 2,560 nhân CUDA / 320 Tensor Cores của T4 (GPU bị thiếu việc và dính overhead launch kernel + đồng bộ `loss.item()` sau mỗi bước).
- **Số đo baseline:** Train `758.1 img/s` (13.19s/epoch), Infer `1,819.4 img/s` (`p95 = 4.00 ms`, `cold = 0.188s`).

### Lượt 1 · `workers8-nohelp` *(Thay đổi KHÔNG giúp ích — bắt buộc theo rubric)*
- **Nút thắt giả định:** Thấy `data_wait_ms = 6.33 ms`, thử tăng mạnh `NUM_WORKERS` từ `0` lên `8` với kỳ vọng song song hóa PIL resize trên CPU.
- **Thay đổi:** Chỉ sửa `NUM_WORKERS = 8` trong `lab/s1/pipeline.py`, giữ nguyên mọi thứ khác.
- **Số trước → sau:**
  - Train: `758.1 → 773.5 img/s` (**1.02×**, hầu như không đổi).
  - Infer: `1,819.4 → 1,495.6 img/s` (**0.82× — chậm hơn baseline 18%**!), `p95` tăng từ `4.00 ms → 9.64 ms`, `cold` tăng `0.188s → 0.468s`.
- **Vì sao không giúp ích?** Máy Colab chỉ có **2 vCPU** (`cpu_count: 2` trong `results/env.json`). Khởi tạo 8 worker process gây tranh chấp CPU (oversubscription), context-switch dày đặc, tăng chi phí khởi động pool (kéo `cold` lên 0.468s) và tốn overhead IPC/pickle copy 16 ảnh mỗi batch — hoàn toàn phản tác dụng so với số lõi CPU thực tế.

### Lượt 2 · `batch-size`
- **Nút thắt:** Batch 16 không bão hòa được SM trên Tesla T4; mỗi epoch phải chạy tới 625 bước nhỏ với overhead launch kernel lớn; `NUM_WORKERS=8` thừa so với 2 vCPU.
- **Thay đổi:** Đặt lại `NUM_WORKERS = 2` (khớp 2 vCPU), bật `pin_memory=True`, tăng `BATCH_SIZE = 64` (kèm `lr = 0.1` để giữ hội tụ SGD không xấu đi), tăng `INFER_BATCH = 256`, dùng `non_blocking=True` và `opt.zero_grad(set_to_none=True)`.
- **Số trước → sau:**
  - Train: `758.1 → 1,634.2 img/s` (**2.16×**, epoch giảm `13.19s → 6.12s`).
  - Infer: `1,819.4 → 2,652.5 img/s` (**1.46×**), nhưng `p95` tăng từ `4.00 ms → 31.57 ms` vì mỗi batch xử lý 256 ảnh thay vì 16 ảnh (đánh đổi throughput vs latency).
- **Vì sao hiệu quả:** Giảm 4× số lần launch kernel khi train và 16× khi infer, tăng mức chiếm dụng SM trên T4; tuy nhiên lúc này infer mới đạt `2,652 img/s` vì 2 vCPU vẫn bị nghẽn khi resize/normalize 256 ảnh bằng PIL!

### Lượt 3 · `gpu-preproc`
- **Nút thắt:** Ở lượt `batch-size`, throughput infer bị chặn ở `2,652 img/s` do 2 vCPU phải chạy `PIL.Image.resize` + `float32` + truyền tensor `float32` (64×64×3×4B = 48 KB/ảnh) qua PCIe; vòng train vẫn gọi `loss.item()` mỗi bước buộc CPU đồng bộ chờ GPU.
- **Thay đổi:** Lưu thẳng tensor `uint8` (`32×32×3`, chỉ 3 KB/ảnh — **nhỏ hơn 16×** so với `float32` 64×64 sau resize!) trong `ParcelImages`, đặt `NUM_WORKERS = 0` (tránh IPC vì không còn việc CPU nặng), chuyển `F.interpolate(..., size=(64, 64), mode="bilinear")` + `/255.0` + `Normalize` lên chạy trực tiếp trên GPU; bỏ `loss.item()` trong vòng lặp train (chỉ gom `loss.detach()` rồi chuyển `.cpu()` 1 lần cuối epoch).
- **Số trước → sau:**
  - Train: `1,634.2 → 2,183.7 img/s` (**2.88×** so với baseline).
  - Infer: `2,652.5 → 8,363.0 img/s` (**4.60×** so với baseline, tăng 3.15× chỉ nhờ bỏ nút thắt CPU/PCIe!), `cold` giảm từ `0.512s → 0.200s` (không còn spawn DataLoader workers). Agreement: `0.9975`.
- **Vì sao hiệu quả:** Loại bỏ hoàn toàn nút thắt PIL CPU trên máy 2 vCPU và giảm băng thông PCIe 16×; GPU thực hiện bilinear resize song song cho cả batch 256 ảnh trong chưa đầy 1 ms.

### Lượt 4 · `amp-fp16-cl` *(Tag tốt nhất — export `results/s1.json`)*
- **Nút thắt:** Sau khi gỡ hết nghẽn dữ liệu và truyền tải, GPU trở thành compute/memory-bandwidth bound ở FP32 (`p95 = 29.45 ms` cho batch 256) và chưa dùng FP16 Tensor Cores của Tesla T4 (`sm_75`).
- **Thay đổi:** Bật `torch.backends.cudnn.benchmark = True`, dùng `memory_format=torch.channels_last` (NHWC), thêm `torch.amp.autocast("cuda", dtype=torch.float16)` + `torch.amp.GradScaler("cuda")` cho train, và chạy `model.half()` + `channels_last` cho inference.
- **Số trước → sau:**
  - Train: `2,183.7 → 2,755.4 img/s` (**3.63×** so với baseline, vượt ngưỡng `1.8×`), `epoch = 3.63s`, `loss_tail = 2.0987`.
  - Infer: `8,363.0 → 26,207.3 img/s` (**14.40×** so với baseline, vượt xa ngưỡng `3.0×`), `p95` giảm mạnh từ `29.45 ms → 7.28 ms` (**nhanh hơn 4× về độ trễ batch!**), `cold_start = 0.315s`, `agreement = 0.9940`.
- **Vì sao hiệu quả:** Tensor Cores trên Tesla T4 có thông lượng FP16 cao hơn FP32 gấp ~8× (65 TFLOPS vs 8.1 TFLOPS) và băng thông bộ nhớ giảm một nửa; layout `channels_last` giúp cuDNN chọn kernel Tensor Core NHWC tối ưu mà không cần chuyển đổi layout ngầm.

---

## 3. Số liệu chuyển tiếp sang Phần ② và ③
- `X_gpu_img_s`: **26,207.28 img/s** (tại `batch = 256`, `p95 = 7.28 ms`).
- `T_cold_s`: **0.315 s** (chỉ gồm load weights + `prepare_for_inference` + batch đầu tiên; không dùng `torch.compile` nên cold start rất thấp, chỉ 0.32s — đánh đổi với việc container/model image thật trên Kubernetes vẫn có cold start tầng hạ tầng riêng mà S3 sẽ tách bạch rõ).
