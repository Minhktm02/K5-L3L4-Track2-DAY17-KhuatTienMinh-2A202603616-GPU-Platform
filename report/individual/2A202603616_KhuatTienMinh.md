# Báo cáo cá nhân · Lab 17 (GPU Platform)

## 1. Thông tin học viên

- **Họ và tên:** Khuất Tiến Minh
- **MSSV:** `2A202603616` (`submission/student.txt`)
- **Lớp:** K5 · L3/L4 · Track 2
- **Link repo bài nộp:** `https://github.com/Minhktm02/K5-L3L4-Track2-DAY17-KhuatTienMinh-2A202603616-GPU-Platform`
- **Môi trường S1 (GPU):** Google Colab — NVIDIA Tesla T4 (`sm_75`, 15,360 MiB VRAM), Driver `580.82.07`, CUDA `13.0`, cuDNN `92800`, PyTorch `2.14.1+cu130`, Python `3.13.16`, 2 vCPU ([env.json](../../results/env.json)).
- **Môi trường S2 (Laptop):** Windows 10 (AMD64), Python `3.14.10`, 8 logical CPUs (4 physical cores) ([local.json](../../results/local.json)).
- **Nguồn S1:** 100% số đo thật trên GPU Tesla T4 (`valid: true`, không dùng fixture dự phòng).

---

## 2. Tóm tắt cách làm

Bài lab đi theo chuỗi dữ liệu khép kín từ 1 GPU → 1 cụm worker CPU → thiết kế scale 100×:
1. **CP1 (Chuẩn bị):** Khai báo `submission/student.txt` (`2A202603616`), kiểm tra môi trường laptop (`local.json`, commit `db91e5e`) và GPU Colab (`env.json`, commit `8119956`).
2. **CP2 / S1 (Một GPU):** Đo `baseline` + `profile` trên Tesla T4 để xác định nút thắt PIL resize trên CPU (6.33 ms/step) và batch nhỏ (16); thực hiện 4 lượt thay đổi đơn lẻ gồm 1 lượt không giúp ích (`workers8-nohelp`, infer tụt còn 0.82×) và 3 lượt tối ưu (`batch-size`, `gpu-preproc`, `amp-fp16-cl`), đạt **14.40× infer** (`26,207.3 img/s`, `p95 = 7.28 ms`, `T_cold = 0.315s`) và **3.63× train** (`2,755.4 img/s`).
3. **CP3–CP4 / S2 (Cụm worker trên laptop):** Lưu và commit dự đoán (`f3f7d8a`) trước khi đo matrix 12/12 ô; sửa `demo_spawn.py`, `executors.py`, `shard.py` (`blake2b(parcel_id)` đạt imbalance `1.03×`), viết `policy_queue` trong `policy.py`; chạy lại autoscale theo `T_cold = 0.315s` thật từ S1 (`daf16b9`), giảm p95 wait từ `132.0s → 1.0s` (0% vi phạm SLO) và chi phí `22,341.8 → 415.0` (rẻ hơn 53.8×).
4. **CP5 / S3 (Thiết kế 100×):** Thiết kế hệ thống phân loại ảnh kiện hàng LogiX-VN 3 tầng (`api-gateway`, `gpu-classifier`, `routing-postproc`) phục vụ `4,000 req/s` peak (`SLO p95 = 150 ms`), dẫn trực tiếp số đo S1/S2 và viết 3 manifest Kubernetes/KEDA/Kueue đạt **22/22 kiểm tra nhất quán**.

---

## 3. Kết quả và bằng chứng

### S1 — Một GPU (CP1–CP2)
- Phân tích stack & tối ưu: [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md).
- Kết quả xuất cho S2/S3: [s1.json](../../results/s1.json) (`X_gpu_img_s = 26,207.28`, `p95 = 7.28 ms`, `T_cold_s = 0.315s`, `valid = true`).
- Raw benchmark & profile:
  - `baseline` (commit `8119956`): [bench_baseline.json](../../results/s1/bench_baseline.json), [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json) — Train `758.1 img/s`, Infer `1,819.4 img/s`.
  - `workers8-nohelp` (commit `58580a2`): [bench_workers8-nohelp.json](../../results/s1/bench_workers8-nohelp.json) — Infer `1,495.6 img/s` (**0.82×**, thay đổi không giúp ích do tranh chấp 8 worker trên 2 vCPU).
  - `batch-size` (commit `b695d4d`): [bench_batch-size.json](../../results/s1/bench_batch-size.json) — Train `1,634.2 img/s` (2.16×), Infer `2,652.5 img/s` (1.46×).
  - `gpu-preproc` (commit `4e965d5`): [bench_gpu-preproc.json](../../results/s1/bench_gpu-preproc.json) — Train `2,183.7 img/s` (2.88×), Infer `8,363.0 img/s` (4.60×), agreement `0.9975`.
  - `amp-fp16-cl` (commit `8df9507`, tag export): [bench_amp-fp16-cl.json](../../results/s1/bench_amp-fp16-cl.json) — Train `2,755.4 img/s` (**3.63×**), Infer `26,207.3 img/s` (**14.40×**), agreement `0.9940`.

### S2 — Cụm worker (CP3–CP4)
- Dự đoán ban đầu (commit `f3f7d8a`, trước khi đo matrix): [predictions.yaml](../../submission/s2/predictions.yaml).
- Phân tích kết quả: [FINDINGS.md](../../submission/s2/FINDINGS.md) và tổng hợp [s2.json](../../results/s2.json).
- Bằng chứng chi tiết:
  - Matrix 12/12 ô (`n=8`): [matrix.json](../../results/s2/matrix.json) (W3 async `7.53×`, W2 threads `3.49×`, W1 processes `1.90×`).
  - Đường scaling W1 (`n=1,2,4,8`): [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (`s ≈ 0.2025`, hiệu suất tụt từ 74% ở `n=4` xuống 38% ở `n=8`).
  - Chia dữ liệu 6,000 kiện trên 4 process: [shard.json](../../results/s2/shard.json) (`6000/6000` đúng 1 lần, 0 trùng, 0 mất, `imbalance = 1.03×`).
  - So sánh autoscaler (`seed 1063`, `T_cold = 0.315s`): [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (`p95 = 132.0s`, `cost = 22,341.8`) vs [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (`p95 = 1.0s`, `cost = 415.0`). Trên 6 seed công khai (`T_cold = 10s/40s`), `policy_queue` đạt `0.59×–0.88×` chi phí tham chiếu.

### S3 — Thiết kế Scale 100× (CP5)
- Ứng dụng: **LogiX-VN Parcel Vision Sorting Platform (100×)** — 100 làn băng chuyền, `4,000 req/s` peak, `SLO p95 = 150 ms`.
- Thiết kế định lượng & trả lời đủ 8 câu hỏi: [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md).
- Manifests Kubernetes:
  1. [01-gateway-deployment.yaml](../../submission/s3/manifests/01-gateway-deployment.yaml) (`api-gateway` async Deployment + Service)
  2. [02-gpu-inference-deployment.yaml](../../submission/s3/manifests/02-gpu-inference-deployment.yaml) (`gpu-classifier` T4 FP16 Deployment, `nvidia.com/gpu: 1`, `readinessProbe /ready`)
  3. [03-keda-scaledobject-kueue.yaml](../../submission/s3/manifests/03-keda-scaledobject-kueue.yaml) (KEDA `ScaledObject` theo `queue_depth` + Kueue `ClusterQueue`/`LocalQueue`)

---

## 4. Quyết định kỹ thuật & Con số bảo vệ vấn đáp

- **Quyết định 1 (S1, commit `4e965d5` & `8df9507`):** Chuyển tiền xử lý `uint8` resize/normalize lên GPU trước khi bật FP16 + `channels_last`. Nếu không gỡ nút thắt PIL CPU trước, Tensor Cores sẽ bị đói dữ liệu (như lượt `batch-size` bị kẹt ở 2,652 img/s).
- **Quyết định 2 (S2, commit `6e8fb9b`):** Thiết kế `policy_queue` ước lượng tốc độ đến từ `obs.running + max(0, delta_waiting)/DECIDE_EVERY` + xả hàng đợi + cửa sổ ổn định scale-down tỷ lệ `cold_s`, thay vì dùng CPU (luôn ~15% trên IO-bound).
- **Con số bảo vệ trong vấn đáp 2 phút:** **`X_gpu = 26,207.3 img/s` (`p95 = 7.28 ms` ở `batch = 256`)** trong `results/s1/bench_amp-fp16-cl.json`.
  - *Nguồn & đơn vị:* Đo bằng `lab/s1/bench.py` (`run_infer`, pass 2, đồng bộ `torch.cuda.synchronize()` trước và sau mỗi batch trên 2,000 ảnh test CIFAR-10k), đơn vị ảnh/giây (`img/s`) và mili-giây/batch (`ms`).
  - *Khi thay đổi đầu vào:* Nếu giảm `INFER_BATCH` từ 256 xuống 32–64 (như cấu hình dynamic batching ở S3), `p95` giảm xuống ~2–4 ms nhưng throughput giảm do ít bão hòa Tensor Cores hơn; nếu tăng độ phân giải ảnh từ `64×64` lên `224×224` (diện tích tăng 12.25×), FLOPs convolution tăng ~12× nên `X_gpu` giảm gần tuyến tính (~2,100 img/s) và đòi hỏi tăng số replica T4 tương ứng.

---

## 5. Khó khăn và cách xử lý

1. **Laptop không có GPU CUDA hiện đại (`Quadro K2100M`):** Chuyển phần S1 sang chạy trên Google Colab T4 GPU miễn phí và đồng bộ toàn bộ `results/env.json`, `results/s1.json`, `results/s1/bench_*.json`, `profile_baseline_summary.json` cùng từng phiên bản `lab/s1/pipeline.py` về repo local.
2. **Server gốc `cs.toronto.edu` tải CIFAR-10 quá chậm (~65 KB/s trên Colab):** Tải trước đúng file `cifar-10-python.tar.gz` (170.5 MB) từ mirror Google Cloud Storage (`storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz`) vào `data/raw/` trong ~2 giây, sau đó chạy nguyên lệnh `python run.py s1 data` (không sửa file `FROZEN`).
3. **Repo bài nộp là Private nên Colab không `git clone` trực tiếp:** Đóng gói mã nguồn thành zip nhẹ (33.6 KB) để tải lên Colab chạy đo, sau đó xóa toàn bộ file zip tạm trước khi nộp.

---

## 6. Tự đánh giá

- **Tiến độ (`python run.py status`):** `14/14` mục hoàn thành (CP1–CP5).
- **Kiểm tra nhất quán S3 (`python run.py s3 check`):** `22/22` kiểm tra đạt.
- **Điểm script ước tính (`python run.py grade`):** **`67/67` điểm script** (`S1: 25/25`, `S2: 30/30`, `S3: 12/12`), **0 cảnh báo thay đổi file `FROZEN`**. (Lưu ý: 33 điểm phần J do TA chấm cùng vấn đáp 2 phút chưa tính trong ước tính này; các ngưỡng GPU S1 đang ở trạng thái chưa hiệu chuẩn chính thức theo `RUBRIC.md`).
- **Sử dụng công cụ AI:** Có sử dụng trợ lý AI để hỗ trợ tra cứu lỗi môi trường Colab, gợi ý cấu trúc tối ưu PyTorch/K8s và rà soát kiểm tra tự động; toàn bộ số đo GPU S1, kết quả đo CPU S2 và kiểm tra `s3 check` / `grade` đều được chạy thực tế và kiểm chứng trên dữ liệu thật.

---

## 7. Tài liệu tham khảo

- Tài liệu đề bài và hướng dẫn nội bộ trong repo: `docs/setup.md`, `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`, `RUBRIC.md`, `RULES.md`.
- PyTorch AMP & Channels Last Documentation: https://pytorch.org/docs/stable/amp.html
- KEDA Redis Scaler & Kueue Documentation: https://keda.sh/docs/scalers/redis-lists/ và https://kueue.sigs.k8s.io/docs/
