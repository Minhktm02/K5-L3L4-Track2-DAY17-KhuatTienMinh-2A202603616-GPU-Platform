# Section 2 · Findings (`n_workers = 8`)

> Dự đoán ban đầu được lưu và commit tại `f3f7d8a` (`submission/s2/predictions.yaml`) trước khi đo matrix. Môi trường laptop: Windows 10, AMD64, Python 3.14.10, 8 logical CPUs (4 physical cores).

## 1. Dự đoán vs Số đo thực tế (`results/s2/matrix.json`)

| Workload | Mode | Dự đoán | Đo thực tế (Speed-up) | Thời gian (s) | Chênh lệch & Giải thích |
|---|---|---:|---:|---:|---|
| **W1** (Python thuần) | sequential | 1.00× | **1.00×** | 3.86s | Baseline |
| **W1** (Python thuần) | threads | 0.90× | **0.95×** | 4.06s | Khớp: GIL chặn thực thi song song bytecode Python, context-switch làm chậm hơn tuần tự 5%. |
| **W1** (Python thuần) | processes | 4.50× | **1.90×** | 2.04s | **Đoán cao hơn thực tế:** Trên Windows (`spawn`), khởi tạo 8 process mới (import lại interpreter + module + pickle) tốn chi phí cố định đáng kể so với tổng thời gian chạy ngắn (~3.86s), đồng thời CPU chỉ có 4 core vật lý nên 8 process gây tranh chấp tài nguyên. |
| **W1** (Python thuần) | async | 1.00× | **0.96×** | 4.04s | Khớp: Event loop đơn luồng không song song hóa được CPU-bound Python. |
| **W2** (`sha256` C-lib) | sequential | 1.00× | **1.00×** | 7.56s | Baseline |
| **W2** (`sha256` C-lib) | threads | 4.00× | **3.49×** | 2.16s | Khá sát: Thư viện C `hashlib` nhả GIL nên chạy song song trên ~4 core vật lý, gần chạm giới hạn phần cứng (3.49×). |
| **W2** (`sha256` C-lib) | processes | 4.00× | **2.94×** | 2.57s | **Đoán cao hơn thực tế:** Cùng bị chặn bởi 4 core vật lý như threads, nhưng chịu thêm chi phí khởi tạo `spawn` và tuần tự hóa IPC (~0.41s chậm hơn threads). |
| **W2** (`sha256` C-lib) | async | 1.00× | **1.11×** | 6.80s | Gần 1× (dao động nhẹ do nhiễu nền OS); tác vụ C đồng bộ vẫn chặn event loop. |
| **W3** (IO 60ms) | sequential | 1.00× | **1.00×** | 6.78s | Baseline |
| **W3** (IO 60ms) | threads | 7.50× | **7.27×** | 0.93s | Khớp: Threads nhả GIL khi chờ socket IO, 8 luồng chồng lấp độ trễ rất tốt. |
| **W3** (IO 60ms) | processes | 6.00× | **5.02×** | 1.35s | **Đoán hơi cao:** Với 96 request × 60ms / 8 ≈ 0.72s thời gian IO lý tưởng, chi phí khởi động 8 `spawn` process trên Windows chiếm gần ~0.45s (tương đương 1/3 tổng thời gian), kéo speed-up xuống 5.02×. |
| **W3** (IO 60ms) | async | 7.80× | **7.53×** | 0.90s | Khớp: `asyncio.Semaphore(8)` chồng lấp IO với overhead thấp nhất, đạt 0.90s (nhanh nhất trong cả 4 mode). |

**Các lỗi starter đã sửa ở bậc 2–5:**
- `lab/s2/demo_spawn.py`: Đặt `mp.set_start_method("spawn", force=True)` và `ProcessPoolExecutor` vào trong `if __name__ == "__main__":` để tránh tiến trình con import lại module gây đệ quy vô hạn dưới `spawn`.
- `lab/s2/executors.py`: Thay `lambda` không thể pickle trong `run_processes` bằng hàm top-level `_apply(fn, task)` cùng `itertools.repeat(fn)`; cài đặt `run_async` dùng `asyncio.Semaphore(n)` + `asyncio.gather` để giới hạn concurrency ở mức `n` và giữ đúng thứ tự kết quả.
- `lab/s2/shard.py`: Khắc phục 2 lỗi: (1) `shard_key` cũ chỉ lấy mã kho (`HCM` chiếm 45%, `HN` chiếm 25%) gây lệch tải nặng -> đổi sang dùng toàn bộ `parcel_id` duy nhất; (2) `hash(key)` bị random salt khác nhau giữa các process (`PYTHONHASHSEED`) gây trùng/mất kiện -> đổi sang `hashlib.blake2b` xác định (deterministic). Kết quả `results/s2/shard.json`: **6000/6000 kiện xử lý đúng 1 lần, 0 trùng, 0 mất, imbalance = 1.03× (≤ 1.25)**.

## 2. Đường Scaling W1 và Định luật Amdahl (`results/s2/scale_w1_processes.json`)

| Số process `n` | Thời gian (s) | Speed-up đo `S(n)` | Hiệu suất `S(n)/n` | Amdahl fit (`s = 0.2025`) |
|---:|---:|---:|---:|---:|
| 1 | 4.84s | 1.00× | 100% | 1.00× |
| 2 | 2.84s | 1.71× | 85% | 1.66× |
| 4 | 1.63s | 2.96× | 74% | 2.49× |
| 8 | 1.58s | 3.07× | 38% | 3.31× |

Khớp bình phương tối thiểu công thức Amdahl $S(n) = \frac{1}{s + (1 - s)/n}$ cho giá trị phần tuần tự:
- **`s ≈ 0.2025` (~20.3% tổng thời gian không song song hóa được)**, tương ứng giới hạn trần lý thuyết $S_{\max} = 1/s \approx 4.94\times$.
- Trên thực tế từ `n = 4` lên `n = 8`, speed-up gần như đi ngang (`2.96× -> 3.07×`, hiệu suất rớt mạnh từ `74%` xuống `38%`) do 2 nguyên nhân kết hợp: phần tuần tự cố định (khởi tạo `spawn` pool, pickle/unpickle IPC và gom kết quả) cộng với giới hạn 4 core vật lý của laptop (8 process chỉ tận dụng Hyper-Threading và tranh chấp cache/CPU).

## 3. So sánh Autoscaler: Policy CPU (A) vs Policy Queue (B)

Chạy mô phỏng cùng điều kiện trên seed `1063`, `cold_s = 20.0s` (hiện đang dùng `fixtures/s1_example.json` làm fallback; sẽ chạy lại nếu có `results/s1.json` từ GPU thật), 1,698 tác vụ IO-bound:

| Chỉ số | Policy A (`cpu`, kiểu HPA) | Policy B (`queue`, tự thiết kế) | Chênh lệch |
|---|---:|---:|---|
| **p95 wait (s)** | 132.0 s | **11.0 s** | Giảm **12.0×** |
| **Tỷ lệ vi phạm SLO (> 2s)** | 93.5% | **57.8%** | Giảm 35.7 điểm % |
| **Late task-seconds** | 110,634 s | **6,436 s** | Giảm **17.2×** |
| **Worker-seconds** | 215 | 950 | Tăng 4.4× để mua độ trễ thấp |
| **Tổng chi phí (`cost`)** | 22,341.8 | **2,237.2** | Giảm **10.0×** |
| **Số lần scale (`scale_changes`)** | 0 | 8 | CPU không hề scale |

- **Vì sao Policy A (`cpu`) thất bại hoàn toàn?** Tác vụ trong cụm là IO-bound nên ngay cả khi worker bận 100%, CPU chỉ đạt ~15% (`CPU_PER_BUSY = 0.15`), luôn thấp hơn ngưỡng mục tiêu 60% của HPA. Do đó `policy_cpu` giữ nguyên 1 worker suốt quá trình (`scale_changes = 0`), hàng đợi phình tới 1,100 tác vụ và p95 wait lên tới 132s.
- **Cách hoạt động của Policy B (`policy_queue`):**
  1. Ước lượng tốc độ đến hiện tại (`est_arrival_rate = obs.running + max(0, delta_waiting) / DECIDE_EVERY`) kết hợp EMA làm mượt để phản ứng nhanh khi tải tăng nhưng tránh nhiễu.
  2. Cộng thêm tốc độ xả hàng đợi (`obs.waiting / max(2.0, DECIDE_EVERY * 0.6)`) và chia cho `obs.capacity` để ra tổng số worker cần thiết (`ready + starting`). Vì `sim.py` tự tính `want - (ready + starting)`, số worker đang `starting` không bị đếm thiếu hoặc đếm hai lần.
  3. Dùng cửa sổ ổn định scale-down tỷ lệ theo `cold_s` (`cooldown = clamp(1.2 * cold_s, 20s, 45s)`) và không hạ worker khi hàng đợi vẫn còn việc để tránh trồi sụt phải trả lại phí cold start.
- **Kiểm chứng trên 6 kịch bản công khai (`grader/reference_costs.json`, `T_cold` = 10s và 40s):** `policy_queue` đạt tỷ lệ chi phí `0.85×, 0.76×, 0.59×, 0.80×, 0.88×, 0.74×` so với policy tham chiếu (tất cả đều tốt hơn mức chuẩn `≤ 1.25×`, đạt **8/8 điểm**).
