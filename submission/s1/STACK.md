# Section 1 · GPU Software & Hardware Stack

> Nguồn bằng chứng: `results/env.json` (chạy trên Google Colab T4 GPU).

## 1. Chuỗi từ phần cứng đến framework trên máy đo

```mermaid
flowchart TB
  HW["Phần cứng GPU: NVIDIA Tesla T4 (Turing, Compute Capability sm_75, 15,360 MiB GDDR6, FP16 Tensor Cores)"]
  OS["Hệ điều hành & CPU Host: Linux 6.6.159+ (x86_64), 2 vCPU"]
  DRV["NVIDIA Kernel Driver: 580.82.07 (CUDA Driver API)"]
  RT["CUDA Runtime (đi kèm wheel PyTorch): CUDA 13.0 (torch_cuda=13.0)"]
  LIB["Thư viện GPU cấp thấp: cuDNN 9.28.00 (cudnn=92800), cuBLAS"]
  FW["Framework & Python: PyTorch 2.14.1+cu130 trên Python 3.13.16"]
  APP["Ứng dụng: lab/s1/pipeline.py (ResNet-18 train/infer 64×64)"]

  HW --> OS --> DRV --> RT --> LIB --> FW --> APP
```

| Tầng | Giá trị đo được (`results/env.json`) | Vai trò |
|---|---|---|
| Hardware | NVIDIA Tesla T4 (`sm_75`, 15,360 MiB VRAM) | Thực thi kernel song song; hỗ trợ FP16 Tensor Cores (không hỗ trợ native BF16 Tensor Cores). |
| Host OS / CPU | Linux 6.6.159+ (`x86_64`), 2 vCPU | Điều phối tiến trình, đọc dữ liệu RAM và đẩy lệnh launch kernel qua PCIe. |
| GPU Driver | NVIDIA Driver `580.82.07` | Giao tiếp kernel-space với phần cứng GPU và cung cấp CUDA Driver API (`libcuda.so`). |
| CUDA Runtime | CUDA `13.0` (`+cu130`) | Cung cấp CUDA Runtime API (`libcudart`), quản lý stream, memory allocation và kernel launch. |
| Deep Learning Libs | cuDNN `92800` (9.28.0) | Các kernel tối ưu sẵn cho Conv2d, BatchNorm, Tensor Core GEMM/convolution (`channels_last`). |
| Framework | PyTorch `2.14.1+cu130` (Python `3.13.16`) | Autograd, DataLoader, `torch.amp.autocast`, điều phối gọi xuống CUDA/cuDNN. |

## 2. Trả lời 2 câu hỏi kiểm tra tầng stack

### Câu 1: Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?
- **Lỗi gặp phải:** `RuntimeError: The NVIDIA driver on your system is too old (found version ...)` hoặc `cudaErrorInsufficientDriver` (`CUDA driver version is insufficient for CUDA runtime version`), và `torch.cuda.is_available()` có thể trả về `False` (hoặc báo cảnh báo khởi tạo CUDA).
- **Tầng xảy ra lỗi:** Nằm ở **ranh giới giữa CUDA Runtime (user-space trong wheel PyTorch) và NVIDIA Driver (kernel-space trên host)**. CUDA duy trì tương thích ngược (driver mới chạy được runtime cũ hơn), nhưng không tương thích xuôi (driver cũ không có các entry point / ABI mà CUDA runtime mới yêu cầu).

### Câu 2: Một image chỉ build cho `sm_90` (Hopper, ví dụ H100) chạy trên GPU của mình (`Tesla T4`, `sm_75`) sẽ ra sao?
- **Hiện tượng:** Khi chạy kernel CUDA đầu tiên, PyTorch sẽ báo lỗi `RuntimeError: CUDA error: no kernel image is available for execution on the device` (mã lỗi `cudaErrorNoKernelImageForDevice`), kèm cảnh báo tương thích kiến trúc (`Tesla T4 with CUDA capability sm_75 is not compatible with the current PyTorch installation`).
- **Nguyên nhân:** Binary máy (SASS) biên dịch riêng cho kiến trúc Hopper `sm_90` dùng tập lệnh và tính năng phần cứng (như TMA, FP8 Tensor Core thế hệ 4) không tồn tại trên kiến trúc Turing `sm_75`. Nếu image không nhúng kèm mã trung gian PTX tương thích ngược hoặc cubin cho `sm_75`, driver không thể JIT-compile xuống GPU T4.
