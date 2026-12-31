# T3 / AReW / InfoPO — Cổng Kiểm Chứng `< 2h` (`PE-G S=3`)

So sánh công bằng 3 nhánh trên **`Qwen/Qwen2.5-7B-Instruct`** (`LoRA r=32, α=64`, `GRPO`, `max_turns=10`, cùng thứ tự đề & seed) bằng môi trường `PE-G S=3` gốc từ `unimpor/T3` (`WorkingOut/T3_data`):

1. **`vanilla_grpo`**: Chỉ thưởng kết quả cuối `(cos_sim + 1)/2 > 0.94`.
2. **`arew_grpo`**: Thêm thưởng phụ `minority_fixed` (`scale=0.2`, dùng đáp án ẩn đúng chuẩn `unimpor/T3`).
3. **`infopo_grpo`**: Thêm thưởng phụ phản chứng che đúng giá trị phản hồi bằng `"No information found."` (đúng chuẩn `kfq20/InfoPO`, kèm log chẩn đoán `AS+ vs AS-`, `BT+ vs BT-`, `payload vs scratch`, `echo vs noecho`).

**Không cần Docker, không cần API key, không cần cài `ray` / `vllm` / `flash-attn`.** Tự thích ứng micro-batch theo VRAM (`A100-40GB`, `L40S-48GB`, `A100-80GB`, `H100-80GB`, `RTX PRO 6000 / G4-96GB`), giữ nguyên 100% hyperparameter khoa học.

---

## 1. Cấu trúc thư mục

```text
.
├── .gitignore
├── requirements.txt
├── prepare_data.sh        # Tải PE-G train/val parquet từ WorkingOut/T3_data (bỏ qua nếu đã có)
├── sweep_gate.sh          # Chạy toàn bộ cổng (1 GPU tuần tự hoặc 3 GPU song song!)
├── results.py             # In bảng Markdown kết quả + chẩn đoán InfoPO + verdict
├── 01_T3_SelfLocking_Gate.ipynb  # Bản Colab dự phòng
├── src/
│   ├── config.py          # Tự nhận diện GPU & hyperparameter cố định
│   ├── pe_g_env.py        # Môi trường PreferenceEstimationSpace & reward gốc unimpor/T3
│   ├── rollout.py         # Rollout đa lượt 10 bước bằng PyTorch KV-cache
│   ├── advantages.py      # Vanilla GRPO, AReW minority_fixed, InfoPO Eq. 2–5
│   ├── trainer.py         # Vòng train LoRA GRPO, resume mỗi 10 bước, W&B tùy chọn
│   └── cli_runner.py      # Chạy tách tiến trình OS & tính verdict cuối
└── tests/
    └── test_gate_suite.py # Unit test CPU (chạy tự động trước khi đụng GPU)
```

---

## 2. Cài đặt môi trường trên server

```bash
# Cách 1: conda (khuyên dùng, đặt môi trường ngay tại ./env như convention của SPFT)
conda create -p ./env python=3.12 -y
conda activate ./env
# Cài PyTorch khớp CUDA của server trước (ví dụ cu124 / cu128):
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

*(Nếu server đã có sẵn PyTorch GPU trong env hiện tại thì bỏ qua bước cài `torch`, chỉ cần `pip install -r requirements.txt`.)*

### Weights & Biases (tùy chọn)
Mặc định `WANDB_PROJECT=""` chỉ ghi log local vào `outputs/t3_gate/runs/*/train_log.jsonl`. Nếu muốn đẩy lên W&B: đặt API key vào `../wandb_key.txt` (hoặc `wandb login`) và truyền `WANDB_PROJECT=<tên_project>`.

---

## 3. Các lệnh chạy (khuyên dùng `tmux` / `screen`)

### Bước 1 — Xem trước kế hoạch chạy (không dùng GPU)
```bash
MODE=gate GPUS=0 bash sweep_gate.sh --dry-run
```

### Bước 2 — Test nhanh kỹ thuật (~4–6 phút, 2 bước/nhánh)
```bash
MODE=smoke GPUS=0 bash sweep_gate.sh
```

### Bước 3 — Chạy thật cổng kiểm chứng (`40 bước/nhánh`, eval `N=300`)
* **Nếu treo trên 1 GPU (`A100-40/80GB`, `H100`, `G4-96GB`, ~1.1–1.9 giờ):**
  ```bash
  MODE=gate GPUS=0 bash sweep_gate.sh
  ```
* **Nếu server có 3 GPU trống (chạy song song 3 nhánh, chỉ mất ~25–45 phút!):**
  ```bash
  MODE=gate GPUS=0,1,2 bash sweep_gate.sh
  ```
* **Nếu bị ngắt giữa chừng:** Chỉ cần chạy lại **đúng lệnh cũ** — script tự bỏ qua nhánh đã có `done.json` và tự resume nhánh đang dở từ checkpoint gần nhất (lưu mỗi 10 bước).
* *(Mẹo tiết kiệm ổ cứng: thêm `KEEP_CKPT=0` để tự xóa `latest_ckpt` sau khi xong mỗi nhánh.)*

### Bước 4 — Xem lại bảng kết quả
```bash
python results.py outputs/t3_gate
```

---

## 4. File cần gửi lại sau khi chạy xong

Chỉ cần gửi lại (rất nhẹ, tổng `< 1 MB`):
- `outputs/t3_gate/gate_summary_gate.json`
- `outputs/t3_gate/runs/gate_*/train_log.jsonl`
- `outputs/t3_gate/samples/*.json`
- *(Tùy chọn)* log trong `outputs/t3_gate/logs/`
