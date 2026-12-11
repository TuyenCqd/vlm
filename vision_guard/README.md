# vision_guard

Pipeline fine-tune và chấm hai bài vi phạm CCTV. Chạy bằng `python -m vision_guard <lệnh>` từ thư mục này.

Bố cục module và luồng dữ liệu nằm ở [docs/architecture.md](docs/architecture.md). Bảng trong tài liệu đó ghi tên script Python trước đây tương ứng với từng lệnh. Những script đó không có trong branch này.

## Cài đặt

Dùng chung venv của repo (`../venv`), Python 3.12.

```bash
cd vision_guard
../venv/bin/pip install -r ../requirements-train.txt   # unsloth, trl, transformers, peft, av...
../venv/bin/pip install -r requirements-dev.txt gradio  # pytest; gradio cho UI review
```

Package chạy trực tiếp từ thư mục `vision_guard/` (không cần `pip install`):

```bash
cd vision_guard
../venv/bin/python -m vision_guard --help
../venv/bin/python -m vision_guard <lệnh> --help
```

Chạy từ thư mục khác thì thêm `PYTHONPATH=/đường/dẫn/vision_guard`. Đường dẫn mặc định của dữ liệu (`raw-data`, `data`, `outputs`, `prompts`) nằm trong `trainning/` của repo. Đặt `VISION_GUARD_ROOT` nếu dữ liệu nằm ở bản checkout khác.

## Chạy test

```bash
cd vision_guard
VG_IMPLS=refactor ../venv/bin/python -m pytest -q -p no:cacheprovider tests/
VG_IMPLS=refactor ../venv/bin/python -m pytest -q -p no:cacheprovider tests/ -m "not model"
```

Đặt `VG_IMPLS=refactor`. Mặc định của pytest là `legacy,refactor`. Adapter `legacy` import script trong `trainning/`, và branch này không có các file đó nên phần `legacy` không chạy được. Dòng thứ hai bỏ test cần tokenizer của mô hình nền.

Test không cần GPU, không cần dữ liệu thật và không gọi mạng:

- vLLM được thay bằng một server HTTP giả chạy trong tiến trình test.
- Clip MP4 4 giây được sinh bằng `ffmpeg -f lavfi` (cần `ffmpeg` trong `PATH`).
- Model và processor của bước trích vector là đối tượng giả.
- `test_collator_model.py` (marker `model`) đọc tokenizer thật của Qwen3-VL-2B-Instruct; tự bỏ qua nếu không có thư mục mô hình.
- `test_cli.py` chạy `python -m vision_guard <lệnh> --help` cho từng lệnh, chỉ trên bản refactor.

Trước khi sửa một hàm, chạy lại lệnh test ở trên. Nếu cố ý đổi hành vi, sửa test và ghi lại lý do trong `docs/architecture.md`.

## Chạy pipeline

Các bước dưới đây cần dữ liệu thật trong `trainning/` (xem README ở gốc repo). Mỗi lệnh in tóm tắt JSON khi xong.

### 1. Dựng dữ liệu train

```bash
# Phantom punching: viết lại đường dẫn clip theo raw-data/clips-10s, thay system bằng prompt hiện hành
python -m vision_guard build-data --phantom-punching --src ../trainning/data/unsloth-fine-tune-v3.jsonl
# Tailgating: từ training-tail-gating/review-passes-*.jsonl
python -m vision_guard build-data --tailgate-passes-video
# Phantom v11: thêm một cửa sổ sau punch cho mỗi clip có punch (train-v9.jsonl -> train-window-v9.jsonl)
python -m vision_guard punch-windows
```

Mọi chế độ của `build-data` ghi `trainning/data/train.jsonl`. Chạy lại thì ghi đè file đó.

### 2. Huấn luyện LoRA

```bash
python -m vision_guard train \
  --data ../trainning/data/train-window-v9.jsonl \
  --output ../trainning/outputs/lora-qwen3vl-2b-phantom-punching-v11
```

Lệnh tự chạy lại chính nó một lần để cố định số luồng CPU và đặt `CUDA_VISIBLE_DEVICES=1` (nếu chưa đặt). Siêu tham số nằm trong `vision_guard/train/sft.py`: 3 epoch, batch 4, tích lũy 2, lr 2e-4, LoRA r=16 alpha=16, độ dài chuỗi 49.152.

### 3. Phục vụ adapter bằng vLLM

```bash
T=$(cd ../trainning && pwd)
ADAPTERS="phantom-punching-v11=$T/outputs/lora-qwen3vl-2b-phantom-punching-v11 tailgate-v8=$T/outputs/lora-qwen3vl-2b-tailgate-v8" \
MEDIA_PATH=$T/raw-data \
GPU_ID=1 PORT=9114 ../serve/start.sh
```

`MEDIA_PATH` phải là đường dẫn tuyệt đối chứa mọi clip được chấm: request gửi clip dạng `file://<đường dẫn thật>` và container mount thư mục này ở cùng đường dẫn. Dừng bằng `../serve/stop.sh`.

### 4. Chấm văn bản

```bash
python -m vision_guard build-eval            # data/eval-llm_test.jsonl -> data/eval-phantom.jsonl
python -m vision_guard build-eval --trained  # mỗi clip đã train một dòng -> data/eval-phantom-train.jsonl
python -m vision_guard eval-phantom --data ../trainning/data/eval-phantom-train.jsonl \
  --base-url http://127.0.0.1:9114/v1 --model phantom-punching-v11 --tag v11
```

Kết quả: `trainning/outputs/eval-phantom-punching-<tag>.json` (tóm tắt) và `.jsonl` (từng clip).

### 5. Vector và lớp tuyến tính

```bash
# Phantom: trích vector token cuối (adapter v11) rồi k-means
python -m vision_guard embed --list ../trainning/data/v4-k10-videos.txt --out-dir ../trainning/outputs/train-v11-neighbors --device cuda:0
# Phantom: fit head từ outputs/train-v11-neighbors và outputs/v4-neg1876-lora-v11 -> outputs/vector-head-holdout/
python -m vision_guard train-head

# Tailgate v8: ba bước, dùng chung outputs/tailgate-v8/
python -m vision_guard eval-tailgate text  --base-url http://127.0.0.1:9114/v1 --model tailgate-v8
python -m vision_guard eval-tailgate embed --device cuda:2
python -m vision_guard eval-tailgate head
```

`eval-tailgate embed` chia được nhiều GPU: `--shards 3 --shard 0..2` (ghi `embeddings-s<N>.npz`), hoặc `--index-start/--index-end`. Bước `head` gộp mọi file đó.

`train-head` đọc vector 1.876 clip negative tại `trainning/outputs/v4-neg1876-lora-v11/embeddings.npz`. File này không có trong git. Tạo nó trên máy train rồi đặt đúng đường dẫn trước khi chạy.

### 6. Chấm một ngày mới

```bash
# Văn bản + head, quy tắc: vi phạm nếu văn bản nói vi phạm HOẶC head >= 0,5
python -m vision_guard combine text --task phantom --base-url http://127.0.0.1:9114/v1
python -m vision_guard combine join --task phantom
# Chỉ head, không gọi vLLM
python -m vision_guard infer-head --list LIST.txt --clips CLIPS_DIR \
  --adapter ../trainning/outputs/lora-qwen3vl-2b-tailgate-v8 --prompt ../trainning/prompts/tailgating-system.txt \
  --head ../trainning/outputs/tailgate-v8/head.npz --out-dir OUT --positive-dir POSITIVE_DIR
```

`combine` đọc danh sách lọc trong `raw-data/clips-10s-02-12/` (`phantom-punching-filter.txt`, `tailgating-filter.txt`). `combine join` cần `text.jsonl` và `embeddings.npz` trong `outputs/infer-02-12-<task>/`. Thư mục positive nhận symlink tới clip vi phạm và `scores.jsonl`.

### 7. Review bằng tay

```bash
python -m vision_guard phantom-review   # gọi server llm_test, ghi trainning/review-phantom-punching.jsonl
python -m vision_guard review phantom   # UI Gradio cổng 7863
python -m vision_guard review tailgate  # UI Gradio cổng 7862
```

Trong UI: ← → chuyển clip, K giữ, D bỏ, S lưu. Quyết định ghi thẳng vào trường `review` của file JSONL đang mở. "Xuất mẫu giữ" ghi `kept-*.jsonl`.
