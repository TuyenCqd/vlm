# Vision Guard: fine-tune VLM nhận diện vi phạm CCTV

Branch `llm-test` chứa pipeline fine-tune Qwen3-VL-2B-Instruct (LoRA) cho hai bài trên cổng tốc độ camera 28 và 30:

- **Phantom punching**: quẹt thẻ hoặc nhận diện mặt, đèn xanh, nhưng không đi qua khe.
- **Tailgating**: hai người qua cùng một khe, cùng chiều, trong một lần mở cánh, cách nhau không quá 2 giây.

Mô hình sinh một JSON mô tả sự kiện (`punches` hoặc `passes`) và cờ `violation`. Một lớp logistic trên vector token cuối của chính mô hình đó quyết định nhãn cuối. Phương pháp và số liệu nằm ở [docs/finetune-phantom-punching-va-tailgating.md](docs/finetune-phantom-punching-va-tailgating.md).

Code chạy là package `vision_guard`. Mọi bước đi qua `python -m vision_guard <lệnh>`. Repo này không có các script Python cũ trong `trainning/`.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `vision_guard/` | Package và test. Cách chạy từng bước: [vision_guard/README.md](vision_guard/README.md). |
| `trainning/prompts/` | Prompt hệ thống của hai bài. Package đọc các file này. |
| `serve/` | Script Docker chạy vLLM OpenAI API với một hoặc nhiều adapter. |
| `docs/` | Tài liệu phương pháp, hình, slide. |

## Không có trong git

Clip, JSONL train/eval, adapter, vector `.npz` và file review nằm trên máy train, đặt dưới `trainning/` khi chạy: `raw-data/`, `data/`, `outputs/`, `review-*.jsonl`, `kept-*.jsonl`. Mô hình nền đọc từ `/mnt/sdh1/tienpq/projects/qwen/models/Qwen3-VL-2B-Instruct`.

Muốn chạy lại pipeline thì chép các thư mục đó về đúng chỗ, hoặc đặt `VISION_GUARD_ROOT` trỏ tới bản checkout có chúng.

## Bắt đầu nhanh

```bash
python3 -m venv venv
venv/bin/pip install -r requirements-train.txt pytest gradio
cd vision_guard
VG_IMPLS=refactor ../venv/bin/python -m pytest -q -p no:cacheprovider tests/
../venv/bin/python -m vision_guard --help
```

`VG_IMPLS=refactor` bắt buộc: bộ test còn một adapter `legacy` trỏ vào script `trainning/*.py`, và những script đó không có trong branch này.
