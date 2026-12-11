# Kiến trúc package `vision_guard`

Package gom pipeline lõi trong `trainning/` lại thành một chỗ. Trong code cũ, cùng một hàm (đọc JSONL, gọi vLLM, đọc JSON trả lời, lưu vector, fit head) được chép ở nhiều script, và đường dẫn thì là hằng số trong module. Bản refactor giữ một bản duy nhất cho mỗi hàm và nhận đường dẫn qua tham số. Giá trị mặc định vẫn là đường dẫn cũ.

## Module

```text
vision_guard/
  __main__.py        python -m vision_guard <lệnh>: bảng lệnh -> module.main(argv)
  paths.py           Đường dẫn mặc định, tất cả trong trainning/ (VISION_GUARD_ROOT để đổi gốc)
  jsonl.py           iter_jsonl, read_jsonl, read_jsonl_by_file (log resume được), write_jsonl, write_json
  answers.py         Đọc JSON trong câu trả lời: parse_violation, parse_answer, extract_json, answer_truth, punches_summary
  vllm.py            post_json, payload chat một clip (temperature 0), lấy content
  vectors.py         embeddings.npz (names, embeddings, instruction=config) và head.npz
  chat.py            Kiểm tra JSONL train, gắn <video>/<image>, dataset, collator chỉ tính loss assistant
  data/
    clips.py         Chỉ mục clip theo tên file, đọc prompt
    build_train.py   build-data: frame có nhãn, clip tailgate, passes tailgate, phantom punching
    build_eval.py    build-eval: bộ eval phantom (một dòng mỗi clip)
    punch_windows.py punch-windows: cửa sổ từ 1,5 s trước punch sớm nhất
    phantom_review.py phantom-review: gán nhãn clip bằng server llm_test cho UI review
  train/sft.py       train: LoRA SFT bằng Unsloth (bf16, vision tower đóng băng)
  eval/
    phantom.py       eval-phantom: chấm văn bản trên vLLM
    tailgate.py      eval-tailgate: text / embed / head cho tailgate-v8
  embed/
    extract.py       embed: vector token cuối của Qwen3-VL (+LoRA gộp), rồi k-means
    cluster.py       k-means++, silhouette cosine, chép clip theo cụm
  head/
    linear.py        Lớp logistic L2 (LBFGS), chia holdout seed 0, đếm đúng/sai
    vote.py          Vote top-5 cosine trên 168 clip train
    train_phantom.py train-head: fit head phantom, ghi summary.json, split.json, head.npz
  pipeline/
    clips.py         Danh sách clip (đường dẫn tương đối), symlink thư mục positive
    combine.py       combine: văn bản vLLM + head, vi phạm khi văn bản true HOẶC p >= 0,5
    infer_head.py    infer-head: chỉ head, không gọi vLLM
  review/
    logic.py         Trạng thái review không cần trình duyệt: nạp mẫu, lọc, di chuyển, ghi lại JSONL
    app.py           review: UI Gradio
```

Các module nặng (`torch`, `transformers`, `unsloth`, `gradio`) chỉ được import trong hàm cần chúng, nên `--help` và phần lớn test chạy không cần GPU.

## Luồng dữ liệu

```mermaid
flowchart LR
  raw[raw-data clip MP4 + nhãn JSONL] --> bd[build-data / punch-windows]
  bd --> trainjsonl[data/train*.jsonl]
  trainjsonl --> train[train]
  train --> adapter[outputs/lora-*]
  adapter --> serve[serve/start.sh vLLM]
  serve --> evaltext[eval-phantom / eval-tailgate text / combine text]
  adapter --> embed[embed / eval-tailgate embed / infer-head]
  embed --> npz[embeddings.npz]
  npz --> head[train-head / eval-tailgate head]
  head --> headnpz[head.npz]
  evaltext --> join[combine join]
  npz --> join
  headnpz --> join
  join --> pos[thư mục positive + scores.jsonl]
  pos --> review[phantom-review / review UI]
  review --> raw
```

Vector chỉ dùng lại được khi cùng cấu hình. File `.npz` lưu config dạng JSON `{model, adapter, layer, prompt}`. Khi config khác, các lệnh resume bỏ qua file cũ, còn `infer-head` thì báo lỗi.

## Đối chiếu script cũ và lệnh mới

| Script trong `trainning/` | Lệnh | Module |
|---|---|---|
| `main.py` | `train` | `train/sft.py` |
| `utils.py` | — | `chat.py` |
| `build_data.py` | `build-data` | `data/build_train.py` |
| `build_eval.py` | `build-eval` | `data/build_eval.py` |
| `build_punch_windows.py` | `punch-windows` | `data/punch_windows.py` |
| `build_phantom_review.py` | `phantom-review` | `data/phantom_review.py` |
| `eval_phantom.py` | `eval-phantom` | `eval/phantom.py` |
| `eval_tailgate_v8.py` | `eval-tailgate` | `eval/tailgate.py` |
| `embed_lora_clusters.py` | `embed` | `embed/extract.py` |
| `cluster_v4_false.py` (k-means, silhouette) | — | `embed/cluster.py` |
| `train_vector_head.py` | `train-head` | `head/train_phantom.py`, `head/linear.py` |
| `vote_neg1876.py` (`_vote`), `neighbors_v11.py` (`_labels`) | — | `head/vote.py` |
| `combine_filter.py` | `combine` | `pipeline/combine.py` |
| `infer_filter_head.py` | `infer-head` | `pipeline/infer_head.py` |
| `review.py` | `review` | `review/logic.py`, `review/app.py` |

Các script sau là phân tích một lần, chỉ có trong `trainning/`: `compare_vote_dir.py`, `day02_dashboard.py`, `tailgate_dashboard.py`, `eval_phantom_two_pass.py`, `label_cluster_negatives.py`, `neighbors_v11.py` (báo cáo láng giềng), `vote_neg1876.py` (vote và trích vector 1.876 negative), phần gọi server embedding của `cluster_v4_false.py`, và `run_phantom_eval.sh`.

## Khác biệt hành vi đã chấp nhận

Mọi khác biệt dưới đây không làm đổi kết quả trên dữ liệu hợp lệ. Test vẫn chạy giống nhau trên cả hai bên.

- `vectors.save_vectors` luôn ghi qua file `.partial.npz` rồi đổi tên. `embed_lora_clusters.py` ghi thẳng vào file đích, nên nếu bị dừng giữa chừng có thể để lại file hỏng.
- `vectors.load_vectors` (không strict) bỏ qua file `.npz` không đọc được và in cảnh báo. `embed_lora_clusters.py` thì báo lỗi.
- `jsonl.read_jsonl` chỉ giữ dòng là object. `build_phantom_review.read_jsonl` giữ mọi dòng.
- `phantom-review`: khi server trả về dữ liệu không phải JSON, trường `error` ghi `response is not JSON: ...` thay cho thông báo của `json.JSONDecodeError`. Số lần thử lại không đổi.
- `train`: thông báo lỗi CUDA/bf16 không còn nhắc Qwen3.5-4B. Docstring ghi đúng mô hình đang dùng (Qwen3-VL).
- `train`: khi tự chạy lại để đặt giới hạn luồng, dùng `sys.orig_argv` để giữ `-m vision_guard`.

## Điểm lệch đã ghi nhận trong code cũ (chưa sửa)

- Docstring của `trainning/main.py` ghi "Qwen3.5-4B, text-only", nhưng mặc định là Qwen3-VL-2B-Instruct với dữ liệu video. Thư mục output mặc định là `lora-qwen3vl-2b-tailgate-v5`. Bản refactor giữ nguyên cả hai mặc định.
- `trainning/main.py` chỉ nhận `--model --data --output`. Siêu tham số là hằng số trong file.
