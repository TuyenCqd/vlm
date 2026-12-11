# Huấn luyện mô hình thị giác–ngôn ngữ cho phantom punching và tailgating

Tài liệu mô tả cách hai bài nhận diện vi phạm trên CCTV được chuẩn bị dữ liệu, huấn luyện và đánh giá. Người đọc có thể đi theo mục lục. Không cần đọc theo thứ tự ngày làm việc.

Phạm vi là cổng tốc độ của camera 28 và camera 30. Mô hình nền là **Qwen3-VL-2B-Instruct**. Phần sinh văn bản là một adapter LoRA. Phần quyết định cuối, ở trạng thái hiện tại, là một lớp tuyến tính trên vector đã lưu, không huấn luyện thêm adapter.

Số liệu adapter và các lần chấm lấy từ `trainning/notes/phantom-punching.md`, `trainning/notes/tailgating-v8.md` và các file tổng kết trong `trainning/outputs`.

---

## Tóm tắt kết quả đang sử dụng

| Bài | Adapter văn bản | Lớp trên vector | Kết quả cần nhớ |
|---|---|---|---|
| Phantom punching | v11 | Logistic, ngưỡng 0,5 | Trên bộ 136 clip, văn bản đúng 130/136. Trên 1.876 clip không vi phạm ngày 11/11, văn bản báo nhầm 72 clip, vote top-5 còn 33 clip, lớp vector không còn báo nhầm. |
| Tailgating | tailgate-v8 | Cùng dạng lớp, ngưỡng 0,5 | Văn bản đúng 20/25 clip vi phạm, báo nhầm 27 clip ngày 11/11 và 22 clip ngày 12/11. Lớp vector còn sót một clip vi phạm (`tail_gating_v2.mp4`, xác suất 0,043) và không còn báo nhầm trên hai ngày đã chấm. |

Cả hai bài chưa có clip vi phạm thật của một ngày CCTV mới. Các clip positive hiện có hầu hết là clip dựng.

---

## Thuật ngữ

| Thuật ngữ | Nghĩa trong tài liệu |
|---|---|
| Positive | Clip có vi phạm. Nhãn `violation` là true. |
| Negative | Clip không vi phạm. Nhãn `violation` là false. |
| Văn bản | JSON do adapter sinh ra. Cờ `violation` nằm trong JSON đó. |
| Adapter | Bộ trọng số LoRA gắn lên mô hình nền. Mô hình nền không bị sửa. |
| Vector | Trạng thái ẩn của token cuối, ở layer cuối, lấy ngay trước khi mô hình bắt đầu sinh chữ. Vector có 2.048 chiều. |
| Vote | Gán nhãn theo các clip gần nhất trong không gian vector. Chỉ dùng cho phantom punching, trước khi có lớp tuyến tính. |
| Lớp vector (head) | Một lớp logistic tuyến tính. Đọc vector đã lưu. Không sửa adapter. |
| Tập fit | Các clip dùng để ước lượng lớp vector. |
| Holdout | Các clip giữ lại, không dùng để ước lượng lớp vector, dùng để kiểm tra một lần. |
| Báo nhầm | Clip không vi phạm nhưng bị gán là vi phạm. |
| Bỏ sót | Clip có vi phạm nhưng bị gán là không vi phạm. |

---

## 1. Bài toán

Hai bài nhìn cùng một bố cục. Phía dưới khung hình là sảnh ngoài, nền đá tối. Ba trụ bạc xếp hàng tạo hai khe đi: `left_gap` và `right_gap`. Trong mỗi khe có một cánh kính. Phía sau trụ là cổng máy dò kim loại và máy X-ray. Một clip có thể bắt đầu hoặc kết thúc khi người vẫn đang đi.

Mô hình không chỉ trả về đúng hoặc sai. Mô hình trả về một JSON mô tả từng sự kiện. Cờ `violation` được suy ra từ các sự kiện đó. Prompt yêu cầu đúng một JSON, không kèm Markdown. Khi chấm, temperature bằng 0. Câu trả lời không phân tích được thành JSON được tính là sai. Trong các lần chấm đã lưu, số câu lỗi phân tích gần như bằng không.

### 1.1. Phantom punching

Vi phạm là một người từ sảnh ngoài sử dụng đầu đọc thẻ hoặc nhận diện khuôn mặt, đèn chuyển xanh, nhưng không đi qua khe. Người đó quay lại hoặc đi dọc sảnh. Người đi từ trong văn phòng ra ngoài không được ghi là một lần punch.

![Quy tắc ghi punch và cờ violation của phantom punching](images/01-quy-tac-phantom-punching.png)

Điều kiện `enter = false` còn yêu cầu đủ hai góc nhìn của cùng một người, theo đúng thứ tự: lưng khi tiến tới đầu đọc, sau đó mặt khi quay lại. Nếu clip kết thúc lúc người vẫn đứng tại đầu đọc, hoặc chỉ thấy mặt, thì không ghi `enter = false`.

```json
{
  "punches": [
    {"person": 1, "t": 6.5, "gap": "right_gap", "enter": false}
  ],
  "violation": true
}
```

`t` là thời điểm đèn chuyển xanh, tính bằng giây. Không có punch thì `"punches": []` và `violation` là false.

### 1.2. Tailgating

Vi phạm là hai người khác nhau đi hết qua cùng một khe, cùng chiều, trong cùng một lần cánh kính mở, và hai thời điểm rời khe cách nhau không quá 2 giây.

![Quy tắc ghi pass và cờ violation của tailgating](images/02-quy-tac-tailgating.png)

`open` đếm số lần cánh của khe đó mở trong clip, bắt đầu từ 1. Người chỉ đứng cạnh cánh, đứng ở cổng bên, hoặc clip kết thúc khi người vẫn còn trong khe thì không được ghi một pass.

```json
{
  "passes": [
    {"person": 1, "t": 1.5, "gap": "left_gap", "dir": "inbound", "open": 1}
  ],
  "violation": false
}
```

`t` là thời điểm người rời khe. `dir` nhận giá trị `inbound` hoặc `outbound`.

---

## 2. Dữ liệu

### 2.1. Cách cắt clip

Mỗi mẫu là một file MP4 khoảng **10 giây**, cắt từ video CCTV. Tên file có dạng `2026-11-11_22-45-05-088661__t_1750.mp4`: thời điểm của file nguồn, rồi độ lệch giây `t_` bên trong file đó. Clip được lưu theo camera, ví dụ `camera28/` và `camera30/`.

Khi đưa vào mô hình, video được lấy mẫu **2 khung hình mỗi giây**, tức khoảng 20 đến 22 khung cho một clip 10 giây. Mỗi khung bị giới hạn số điểm ảnh để clip và prompt cùng nằm trong độ dài chuỗi tối đa 49.152 token. Thử 3 đến 5 khung hình mỗi giây trên phantom punching cho kết quả thấp hơn trên bộ 136 clip, nên mức 2 khung hình được giữ.

Nhãn do người review được ghi ở lượt assistant của file JSONL. Lúc dựng tập train, prompt hệ thống được thay bằng file prompt hiện hành, và đường dẫn video được ánh xạ về thư mục clip trên máy local.

### 2.2. Positive và negative

| Bài | Positive | Negative |
|---|---|---|
| Phantom punching | Có ít nhất một punch với `enter` là false. Phần lớn là clip dựng, tên dạng `punching_*.mp4`, `phantom_punching_*.mp4`, `act_*`. Trong 36 clip positive của bộ đánh giá, chỉ `t_1750` là CCTV thật. | Không có punch, hoặc chỉ có người vào thật (`enter` là true). Lấy từ CCTV ngày 11/11 và 12/11. |
| Tailgating | Đủ bốn điều kiện ở mục 1.2. Nằm trong `raw-data/training-tail-gating/positives-10s`. Ban đầu 12 clip, sau đó tăng lên 25 clip. | CCTV đã review và không đủ điều kiện vi phạm. Ngày 11/11 có 1.877 clip trong `tailgating-filter.txt`. Ngày 12/11 lấy toàn bộ 2.293 file MP4 trong `clips-10s-12-11`, coi là negative và không đưa vào huấn luyện lớp vector. |

Hai bài dùng chung nhiều clip CCTV, nhưng nhãn của từng bài là độc lập. `t_1750` là positive của phantom punching và là negative của tailgating. File này ban đầu nằm ở thư mục positive, sau đó được sao sang `clips-10s/camera28` để bộ negative của tailgating đủ file.

### 2.3. Mất cân bằng và cách lấy mẫu

Clip vi phạm thật trên CCTV rất ít. Nếu mỗi clip chỉ xuất hiện một dòng, mô hình gần như không gọi vi phạm. Nếu lặp positive quá nhiều, mô hình gọi vi phạm cả với người đi bình thường. Các vòng huấn luyện ở mục 4 ghi lại sự đánh đổi này bằng số đo, không chỉ bằng loss.

Negative của CCTV cũng lệch camera nếu lấy clip theo thứ tự file. Lần phân 100 cụm đầu tiên của phantom punching, mỗi cụm lấy video đầu tiên, cho 86 clip camera 28 và 14 clip camera 30. Lần sau lấy ngẫu nhiên trong cụm, tỷ lệ còn 54 và 46. Bộ negative dùng từ giữa quá trình huấn luyện là lần lấy đã đều hơn.

Tailgating được gán cụm theo số người đi hết qua khe và theo chiều đi. Bảng dưới đây gồm 404 clip đã có nhãn. Chỉ 12 clip là vi phạm, và cả 12 đều là clip dựng.

| Cụm | Ý nghĩa | Số clip đã gán nhãn | Số clip vi phạm |
|---|---|---:|---:|
| p0 | Không ai qua khe | 55 | 0 |
| p1_in | Một người vào | 66 | 0 |
| p1_out | Một người ra | 135 | 0 |
| p1_multi | Một người qua từ hai lượt | 1 | 0 |
| p2_in | Hai người cùng vào | 56 | 7 |
| p2_out | Hai người cùng ra | 59 | 5 |
| p2_mixed | Hai người ngược chiều | 10 | 0 |
| p3_in | Từ ba người, cùng vào | 10 | 0 |
| p3_out | Từ ba người, cùng ra | 7 | 0 |
| p3_mixed | Từ ba người, cả hai chiều | 5 | 0 |

Các cụm `p1_multi`, `p2_mixed` và `p3_*` chỉ có vài clip. Trên tập đánh giá của bản v7, các cụm này gần như không được học: `p2_mixed` đúng 0/2, `p3_out` đúng 0/2, `p1_multi` đúng 0/1.

### 2.4. Lỗi nhãn đã ghi nhận

Hai lỗi nằm trong ghi chép dữ liệu phantom punching.

- `2026-11-11_01-44-53-732661__t_940.mp4`, trong nguồn của v3: JSON assistant có thêm khóa `evidence` và chuỗi bên trong không phải JSON hợp lệ. `violation` vẫn là false. Clip này không còn trong nguồn từ v6 trở đi.
- `2026-11-11_23-45-05-636661__t_1140.mp4`, trong nguồn của v8 đến v11: một punch có `enter` false và một punch có `enter` true, nhưng `violation` lại là false. Theo prompt, một `enter` false phải làm `violation` thành true.

---

## 3. Phương pháp huấn luyện

Có hai tầng. Tầng thứ nhất dạy mô hình sinh JSON. Tầng thứ hai, chỉ học sau khi adapter đã cố định, đọc vector của chính lần sinh đó và ước lượng xác suất vi phạm.

![Hai tầng: adapter sinh JSON và lớp logistic trên vector](images/03-hai-tang-huan-luyen.png)

Quy tắc kết hợp đang xét: nếu xác suất của lớp vector từ 0,5 trở lên thì nhãn cuối lấy theo lớp vector. Nếu thấp hơn 0,5 thì giữ cờ `violation` của văn bản. Lớp vector không viết lại danh sách punch hoặc pass.

### 3.1. Adapter sinh văn bản

Script huấn luyện là `trainning/main.py`, thư viện Unsloth và PEFT. Đây là tinh chỉnh có giám sát: mô hình học sinh đúng JSON của lượt assistant. Mô hình nền được nạp ở bfloat16, không lượng tử hóa 4 bit, và bị đóng băng. Chỉ các ma trận LoRA nhận gradient.

Mô hình nền:

`/mnt/sdh1/tienpq/projects/qwen/models/Qwen3-VL-2B-Instruct`

LoRA không ghi đè ma trận `W` của mô hình nền. Mỗi lớp tuyến tính được chọn nhận thêm hai ma trận hạng thấp. Với đầu vào `x`:

```text
y = W x + (alpha / r) * B A x
```

`A` có dạng `r × d_vào` và được khởi tạo ngẫu nhiên. `B` có dạng `d_ra × r` và được khởi tạo bằng 0, nên ở bước đầu tích `B A` bằng 0 và đầu ra trùng mô hình nền. `r` và `alpha` đều bằng 16. `use_rslora` tắt, nên hệ số đứng trước `B A` là `alpha / r`, bằng 1. Dropout bằng 0. Bias của các lớp này giữ nguyên của mô hình nền.

Trên adapter đã lưu, LoRA chỉ gắn vào 28 layer ngôn ngữ. Mỗi layer có bảy phép chiếu:

| Phép chiếu | Vai trò | Dạng `A` | Dạng `B` |
|---|---|---|---|
| `q_proj`, `o_proj` | Attention, chiều ẩn 2.048 | 16 × 2.048 | 2.048 × 16 |
| `k_proj`, `v_proj` | Attention, 8 head khóa–giá trị, mỗi head 128 chiều | 16 × 2.048 | 1.024 × 16 |
| `gate_proj`, `up_proj` | MLP, chiều trung gian 6.144 | 16 × 2.048 | 6.144 × 16 |
| `down_proj` | MLP, chiếu về 2.048 | 16 × 6.144 | 2.048 × 16 |

Đó là 196 cặp `A`, `B`, tức 392 ma trận, khoảng 17,4 triệu tham số. Tháp thị giác (24 block, hidden size 1.024), embedding và lớp sinh token không được gắn LoRA và không nhận gradient. Qwen3-VL-2B không có lớp `linear_attn`. Script vẫn để Unsloth chọn lớp ngôn ngữ theo tên, nên nếu mô hình nền có `linear_attn` thì lớp đó cũng được gắn. Hai adapter đang dùng không chứa ma trận này.

Loss là cross-entropy của token tiếp theo, và chỉ tính trên lượt assistant, tức chuỗi JSON. Token của video, prompt hệ thống và phần mở đầu lượt assistant được gán nhãn −100 nên không vào loss. Một clip 10 giây ở 2 khung hình mỗi giây chiếm gần hết độ dài chuỗi. Nếu loss tính cả các token đó, gradient sẽ chủ yếu học chỗ giữ chỗ của ảnh, không học JSON. Các mẫu không được ghép chung một chuỗi (`packing` tắt). Optimizer là AdamW 8-bit, weight decay 0,01. Gradient checkpointing của Unsloth bật để chuỗi 49.152 token vừa bộ nhớ GPU.

Mỗi version train lại từ mô hình nền, không tiếp tục adapter của version trước. File lưu ra chỉ là adapter, tokenizer và processor. Lúc chấm, vLLM gắn adapter đó lên cùng checkpoint nền. Hai bài không dùng chung adapter, vì prompt và nhãn JSON khác nhau.

Mọi version phantom punching và adapter tailgating đang triển khai dùng chung cấu hình sau.

| Thông số | Giá trị |
|---|---|
| Số epoch | 3 |
| Batch | 4 |
| Tích lũy gradient | 2, tương đương batch hiệu dụng bằng 8 |
| Tốc độ học | 0,0002, lịch cosine, warmup 5%, weight decay 0,01 |
| LoRA | rank 16, alpha 16, hệ số `alpha / r` bằng 1, dropout 0, không học bias |
| Khối được huấn luyện | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` trên 28 layer ngôn ngữ, khoảng 17,4 triệu tham số. Tháp thị giác không được huấn luyện. |
| Độ chính xác | bfloat16, AdamW 8-bit, không lượng tử hóa 4 bit |
| Độ dài chuỗi tối đa | 49.152 |
| Seed | 3.407 |

Mỗi version là một thư mục adapter riêng trong `trainning/outputs/`. Prompt phantom punching từ v2 trở đi là `trainning/prompts/phantom-punching-system.txt` (5.063 ký tự). Prompt tailgating là `trainning/prompts/tailgating-system.txt` (2.370 ký tự). File nguồn của phantom punching v3 vẫn nhúng prompt cũ. `build_data.py` ghi đè prompt lúc dựng dữ liệu. Từ v4, file nguồn đã chứa prompt hiện tại.

Văn bản được chấm qua vLLM, temperature bằng 0. Máy chủ dùng cho tailgating là `vision-guard-qwen3-vl-2b`, GPU 1, cổng 9114. Cùng mô hình nền phục vụ phantom punching v1 đến v11 và `tailgate-v8`.

Loss cuối epoch thấp không đồng nghĩa với bản tốt. Ở phantom punching, v5 và v6 có loss thấp nhất nhóm nhưng negative đúng kém, vì mô hình đã ghi nhớ các dòng positive bị lặp.

File `train.jsonl` bị ghi đè mỗi lần dựng dữ liệu. Với những version không còn file train, số dòng được suy ra từ số bước tối ưu: batch 4, tích lũy gradient 2, nên mỗi epoch có `ceil(ceil(n / 4) / 2)` bước.

### 3.2. Vì sao có thêm lớp trên vector

API vLLM đang dùng không trả vector trong cùng lần sinh văn bản. Muốn có vector phải chạy một lượt forward riêng, nên bước này chậm hơn bước chấm văn bản. Vector được lưu thành file `.npz`. Lớp tuyến tính chỉ đọc file đã lưu.

Adapter thứ hai dành riêng cho vector không được huấn luyện. Điều kiện đã đặt là chỉ huấn luyện adapter đó khi lớp tuyến tính không vượt vote top-5. Lớp tuyến tính đã giảm báo nhầm nhiều hơn vote, nên adapter v11 và adapter tailgate-v8 được giữ nguyên.

### 3.3. Vị trí lấy vector

Vector không lấy từ bộ mã hóa hình, và cũng không lấy từ đầu sinh chữ. Một lượt forward đưa clip qua đúng hội thoại lúc train: prompt hệ thống, lượt người dùng chỉ chứa video, và có bật lời nhắc bắt đầu câu trả lời. Mô hình chưa sinh JSON. Adapter được gộp vào mô hình nền trước lượt này.

Qwen3-VL-2B có hai nhánh. Nhánh thị giác có 24 block, hidden size 1.024, rồi chiếu về 2.048 chiều để ghép vào chuỗi token. Nhánh ngôn ngữ có 28 layer, hidden size 2.048. `output_hidden_states` trả về 29 trạng thái: chỉ số 0 là embedding của chuỗi đã ghép, chỉ số 1 đến 28 là đầu ra của từng layer ngôn ngữ.

Vector được lưu là `hidden_states[-1]`, tức đầu ra của **layer ngôn ngữ thứ 28**. Trên chuỗi đó chỉ giữ **token cuối**. Vì lời nhắc sinh văn bản đã được thêm vào, token cuối là vị trí ngay trước khi mô hình bắt đầu viết JSON. Script là `trainning/embed_lora_clusters.py`, tham số `--layer` mặc định bằng `-1`.

![Vị trí lấy vector: layer ngôn ngữ 28, token cuối của prompt](images/04-vi-tri-lay-vector.png)

Phantom punching dùng adapter v11 và `prompts/phantom-punching-system.txt`. Tailgating dùng adapter tailgate-v8 và `prompts/tailgating-system.txt`. Hai bài không dùng chung file vector, vì prompt và adapter khác nhau. Cùng một clip đổi prompt thì vector đổi theo.

Vector thô gần như cùng phương: cosine mọi cặp trên một bộ thử đều lớn hơn 0,97, do một vài chiều có trị tuyệt đối rất lớn. Vote trừ vector trung bình của bộ đang so sánh. Lớp tuyến tính chuẩn hóa mạnh hơn, như mục 3.4.

### 3.4. Cấu trúc lớp tuyến tính

Lớp này không có layer ẩn. Mỗi clip là một vector 2.048 chiều đã lưu. Trọng số học được gồm một vector `w` 2.048 chiều và một bias `b`. Trung bình `mean` và độ lệch chuẩn `std` của từng chiều được tính trên tập fit, rồi giữ cố định khi chấm. Chiều nào có độ lệch chuẩn dưới 0,000001 được đưa về 1 để tránh chia cho 0.

![Cấu trúc lớp tuyến tính trên vector 2048 chiều](images/05-lop-tuyen-tinh.png)

Công thức, với `x` là vector của một clip:

```text
z    = (x - mean) / std
logit = z · w + b
p    = 1 / (1 + exp(-logit))
```

Nhãn là vi phạm khi `p` từ 0,5 trở lên. Ngưỡng này dùng chung cho cả hai bài.

Hàm mục tiêu khi fit chỉ phạt trọng số, không phạt bias:

```text
loss = 0,5 * ||w||² + tổng (sw * binary_cross_entropy_with_logits(logit, y))
```

`sw` cân bằng hai lớp: mẫu positive nhận trọng số `N / (2 * số positive)`, mẫu negative nhận `N / (2 * số negative)`, với `N` là số clip trong tập fit. Tối ưu bằng LBFGS, tối đa 40 vòng, `float64`, `w` và `b` khởi tạo bằng 0, seed 0. Bốn đại lượng `mean`, `std`, `w` và `b` được ghi vào `head.npz`. Lớp của tailgating có cùng cấu trúc, chỉ khác tập fit và file trọng số.

---

## 4. Phantom punching

### 4.1. Các tập dùng để so sánh

Các con số dưới đây không thay thế cho nhau. Mỗi tập trả lời một câu hỏi khác.

| Tập | Thành phần | Câu hỏi mà tập này trả lời |
|---|---|---|
| 48 clip, `eval-phantom.jsonl` | 12 positive, 36 negative | So các bản đầu. Không phải holdout sạch: cả 12 positive đã có trong train từ v1. |
| 136 clip, `eval-phantom-train.jsonl` | 36 positive, 100 negative | So v4 đến v11. 36 positive nằm trong train của các version đó. |
| Ngày 11/11, 1.876 clip | Toàn negative, không trùng 36 positive | Đo báo nhầm trên CCTV thật. |
| Ngày 12/11, 1.595 clip | Toàn negative | Đo một ngày chưa dùng để huấn luyện lớp vector. |

Với v4 và v5, bộ 136 clip chính là dữ liệu đã học, sau khi bỏ các bản lặp. Từ v6, 96 trong 100 negative của bộ này được thay bằng clip khác, nên phần lớn negative của bộ 136 là clip mà v6 đến v11 chưa học. 36 positive vẫn nằm trong train.

Trên bộ 48 clip, v5 đúng 44/48 và v6 đúng 32/48. Mức 12/12 positive của hai bản này là 12 clip đã học, mỗi clip lặp ba dòng. Từ v7 trở đi, bộ 48 clip không được chấm lại. Bảng so version ở mục sau dùng bộ 136 clip.

### 4.2. Mười một vòng adapter

Mỗi dòng là một lần huấn luyện mới, không phải tiếp tục checkpoint của vòng trước. Số dòng lớn hơn số clip khi một clip được lặp.

| Version | Ngày | Dòng | Clip | Cách lập dữ liệu | Loss theo epoch | Đúng / 136 | Positive | Negative |
|---|---|---:|---:|---|---|---:|---:|---:|
| v1 | 17/11 | 48 | 48 | 13 positive, 35 negative, prompt ngắn hơn | 0,131 | 100 | 5/36 | 95/100 |
| v2 | 18/11 | 48 | 48 | Cùng 48 clip, prompt hiện tại | 0,142 → 0,106 → 0,096 | 97 | 1/36 | 96/100 |
| v3 | 18/11 | 152 | 113 | Thêm 65 negative, 13 positive lặp 4 lần | 0,120 → 0,077 → 0,063 | 106 | 6/36 | 100/100 |
| v4 | 19/11 | 172 | 136 | 36 positive lặp 2 lần, 100 negative | 0,111 → 0,074 → 0,060 | 114 | 19/36 | 95/100 |
| v5 | 23/11 | 208 | 136 | 36 positive lặp 3 lần, cùng 100 negative của v4 | 0,084 → 0,052 → 0,033 | 110 | 32/36 | 78/100 |
| v6 | 23/11 | 208 | 136 | Vẫn lặp positive 3 lần, thay 96 negative | 0,092 → 0,056 → 0,040 | 86 | 35/36 | 51/100 |
| v7 | 25/11 | 136 | 136 | Bỏ lặp, mỗi clip của bộ v6 một dòng | 0,105 → 0,071 → 0,060 | 102 | 9/36 | 93/100 |
| v8 | 25/11 | 233 | 161 | Nền v6, thêm 25 negative có nhiều người | 0,090 → 0,055 → 0,038 | 123 | 30/36 | 93/100 |
| v9 | 25/11 | 246 | 168 | 6 positive mà v8 sai tăng lên 4 bản, thêm 7 negative mà v8 sai | 0,093 → 0,059 → 0,040 | 126 | 29/36 | 97/100 |
| v10 | 26/11 | 265 | 168 | 6 positive đó tăng lên 6 bản, 7 negative đó tăng lên 2 bản | 0,092 → 0,053 → 0,035 | 125 | 30/36 | 95/100 |
| v11 | 26/11 | 319 | 168 | Giữ hệ số của v9, thêm cửa sổ sau punch | 0,096 → 0,060 → 0,041 | 130 | 33/36 | 97/100 |

Loss của v1 là trung bình mười bước log đầu, vì bản đó chỉ ghi log mỗi 10 bước. Từ v2, loss là trung bình từng epoch.

Cách đọc bảng:

- Lặp positive làm mô hình nhớ clip vi phạm. v5 và v6 đạt 32/36 và 35/36 positive, đồng thời negative giảm còn 78/100 rồi 51/100.
- Bỏ lặp ở v7 đưa positive về 9/36 và đưa negative lên 93/100.
- Lặp thêm đúng các clip đang sai, như v10, không vượt v9. Một số clip v9 đã đúng bị sai lại.
- v11 là bản văn bản cao nhất trên bộ 136 clip: 130/136, tức 95,6%.

100 negative của v4 và v5 gồm 59 clip không punch và 41 clip chỉ có người vào thật. v6 thay 96 clip trong số đó. Negative mới gồm 70 clip không punch và 30 clip chỉ vào thật. v7 dùng đúng 100 negative này, mỗi clip một dòng. 25 negative thêm ở v8 lấy từ các clip đông người: 24 clip có hai người vào, một clip có ba người vào.

Ba positive mà v11 vẫn sai trên bộ 136: `punching_2.mp4`, `phantom_punching_v12.mp4`, và clip CCTV `2026-11-11_22-45-05-088661__t_1750.mp4`.

Trên 1.876 negative ngày 11/11, v11 báo nhầm 72 clip, tức 1.804/1.876 (96,2%). v9 trên cùng kiểu đo báo nhầm 215 clip. Sai chủ yếu ở trường `enter`: mô hình ghi `enter` false rồi kéo `violation` thành true, trong khi người đã vào hoặc sự kiện đó không phải một punch.

**Cửa sổ của v11.** Với mỗi clip có punch, thêm một đoạn từ 1,5 giây trước punch sớm nhất đến hết file, giữ nguyên JSON nhãn. Bỏ 75 clip không punch và 20 cửa sổ có điểm bắt đầu trước 0,4 giây. Phần thêm là 73 cửa sổ: 35 cửa sổ vi phạm và 38 cửa sổ chỉ có `enter` true. File `train-window-v9.jsonl` có 319 dòng, vẫn từ 168 clip nguồn. Adapter lưu tại `trainning/outputs/lora-qwen3vl-2b-phantom-punching-v11`.

### 4.3. Các hướng đã thử và không được giữ

| Hướng | Kết quả | Quyết định |
|---|---|---|
| Sinh dữ liệu bằng Cosmos, đổi trang phục và hướng đi | Hệ thống đã dựng, dữ liệu sinh ra chưa đủ để đưa vào train | Tạm dừng |
| Chạy suy luận negative hai lần | Negative đạt 100/100, positive giảm còn 29/36 | Không dùng làm quy tắc chấm |
| Tăng số khung hình | Mức 2 khung hình sửa được 5/10 clip mà v9 sai, nhưng trên đủ 136 clip thì thấp hơn cấu hình đang train. Mức 3 đến 5 khung hình thấp hơn nữa | Giữ 2 khung hình mỗi giây |
| Huấn luyện adapter thứ hai cho vector | Lớp tuyến tính đã giảm báo nhầm nhiều hơn vote top-5 | Giữ adapter v11, không train v12 |

### 4.4. Cách lấy vector

Cách lấy vector và vị trí layer nằm ở mục 3.3. Với phantom punching, adapter v11 được gộp vào mô hình nền, prompt là prompt lúc train, và vector là token cuối của `hidden_states[-1]`. Trước khi phân cụm hoặc vote, trừ đi vector trung bình của bộ đang dùng. Bản đã trừ trung bình là bản đưa vào cụm và vào vote. Lớp tuyến tính còn chia cho độ lệch chuẩn từng chiều, theo mục 3.4.

Trên 100 clip thử, v11 đoán sai 7 clip và cả 7 nằm trong hai cụm. 35 trên 36 positive dựng nằm tách khỏi vùng negative. `t_1750` nằm giữa vùng negative. Hàng xóm gần nhất của clip này là các clip không vi phạm. Vì vậy vote sau này vẫn gán `t_1750` là không vi phạm.

Script trích vector là `trainning/embed_lora_clusters.py`. Vector ngày 11/11 nằm ở `trainning/outputs/v4-neg1876-lora-v11/embeddings.npz`. Vector ngày 12/11 nằm ở `trainning/outputs/v11-vote-12-11/embeddings.npz`.

### 4.5. Vote top-5

Vote không huấn luyện thêm. Thư viện so sánh gồm 168 clip đầy đủ trong `train-window-v9.jsonl`: 36 positive và 132 negative. Các cửa sổ cắt thêm không vào thư viện. Nếu clip đang chấm có trong thư viện, clip đó bị loại khỏi danh sách láng giềng của chính nó.

Sau khi trừ vector trung bình, lấy năm clip gần nhất theo cosine. Cosine âm được đưa về 0, rồi cộng trọng số theo hai nhãn. Độ cách biệt bằng `|trọng số positive − trọng số negative| / tổng hai trọng số`. Độ cách biệt từ **0,6** trở lên thì lấy nhãn của vote. Dưới 0,6 thì giữ `violation` do v11 sinh ra.

Ngưỡng này được chọn sau khi thử k bằng 1, 3, 5, 7 và 11, cùng ngưỡng từ 0 đến 0,9, trên 1.876 negative, rồi kiểm tra lại 36 positive.

| Quy tắc | Negative còn sai trên 1.876 clip | Báo nhầm mới so với văn bản | Positive |
|---|---:|---:|---:|
| v11, không vote | 72 | — | 33/36 |
| Top-3, ngưỡng 0,4 | 29 | 1 | 35/36 |
| Top-5, ngưỡng 0,5 | 35 | 5 | 35/36 |
| Top-5, ngưỡng 0,6 | 33 | 0 | 35/36 |
| Top-5, ngưỡng 0,7 | 54 | — | — |

Top-3 với ngưỡng 0,4 còn ít lỗi hơn bốn clip, nhưng đổi một negative mà văn bản đang đúng thành vi phạm. Top-5 với ngưỡng 0,5 thêm năm báo nhầm. Ngưỡng 0,6 không thêm báo nhầm nào trên ngày 11/11, nên được chọn.

Vote sửa hai positive mà văn bản bỏ sót: `punching_2.mp4` và `phantom_punching_v12.mp4`. Năm láng giềng của hai clip này đều là clip vi phạm, độ cách biệt bằng 1. `t_1750` vẫn sai: độ cách biệt cũng bằng 1, nhưng năm láng giềng đều là negative. 33 positive còn lại vốn đã đúng ở văn bản và vote không đổi. Cả 36 positive đều có trong thư viện, nên hai clip được sửa là do nằm gần các clip vi phạm đã học.

Trên ngày 11/11, gồm 36 positive và 1.876 negative:

| | Positive | Negative | Tổng |
|---|---:|---:|---:|
| Văn bản v11 | 33/36 (91,7%) | 1.804/1.876 (96,2%) | 1.837/1.912 (96,1%) |
| Vote top-5, ngưỡng 0,6 | 35/36 (97,2%) | 1.843/1.876 (98,2%) | 1.878/1.912 (98,2%) |

Ngày 12/11 có 1.595 clip, không có vi phạm. Số dưới đây lấy từ `trainning/outputs/v11-vote-12-11/summary.json`.

| | Đúng | Số clip bị gọi là vi phạm |
|---|---:|---:|
| Văn bản v11 | 1.511/1.595 (94,7%) | 84 |
| Sau vote | 1.551/1.595 (97,2%) | 44 |

Vote loại 44 cảnh báo của văn bản và thêm 4 cảnh báo. Bốn clip thêm đều thuộc camera 30. Phân theo camera trong báo cáo ngày: camera 28 có 903 clip, văn bản báo 29, sửa 18, sửa nhầm 0. Camera 30 có 692 clip, văn bản báo 55, sửa 27, sửa nhầm 4. Tổng cột còn lại của bảng camera là 43, ít hơn file summary một clip. Khi đối chiếu, dùng file summary.

### 4.6. Lớp tuyến tính trên vector v11

Cấu trúc lớp là một phép nhân tuyến tính rồi logistic, mô tả ở mục 3.4. Không có layer ẩn, không dùng cosine và không dùng top-k. Lần fit phantom punching chạy trên CPU khoảng 48 giây. Script là `trainning/train_vector_head.py`. Kết quả nằm ở `trainning/outputs/vector-head-holdout/`.

Seed 0 giữ 8 positive và 200 negative ngày 11/11 làm holdout. Phần fit còn 28 positive và 1.676 negative. Positive không bị lặp.

| Tập | Positive | Negative |
|---|---:|---:|
| Fit, 28 + 1.676 | 28/28 | 1.676/1.676 |
| Holdout, 8 + 200 | 8/8 | 200/200 |

Xác suất của 8 positive holdout đi từ 0,988 (`phantom_punching_v14.mp4`) đến 1. Negative holdout cao nhất là 0,023. Cả 36 positive cũ đều trên 0,5. Ba clip mà văn bản từng bỏ sót nằm trong 28 clip đã fit, không nằm trong holdout.

Bảng dưới đây đếm số clip được gán đúng. Ngày 11/11 và ngày 12/11 trong bảng đều không có vi phạm.

| Tập | Số clip | Văn bản v11 | Vote top-5, ngưỡng 0,6 | Lớp vector |
|---|---:|---:|---:|---:|
| Ngày 11/11, toàn bộ negative | 1.876 | 1.804/1.876 (96,2%) | 1.843/1.876 (98,2%) | 1.876/1.876 |
| Ngày 11/11, holdout negative | 200 | 185/200 (92,5%) | 193/200 (96,5%) | 200/200 |
| Ngày 12/11 | 1.595 | 1.511/1.595 (94,7%) | 1.551/1.595 (97,2%) | 1.595/1.595 |

Lớp vector loại toàn bộ báo nhầm của văn bản trên cả hai ngày và không thêm clip nào. Xác suất cao nhất ngày 11/11 là 0,034. Ngày 12/11 cao nhất là 0,456, tại `camera30/2026-11-12_08-45-01-792030__t_2880.mp4`, vẫn dưới 0,5. Trung vị xác suất của 84 clip mà văn bản gọi là vi phạm trên ngày 12/11 là 0,0004.

### 4.7. Giới hạn của phép đo

- 1.676 negative ngày 11/11 đã nằm trong tập fit. Phần negative chưa học là 200 clip holdout và 1.595 clip ngày 12/11. Cả hai phần đều có xác suất dưới 0,5.
- 28 trên 36 positive đã nằm trong tập fit, gồm ba clip mà văn bản từng bỏ sót. Tám positive holdout là các clip mà văn bản vốn đã đúng.
- Chưa có positive CCTV của một ngày mới. Trên một ngày thực sự không có vi phạm, một quy tắc luôn trả lời không vi phạm cũng đúng toàn bộ ngày đó. Lớp vector không phải quy tắc đó, vì 36 positive cũ đều trên 0,5. Điều này chưa được kiểm trên positive chưa từng xuất hiện trong tập fit.
- `t_1750` là positive CCTV thật duy nhất trong bộ 36 và nằm trong vùng vector của negative. Vote gán sai. Lớp vector gán đúng vì clip này đã nằm trong 28 clip fit.

---

## 5. Tailgating

### 5.1. Pipeline phát hiện và theo vết

Trước khi tinh chỉnh mô hình thị giác–ngôn ngữ, đã thử một pipeline hình học.

- YOLO và ByteTrack, với `persist` bật, giữ một định danh cho mỗi người.
- Điểm chân là trung điểm cạnh dưới của hộp. Vùng khe được kiểm tra trước vùng sảnh và vùng văn phòng, nên chân đứng trong khe không bị tính là sàn.
- Trạng thái cánh kính lấy từ độ mạnh cạnh trong vùng cắt của cánh. Cánh đóng còn cạnh kính. Cánh mở chủ yếu còn sàn. Nếu người đứng che cánh, hệ thống giữ trạng thái của frame trước, vì thân người dễ bị nhận thành cạnh kính.
- Một vùng mới chỉ được nhận khi giữ đủ hai frame. Mỗi lần cánh chuyển từ đóng sang mở và giữ mở hai frame, số lần mở tăng một.
- Một lượt qua cổng là sảnh, rồi khe, rồi văn phòng, hoặc chiều ngược lại. Người quay lại phía xuất phát, hoặc clip kết thúc khi người còn đứng trong khe, thì không tính là một lượt.
- Hai hộp cùng khe và có IoU từ 0,3 được mở một cửa sổ che khuất, bắt đầu từ hai giây trước thời điểm chồng hộp. Qwen3-VL-2B chỉ được hỏi cửa sổ đó, và chỉ khi bật cờ hỏi mô hình. Mô hình trả về người thứ hai và khe. Người thứ hai chỉ được thêm khi mô hình xác nhận đúng khe đã vẽ.
- Vi phạm khi hai định danh khác nhau, cùng khe, cùng chiều, cùng một lần mở cánh, và cách nhau tối đa hai giây.

Pipeline cho kết quả ổn trên clip dễ: không quá ba người, lộ trình rõ, ít che khuất. Khi người che nhau, bộ theo vết mất định danh, và sai định danh kéo theo sai chiều đi. Hướng này không được tiếp tục. Định nghĩa vi phạm ở trên được chuyển thành prompt và nhãn JSON của mô hình thị giác–ngôn ngữ.

### 5.2. Các vòng văn bản trước adapter đang triển khai

Bộ review ở giai đoạn này có 290 clip: 12 positive và 278 negative, rút từ 404 clip đã gán cụm.

**v7.** Tập train có 317 clip, ghi ở `data/train-v7.jsonl`. 12 positive được lặp ba lần, thành 341 dòng. Tập đánh giá có 87 clip.

| Nhóm đánh giá | v6 báo nhầm | v7 báo nhầm |
|---|---:|---:|
| 24 clip mà cả hai bản chưa học | 0 | 0 |
| 63 clip mà chỉ v6 đã học | 6 | 3 |

v7 phát hiện 11/12 vi phạm trên các clip nó đã học và vẫn bỏ sót một clip. Lỗi chính là đếm thừa người. Trên 87 clip đánh giá, 6 trên 29 clip cụm `p1_out` bị đọc thành hai người đi ra. Ba lần báo nhầm còn lại cũng đến từ kiểu lỗi này.

**Bản huấn luyện 234 clip**, trong đó có 12 positive, đánh giá trên 56 clip còn lại của bộ 290. Độ chính xác vi phạm là 0,9464: 53 negative đúng, 3 báo nhầm. Tập đánh giá này không có positive. Mô hình thêm người không có trong clip, và gán hướng đi ra cho người chỉ đứng sát phía trong cổng.

**Bản huấn luyện trên đủ 290 clip**, 12 positive không lặp, rồi chấm lại đúng 290 clip đã học. Độ chính xác vi phạm là 0,8655: 12/12 positive đúng, 39 báo nhầm, 239 negative đúng. Khi rà lỗi:

| Số clip | Hiện tượng |
|---:|---|
| 18 | Thêm người không có trong clip |
| 14 | Thêm hướng đi: người còn trong cổng nhưng bị ghi là đã rời cổng. Hai người ở hai cổng bị đọc thành một cổng |
| 4 | Hành động ở giây thứ 10, người chưa qua cổng, vẫn bị ghi là đã qua |
| 6 | Hai người cách nhau hơn 2 giây vẫn bị gán `violation` true |

Các xử lý được đề xuất sau vòng này là lặp positive, tăng hoặc giảm độ phân giải, cắt vùng quanh cổng, và chọn negative đại diện cho từng cụm. Adapter thực sự đang triển khai là bản ở mục 5.3, không phải bản chấm lại trên 290 clip.

### 5.3. Adapter tailgate-v8

Thư mục adapter là `trainning/outputs/lora-qwen3vl-2b-tailgate-v8`. Cấu hình huấn luyện giống mục 3.1. `train_args.json` ghi dữ liệu là `data/train-v8.jsonl`. File này sau đó bị bộ phantom punching ghi đè. Run còn 99 bước tối ưu, ba epoch, batch 4 và tích lũy gradient 2, nên dữ liệu lúc train nằm trong khoảng 257 đến 264 dòng. File tailgating còn lại gần nhất là `unsloth-fine-tune-v4.jsonl`, 256 dòng, cùng prompt.

| | Số dòng | Số clip |
|---|---:|---:|
| Positive | 39 | 12, trong đó 9 clip lặp 3 lần và 3 clip lặp 4 lần |
| Negative | 217 | 217 |
| Tổng | 256 | 229 |

Ba clip lặp bốn lần là `tail_gating_v2.mp4`, `tailGating_2.mp4` và `tail_gating_v4.mp4`. Log được ghi mỗi 10 bước, không còn loss từng bước. Trung bình ba cửa sổ mười bước cuối của mỗi epoch là 0,091, rồi 0,055, rồi 0,045.

Khi chấm văn bản, mô hình được gọi với tên `tailgate-v8`, temperature bằng 0. Vector lấy cùng cách với phantom punching: hidden state của token cuối, layer cuối, cùng prompt. Script là `trainning/eval_tailgate_v8.py`.

### 5.4. Kết quả văn bản

Sau khi số positive tăng lên 25 clip, văn bản đúng **20/25 (80%)**. Kết quả ngày 11/11 và ngày 12/11 không đổi so với lần chấm 12 positive, vì hai ngày đó là tập negative.

| Tập | Đúng | Số clip bị gọi là vi phạm |
|---|---:|---:|
| Positive | 20/25 | 20 |
| Ngày 11/11 | 1.850/1.877 (98,6%) | 27 |
| Ngày 12/11 | 2.271/2.293 (99,0%) | 22 |
| Tổng | 4.141/4.195 (98,7%) | 69 |

Năm positive bị văn bản gán false:

- `tail_gating_v2.mp4`, văn bản ghi một pass chiều ra
- `tailGating_3.mp4`
- `tailGating_7.mp4`
- `tail_1.mp4`
- `tail_gating_v6.mp4`

22 báo nhầm ngày 12/11 gồm 15 clip camera 30 và 7 clip camera 28. `t_1750` được văn bản gán không vi phạm, đúng với nhãn tailgating của clip này.

Với 12 positive ban đầu, văn bản đúng 11/12. Clip sai duy nhất cũng là `tail_gating_v2.mp4`. Trong 13 clip thêm sau đó, văn bản đúng 9/13.

### 5.5. Lớp vector của tailgate-v8

Cấu trúc giống mục 3.4: chuẩn hóa trung bình và độ lệch chuẩn trên tập fit, một trọng số 2.048 chiều, một bias, hàm logistic, ngưỡng 0,5. Adapter không bị sửa.

Lần fit khi mới có 12 positive không đủ để kết luận. Nếu giữ 8 positive và 200 negative ra holdout, phần fit chỉ còn 4 positive trong không gian 2.048 chiều. Bốn vector quá ít để phân biệt một lớp đã học cấu trúc với một lớp chỉ ghi nhớ. Khi đã có 25 positive, holdout vẫn là 8 positive và 200 negative, phần fit là **17 positive và 1.677 negative**. Seed 0 xáo lại trên 25 tên, không giữ nguyên tám clip holdout cũ.

Lần seed 0 đạt 17/17 và 1.677/1.677 trên tập fit, 8/8 và 200/200 trên holdout, 1.877/1.877 trên ngày 11/11, và 2.293/2.293 trên ngày 12/11. Năm clip văn bản sai đều rơi vào 17 clip đã fit, nên holdout positive của lần này không kiểm tra được các clip văn bản đang sai.

Năm clip đó sau đó được chuyển vào holdout. Năm clip rời holdout để đưa vào fit là `tail_gating_v3.mp4`, `tailGating_2.mp4`, `tailGating_8.mp4`, `tailGating_9.mp4` và `tail_gating_v8.mp4`. Ba positive còn lại của holdout cũ là `Tailgating_3.mp4`, `tail_gating_v7.mp4` và `tailGating_4.mp4`. Kết quả nằm ở `trainning/outputs/tailgate-v8/summary-swap5.json`. Bản seed 0 trong `summary.json` không bị ghi đè.

| Tập | Positive | Negative |
|---|---:|---:|
| Fit, 17 + 1.677 | 17/17 | 1.677/1.677 |
| Holdout, 8 + 200 | 7/8 | 200/200 |
| Ngày 11/11, toàn bộ | — | 1.877/1.877 |
| Ngày 12/11 | — | 2.293/2.293 |

Holdout bỏ sót `tail_gating_v2.mp4`, xác suất **0,043**. Bốn clip văn bản sai còn lại vẫn có xác suất **1**, dù không nằm trong tập fit: `tailGating_3.mp4`, `tailGating_7.mp4`, `tail_1.mp4` và `tail_gating_v6.mp4`. Trên tám positive của holdout này, văn bản đúng 3/8 và lớp vector đúng 7/8.

Không có clip negative nào vượt 0,5. Xác suất cao nhất ngày 11/11 là 0,056. Ngày 12/11 cao nhất là 0,129, tại `2026-11-12_07-44-58-653030__t_1010.mp4`. Lớp vector loại 27 báo nhầm ngày 11/11 và 22 báo nhầm ngày 12/11, không thêm clip nào.

1.677 negative ngày 11/11 nằm trong tập fit. Phần negative chưa học là 200 clip holdout và 2.293 clip ngày 12/11.

### 5.6. Giới hạn của phép đo

- Văn bản vẫn thêm người hoặc thêm hướng đi trên một số clip. Đó là nguồn của 27 và 22 báo nhầm trước khi áp dụng lớp vector.
- Lớp vector đưa bốn trong năm clip văn bản bỏ sót lên trên 0,5 mà không cần fit các clip đó. `tail_gating_v2.mp4` vẫn dưới ngưỡng. Đây cũng là clip văn bản sai từ bộ 12 positive đầu tiên.
- Chưa có positive tailgating lấy từ một ngày CCTV mới. 25 positive hiện có là clip dựng.
- Các cụm hiếm ở mục 2.3 vẫn ít mẫu. Clip positive mới nên ưu tiên các kiểu chưa có: hai người ngược chiều bị đọc nhầm, từ ba người trở lên, và hai người cách nhau sát ngưỡng 2 giây.

---

## 6. Quy trình chấm một clip

![Quy trình chấm một clip: văn bản và lớp vector](images/06-quy-trinh-cham.png)

Vote top-5 với ngưỡng 0,6 là quy tắc trung gian của phantom punching, dùng trước khi có lớp vector. Trên ngày 11/11 và ngày 12/11, lớp vector loại nhiều báo nhầm hơn vote và không thêm clip. Vote vẫn có ích khi cần xem một clip đang nằm gần clip nào trong thư viện.

Ngày 02/12 đang được cắt clip và đưa qua cùng quy tắc văn bản cộng lớp vector, để tìm ứng viên review. Các clip này chưa có nhãn người, nên chưa được tính vào các bảng độ chính xác ở trên.

---

## 7. Việc còn lại

1. Thu thêm clip vi phạm của cả hai bài, ưu tiên CCTV không dựng. Bộ positive hiện tại gần như toàn clip dựng. Positive CCTV duy nhất của phantom punching trong bộ 36 là `t_1750`, và clip này nằm trong vùng vector của negative.
2. Giữ clip mới ngoài tập fit của lớp vector. Nếu đưa toàn bộ vào tập fit rồi chấm lại, độ chính xác trên tập đó không còn là phép đo khả năng khái quát.
3. Rút ngắn lượt forward lấy vector. Hiện mỗi clip phải chạy riêng, vì lượt sinh văn bản không trả vector.
4. Với tailgating, khi thu clip mới, tiếp tục để `tail_gating_v2.mp4` và các clip văn bản đang sai nằm ngoài tập fit, nhằm đo lớp vector trên mẫu chưa học.

---

## 8. Tài liệu và mã nguồn

Cột "Lệnh refactor" là lệnh tương ứng trong package `vision_guard/`, chạy bằng `python -m vision_guard <lệnh>` từ thư mục `vision_guard/`. Script gốc trong `trainning/` vẫn giữ nguyên. Hai bên cho cùng kết quả trên bộ test chung.

| Nội dung | Đường dẫn | Lệnh refactor |
|---|---|---|
| Ghi chép số liệu phantom punching | `trainning/notes/phantom-punching.md` | |
| Ghi chép số liệu tailgating | `trainning/notes/tailgating-v8.md` | |
| Huấn luyện adapter | `trainning/main.py` | `train` |
| Dựng JSONL và gắn prompt | `trainning/build_data.py` | `build-data` |
| Dựng bộ đánh giá phantom punching | `trainning/build_eval.py` | `build-eval` |
| Cắt cửa sổ punch cho v11 | `trainning/build_punch_windows.py` | `punch-windows` |
| Chấm văn bản phantom punching | `trainning/eval_phantom.py` | `eval-phantom` |
| Prompt phantom punching | `trainning/prompts/phantom-punching-system.txt` | |
| Prompt tailgating | `trainning/prompts/tailgating-system.txt` | |
| Adapter phantom punching | `trainning/outputs/lora-qwen3vl-2b-phantom-punching-v11` | |
| Adapter tailgating | `trainning/outputs/lora-qwen3vl-2b-tailgate-v8` | |
| Trích vector | `trainning/embed_lora_clusters.py` | `embed` |
| Vote ngày 11/11 | `trainning/vote_neg1876.py` | Chỉ có ở `trainning/` |
| Ước lượng lớp vector | `trainning/train_vector_head.py` | `train-head` |
| Lớp vector phantom punching | `trainning/outputs/vector-head-holdout/` | |
| Chấm và lớp vector tailgating | `trainning/eval_tailgate_v8.py`, `trainning/outputs/tailgate-v8/` | `eval-tailgate text`, `embed`, `head` |
| Ghép văn bản và lớp vector cho ngày mới | `trainning/combine_filter.py` | `combine text`, `combine join` |
| Chấm chỉ bằng lớp vector | `trainning/infer_filter_head.py` | `infer-head` |
| Gán nhãn clip để review | `trainning/build_phantom_review.py` | `phantom-review` |
| Giao diện review | `trainning/review.py` | `review phantom`, `review tailgate` |
| Máy chủ vLLM | `serve/start.sh`, `serve/stop.sh` | |

---

## 9. Chạy lại pipeline

Repo không chứa dữ liệu và kết quả: `trainning/raw-data/`, `trainning/data/`, `trainning/outputs/` và các file review chỉ nằm trên máy train. Muốn chạy lại thì chép các thư mục đó về đúng vị trí, hoặc đặt biến `VISION_GUARD_ROOT` trỏ tới bản checkout có chúng.

Cài đặt, cách chạy test và từng bước từ dựng dữ liệu, huấn luyện, phục vụ adapter, chấm văn bản, trích vector, fit lớp vector, đến chấm một ngày mới và review nằm ở [`vision_guard/README.md`](../vision_guard/README.md). Bố cục module và các khác biệt nhỏ so với script gốc nằm ở [`vision_guard/docs/architecture.md`](../vision_guard/docs/architecture.md).
