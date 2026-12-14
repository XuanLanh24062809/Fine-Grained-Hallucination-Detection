# Verity — Hệ thống Demo Phát hiện Ảo giác 2 Giai đoạn (Local VS Code)

Hệ thống demo chạy **100% offline** trên VS Code bằng **FastAPI + HTML/CSS/JS thuần**, tích hợp:
- **Giai đoạn 1 (Sentence-level Gating):** `DeBERTa-v3-NLI Task-Aware + BM25` kết hợp `BERT-base Baseline` (Ensemble).
- **Giai đoạn 2 (Token-level Span Detection):** `DeBERTa-v3` khoanh vùng cụm từ bịa đặt + Gap Bridging (<= 2 ký tự).
- **BM25 Evidence Viewer:** Hiển thị trực tiếp 3 đoạn bằng chứng gốc kèm tô nổi từ khóa trùng khớp.
- **PDF Audit & Highlight (Offline Kiểu 2):** Hỗ trợ cả 3 chế độ `2A` (Abstract vs. Body), `2B` (Chia trang / tự tách `APPENDIX`), `2C` (2 file PDF), bôi đỏ 2 bước chống tô nhầm (**Sentence Clipping**) và xuất file `checked_output.pdf`.

---

## 1. Cấu trúc thư mục

```text
verity_hallucination_audit/
├── app.py                   # Server FastAPI & các API endpoint
├── config.py                # Đường dẫn model, ngưỡng mặc định, preset mẫu
├── pipeline.py              # Tách câu, BM25, suy luận Giai đoạn 1 (FP32) & Giai đoạn 2
├── pdf_service.py           # Đọc PDF (PyMuPDF), tách vùng 2A/2B/2C, tô đỏ 2 bước
├── generate_demo_pdfs.py    # Script tạo lại bộ PDF mẫu hoặc trích từ RAGTruth test_sent.jsonl
├── static/
│   └── index.html           # Giao diện Verity (đã sửa đủ lỗi logic & UX)
├── models/                  # Chép các thư mục best_model từ Google Drive vào đây
├── demo_pdfs/               # 4 file PDF mẫu dựng sẵn để test ngay
├── .vscode/launch.json      # Cấu hình bấm F5 chạy trực tiếp trong VS Code
└── requirements.txt
```

---

## 2. Cài đặt nhanh trong VS Code

### Bước 1: Tạo môi trường ảo & cài thư viện
Mở thư mục `verity_hallucination_audit` trong VS Code, mở Terminal và chạy:

```bash
python -m venv .venv

# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Ubuntu / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

> **Lưu ý nếu dùng GPU NVIDIA (CUDA):** Cài `torch` bản CUDA khớp driver máy (ví dụ `pip install torch --index-url https://download.pytorch.org/whl/cu121`) trước khi cài `requirements.txt` để tốc độ suy luận đạt ~1–2 giây/đoạn.

### Bước 2: Chép mô hình đã train vào `models/`
Xem hướng dẫn trong `models/README_MODELS.txt`:
- `models/deberta_sentence/` ← `outputs/sent_deberta_nli_full/best_model/`
- `models/bert_baseline/` ← `outputs/sent_bert_full/best_model/`
- `models/deberta_token/` ← `outputs/token_deberta_full/best_model/`
- *(Tùy chọn)* `evaluation_summary.json` từ `evaluate.py` để tự động nạp ngưỡng tối ưu.

> **Lưu ý cho nhánh Token-level (Thành viên 3):** Mặc định `config.py` đặt `TOKEN_INPUT_ORDER = "context_first"` (`(context, sentence)`). Nếu Thành viên 3 train theo thứ tự `(sentence, context)`, chỉ cần đổi biến này thành `"sentence_first"` trong `config.py`.

### Bước 3: Chạy server & mở giao diện
Chạy trong Terminal (hoặc nhấn **F5** trong VS Code):

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Sau đó mở trình duyệt tại: **http://127.0.0.1:8000**  
Giao diện sẽ tự động kết nối vào backend (`LIVE · FastAPI Local`) và hiển thị trạng thái GPU cùng 3 mô hình trên thanh tiêu đề.

---

## 3. Bộ file PDF mẫu có sẵn trong `demo_pdfs/`

| File trong `demo_pdfs/` | Chế độ test | Cách chọn trên Tab 2 |
| :--- | :---: | :--- |
| `demo_2A_2B_summary_greengrid.pdf` | **Mode 2A** hoặc **Mode 2B** | Mode 2A tải thẳng; hoặc Mode 2B tick *Tự động tách* (hay nhập Trang `1` / Nguồn `2-3`) |
| `demo_2B_qa_coastal_study.pdf` | **Mode 2B (`QA`)** | Chọn tác vụ `QA`, tick *Tự động tách* (hoặc nhập Trang `1` / Nguồn `2`) |
| `demo_2C_data2txt_source.pdf` + `demo_2C_data2txt_target.pdf` | **Mode 2C (`Data2txt`)** | Chọn tác vụ `Data2txt`, tải 2 file vào đúng ô `Source PDF` và `Target PDF` |

Muốn sinh thêm PDF lấy trực tiếp từ dữ liệu thật tập Test của RAGTruth:
```bash
python generate_demo_pdfs.py --ragtruth_test path/to/test_sent.jsonl
```

# Verity — Fine-Grained Hallucination Detection

Hệ thống kiểm tra và phát hiện ảo giác (hallucination detection) đa tác vụ (**QA**, **Summary**, **Data2txt**) ở mức câu và mức token (span-level), hỗ trợ đối chiếu bằng chứng BM25 và chú thích trực tiếp trên tài liệu PDF.

## Cấu trúc thư mục

```text
Fine-Grained-Hallucination-Detection/
├── app.py                  # FastAPI web server
├── config.py               # Cấu hình đường dẫn và ngưỡng mặc định
├── pipeline.py             # Pipeline suy luận (BM25 + BERT/DeBERTa)
├── pdf_service.py          # Xử lý đọc và bôi đỏ span trên PDF (PyMuPDF)
├── download_models.py      # Script tải trọng số mô hình từ Hugging Face Hub
├── requirements.txt        # Danh sách thư viện Python
├── demo_pdfs/              # Tài liệu PDF mẫu để kiểm thử
├── static/                 # Giao diện web (HTML/CSS/JS)
└── models/                 # Thư mục lưu trọng số mô hình & calibration.json
```

## Cài đặt và chạy ứng dụng (Local Setup)

### 1. Tải mã nguồn từ GitHub
```bash
git clone [https://github.com/XuanLanh24062809/Fine-Grained-Hallucination-Detection.git](https://github.com/XuanLanh24062809/Fine-Grained-Hallucination-Detection.git)
cd Fine-Grained-Hallucination-Detection
```

### 2. Tạo môi trường ảo và cài đặt thư viện
```bash
python -m venv .venv

# Kích hoạt trên Windows (PowerShell):
.venv\Scripts\Activate.ps1

# Kích hoạt trên macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```
*(Nếu môi trường báo thiếu gói ngôn ngữ spaCy, chạy thêm: `python -m spacy download en_core_web_sm`)*

### 3. Tải trọng số mô hình
Chạy script sau để tự động tải 3 bộ mô hình (`bert_baseline`, `deberta_sentence`, `deberta_token`) từ Hugging Face Hub vào thư mục `models/`:
```bash
python download_models.py
```

### 4. Khởi chạy Web Demo
```bash
python app.py
```
Sau khi server khởi động, mở trình duyệt và truy cập địa chỉ: `http://127.0.0.1:8000`