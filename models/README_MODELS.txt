ĐẶT CÁC THƯ MỤC best_model ĐÃ TRAIN TỪ GOOGLE DRIVE VÀO ĐÂY:

models/
├── deberta_sentence/      <- chép nội dung outputs/sent_deberta_nli_full/best_model/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json / spm.model
│   └── threshold.json (tùy chọn)
├── bert_baseline/         <- chép nội dung outputs/sent_bert_full/best_model/
│   ├── config.json
│   ├── model.safetensors
│   └── tokenizer.json / vocab.txt
├── deberta_token/         <- chép nội dung outputs/token_deberta_full/best_model/ (Thành viên 3)
│   ├── config.json
│   ├── model.safetensors
│   └── tokenizer.json / spm.model
└── evaluation_summary.json <- (tùy chọn) file kết quả từ evaluate.py để tự động nạp ngưỡng tối ưu

Lưu ý:
- Hệ thống vẫn chạy bình thường nếu bạn mới có 1 hoặc 2 mô hình (giao diện sẽ tự ẩn tùy chọn chưa có).
- Không cần kết nối Internet sau khi đã chép đủ thư mục mô hình về đây.
