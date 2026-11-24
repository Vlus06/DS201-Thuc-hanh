# Lab 4: Encoder–Decoder và Attention cho dịch máy

- `baocao/baocao.pdf`: báo cáo (mã nguồn LaTeX ở `baocao/baocao.tex`, hình ở `baocao/figures/`).
- `Lab4_BaiLam.ipynb`: notebook bài làm đã chạy, giữ nguyên output.

Ba mô hình dịch Anh → Việt trên small-PhoMT, encoder và decoder mỗi bên 3 lớp LSTM, hidden size 256, tối ưu bằng Adam, đánh giá bằng ROUGE-L:

- Bài 1: Encoder–Decoder không attention.
- Bài 2: decoder có Bahdanau attention.
- Bài 3: decoder có Luong attention (global, general, input-feeding).

## Chạy lại

Notebook chạy trên Kaggle (GPU). Ba tệp `small-train.json`, `small-dev.json`, `small-test.json` được tải tự động từ thư mục dữ liệu của đề và kiểm tra SHA-256; dữ liệu không được đưa lên repo.

## Kết quả trên tập test

| Mô hình | Tham số | ROUGE-L dev | ROUGE-L test | BLEU test | Giây/epoch |
|---|---|---|---|---|---|
| Không attention | 7,500,963 | 0.2298 | 0.2346 | 2.61 | 64.9 |
| Bahdanau | 8,025,763 | 0.2975 | 0.3138 | 5.83 | 103.2 |
| Luong | 7,959,971 | 0.2905 | 0.3054 | 5.52 | 94.1 |
