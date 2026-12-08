# Lab 5: Transformer Encoder cho phân loại và gán nhãn chuỗi

- `baocao/baocao.pdf`: báo cáo.
- `Lab5-ThucHanh.ipynb`: phần thực hành trên lớp.
- `Lab5-PhanC.ipynb`: Bài 1, Bài 2 và Bài 3a.
- `Lab5-Bai3b-BiLSTM.ipynb`: Bài 3b, so sánh với BiLSTM của Lab 3.

Transformer Encoder 3 lớp, d_model 256, 8 head, d_ff 1024, tối ưu bằng AdamW:

- Bài 1: phân loại domain bình luận trên UIT-ViOCD, đánh giá bằng macro-F1.
- Bài 2: nhận dạng thực thể trên PhoNER_COVID19, đánh giá bằng F1 theo thực thể.
- Bài 3a: bỏ positional encoding.
- Bài 3b: BiLSTM 5 lớp trên cùng dữ liệu PhoNER.

## Chạy lại

Notebook chạy trên Kaggle (GPU). Dữ liệu được tải tự động và kiểm tra SHA-256; dữ liệu không được đưa lên repo.

## Kết quả

| Bài | Độ đo | F1 dev | F1 test | Tham số | Giây/epoch |
|---|---|---|---|---|---|
| 1. Phân loại domain | macro-F1 | 0.8530 | 0.8736 | 3,076,612 | 3.3 |
| 2. NER | F1 thực thể | 0.6723 | 0.6641 | 2,985,493 | 3.4 |
| 3a. Domain, không PE | macro-F1 | 0.8628 | 0.8768 | 3,076,612 | 3.5 |
| 3a. NER, không PE | F1 thực thể | 0.6750 | 0.6645 | 2,985,493 | 3.4 |
| 3b. BiLSTM, chữ thường | F1 thực thể | 0.8998 | 0.8924 | 8,177,197 | 6.5 |
| 3b. BiLSTM, giữ chữ hoa | F1 thực thể | 0.9037 | 0.8913 | 8,305,297 | 6.7 |
