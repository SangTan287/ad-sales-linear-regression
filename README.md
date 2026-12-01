# Bài tập E-learning 4 - Linear Regression (Nhóm 2)

**Môn học:** Kỹ thuật phần mềm và ứng dụng — Trường Đại học Giao thông Vận tải TP. Hồ Chí Minh (UTH)  
**Tập dữ liệu:** `data/advertising.csv` (200 mẫu: `TV`, `Radio`, `Newspaper` → `Sales`)

## Thành viên Nhóm 2

| STT | Họ và tên sinh viên | Mã số sinh viên | Vai trò |
| :---: | :--- | :---: | :---: |
| 1 | **Nguyễn Bảo Chấn** | `051207019943` | **Nhóm trưởng** |
| 2 | Đỗ Hải Nam Phương | `079207040231` | Thành viên |
| 3 | Lê Đức Mỹ Nghĩa | `051207019756` | Thành viên |
| 4 | Tô Công Lực | `058206001923` | Thành viên |
| 5 | Lê Trường Tuấn Tú | | Thành viên |
| 6 | Nguyễn Quốc Tấn Sang | `042207014350` | Thành viên |

## Cách chạy chương trình

```bash
python3 main.py
```

## Tóm tắt kết quả (Tập kiểm tra — 20%, 40 mẫu)

- **Pipeline:** Batch Gradient Descent (1000 lần lặp, `lr = 0.01`, chuẩn hóa Z-score theo tập Train)
- **Phương trình hồi quy:** `Sales = 0.0545*TV + 0.1009*Radio + 0.0044*Newspaper + 4.7137`
- **MSE:** `2.9085`
- **RMSE:** `1.7054`
- **R²:** `0.9059` (`90.59%`)
