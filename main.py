import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


# ============================================================
# BƯỚC 1: ĐỌC DỮ LIỆU VÀ CHIA TẬP TRAIN / TEST TỈ LỆ 8:2
# ============================================================
df = pd.read_csv("data/advertising.csv")

features = ["TV", "Radio", "Newspaper"]
X = df[features].values
y = df["Sales"].values

# Chia dữ liệu: 80% huấn luyện (160 mẫu), 20% kiểm tra (40 mẫu)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Chuẩn hóa đặc trưng (Z-score) dựa trên tập Train để Gradient Descent hội tụ tốt
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
X_train_scaled = (X_train - mean) / std
X_test_scaled = (X_test - mean) / std

print("=== 1. THÔNG TIN DỮ LIỆU ADVERTISING ===")
print(f"Tổng số mẫu     : {len(df)}")
print(f"Tập huấn luyện  : {len(X_train)} mẫu (80%)")
print(f"Tập kiểm tra    : {len(X_test)} mẫu (20%)")
print(f"Các đặc trưng   : {features} -> Mục tiêu: Sales\n")


# ============================================================
# BƯỚC 2: CÁC HÀM TRONG PIPELINE LINEAR REGRESSION (GRADIENT DESCENT)
# ============================================================
def predict(X, w, b):
    """Tính giá trị dự đoán y_hat = X * w + b"""
    return np.dot(X, w) + b


def compute_loss(y_hat, y):
    """Tính hàm chi phí J(w, b) = (1 / 2m) * sum((y_hat - y)^2)"""
    m = len(y)
    return (1 / (2 * m)) * np.sum((y_hat - y) ** 2)


def compute_gradient(y_hat, y, X):
    """Tính đạo hàm riêng dw, db theo Batch Gradient Descent"""
    m = len(y)
    error = y_hat - y
    dw = (1 / m) * np.dot(X.T, error)
    db = (1 / m) * np.sum(error)
    return dw, db


def update_weight(w, b, dw, db, lr):
    """Cập nhật đồng thời trọng số w và hệ số chặn b"""
    new_w = w - lr * dw
    new_b = b - lr * db
    return new_w, new_b


# ============================================================
# BƯỚC 3: PIPELINE HUẤN LUYỆN MÔ HÌNH (1000 LẦN LẶP)
# ============================================================
w = np.zeros(X_train_scaled.shape[1])  # Khởi tạo w = [0, 0, 0]
b = 0.0                                # Khởi tạo b = 0
lr = 0.01                              # Tốc độ học (learning rate)
epochs = 1000                          # Số lần lặp huấn luyện

loss_history = []

for epoch in range(1, epochs + 1):
    # 1. Tính dự đoán
    y_hat = predict(X_train_scaled, w, b)
    # 2. Tính hàm mất mát
    loss = compute_loss(y_hat, y_train)
    loss_history.append(loss)
    # 3. Tính gradient
    dw, db = compute_gradient(y_hat, y_train, X_train_scaled)
    # 4. Cập nhật tham số
    w, b = update_weight(w, b, dw, db, lr)

    if epoch in [1, 100, 300, 500, 1000]:
        print(f"Epoch {epoch:4d}/1000 | Train Loss J(w, b) = {loss:.4f}")

# Quy đổi trọng số về thang đo gốc để dễ diễn giải phương trình hồi quy
w_orig = w / std
b_orig = b - np.sum(w * mean / std)

print("\n=== 2. THAM SỐ MÔ HÌNH SAU 1000 LẦN HUẤN LUYỆN ===")
print(f"Tham số chuẩn hóa : w = {np.round(w, 4)}, b = {b:.4f}")
print(
    f"Phương trình gốc  : Sales = {w_orig[0]:.4f}*TV + "
    f"{w_orig[1]:.4f}*Radio + {w_orig[2]:.4f}*Newspaper + {b_orig:.4f}\n"
)


# ============================================================
# BƯỚC 4: ĐÁNH GIÁ MÔ HÌNH TRÊN TẬP KIỂM TRA (MSE, RMSE, R2)
# ============================================================
y_pred = predict(X_test_scaled, w, b)

mse = np.mean((y_test - y_pred) ** 2)
rmse = np.sqrt(mse)
ss_res = np.sum((y_test - y_pred) ** 2)
ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
r2 = 1 - (ss_res / ss_tot)

print("=== 3. KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP KIỂM TRA (TEST SET - 40 MẪU) ===")
print(f"MSE  (Mean Squared Error)       : {mse:.4f}")
print(f"RMSE (Root Mean Squared Error)  : {rmse:.4f}")
print(f"R2   (Hệ số xác định R-squared) : {r2:.4f} ({r2 * 100:.2f}%)\n")


# ============================================================
# BƯỚC 5: VẼ BIỂU ĐỒ TRỰC QUAN LƯU VÀO THƯ MỤC images/
# ============================================================
os.makedirs("images", exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Hình 1: Đường cong hàm mất mát qua 1000 lần huấn luyện
plt.figure(figsize=(7, 4.2))
plt.plot(range(1, epochs + 1), loss_history, color="#1f77b4", linewidth=2)
plt.title("Hình 1: Hàm mất mát J(w, b) qua 1000 lần huấn luyện", fontsize=12, fontweight="bold")
plt.xlabel("Số lần lặp (Epoch)")
plt.ylabel("Cost J(w, b)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("images/1_loss_curve.png", dpi=200)
plt.close()

# Hình 2: So sánh giá trị thực tế và giá trị dự đoán trên tập Test
plt.figure(figsize=(6.5, 4.8))
plt.scatter(y_test, y_pred, color="#2b7bba", alpha=0.85, edgecolors="white", s=65, label="Điểm dự đoán (Test)")
min_val = min(y_test.min(), y_pred.min()) - 1
max_val = max(y_test.max(), y_pred.max()) + 1
plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.8, label="Đường lý tưởng (y_pred = y_test)")
plt.title(f"Hình 2: So sánh Sales thực tế và dự đoán (R² = {r2:.4f})", fontsize=12, fontweight="bold")
plt.xlabel("Sales thực tế (y_test)")
plt.ylabel("Sales dự đoán (y_pred)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("images/2_actual_vs_predicted.png", dpi=200)
plt.close()

# Hình 3: Mức độ ảnh hưởng của từng kênh quảng cáo (trọng số chuẩn hóa)
plt.figure(figsize=(6.5, 4.2))
colors = ["#1b9e77", "#d95f02", "#7570b3"]
bars = plt.bar(features, w, color=colors, width=0.5)
for bar, val in zip(bars, w):
    plt.text(bar.get_x() + bar.get_width() / 2, val + 0.12, f"{val:.4f}", ha="center", fontweight="bold")
plt.ylim(0, max(w) + 0.8)
plt.title("Hình 3: Trọng số chuẩn hóa (w) của các kênh quảng cáo", fontsize=12, fontweight="bold")
plt.xlabel("Đặc trưng (Kênh quảng cáo)")
plt.ylabel("Trọng số chuẩn hóa")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("images/3_feature_weights.png", dpi=200)
plt.close()

print("Đã lưu xong 3 biểu đồ vào thư mục images/!")
