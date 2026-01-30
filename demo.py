
# Import các thư viện cần thiết
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# === BƯỚC 1: TẠO DỮ LIỆU MẪU (Giả lập giá vàng 30 năm) ===
np.random.seed(42)
# X đại diện cho 30 năm (ví dụ 300 tháng), y là giá vàng tương ứng
X = np.linspace(0, 30, 300).reshape(-1, 1) 
# Công thức giả định: Giá = 350 + 60*X + nhiễu (mô phỏng xu hướng tăng trưởng)
y = 350 + 60 * X + np.random.normal(0, 150, size=X.shape)

# === BƯỚC 2: CHIA TÁCH DỮ LIỆU ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# === BƯỚC 3: KHỞI TẠO VÀ HUẤN LUYỆN MÔ HÌNH ===
model = LinearRegression()
model.fit(X_train, y_train)

# Hiển thị các hệ số đã học
print(f"Hệ số chặn (B0): {model.intercept_[0]:.4f}")
print(f"Hệ số góc (B1): {model.coef_[0][0]:.4f}")

# === BƯỚC 4: DỰ ĐOÁN ===
y_pred = model.predict(X_test)

# === BƯỚC 5: ĐÁNH GIÁ MÔ HÌNH ===
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print(f"\n=== KẾT QUẢ ĐÁNH GIÁ ===")
print(f"R2 Score: {r2:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")

# === BƯỚC 6: TRỰC QUAN HÓA ===
plt.figure(figsize=(12, 5))

# Subplot 1: Dữ liệu và đường hồi quy
plt.subplot(1, 2, 1)
plt.scatter(X_train, y_train, color='lightblue', alpha=0.6, label='Tập huấn luyện')
plt.scatter(X_test, y_test, color='blue', alpha=0.6, label='Tập kiểm tra')
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Đường hồi quy')
plt.xlabel('Số năm (tính từ mốc 30 năm trước)')
plt.ylabel('Giá vàng (USD)')
plt.title('Hồi quy tuyến tính giá vàng')
plt.legend()
plt.grid(True, alpha=0.3)

# Subplot 2: Actual vs Predicted
plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred, alpha=0.6, color='green')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', linewidth=2, label='Dự đoán hoàn hảo')
plt.xlabel('Giá trị thực tế')
plt.ylabel('Giá trị dự đoán')
plt.title('Actual vs Predicted')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# === BƯỚC 7: DỰ ĐOÁN CHO DỮ LIỆU MỚI ===
# Dự báo giá vàng cho năm thứ 31, 32 và 35
new_X = np.array([[31], [32], [35]])
predictions = model.predict(new_X)
print(f"\n=== DỰ ĐOÁN CHO DỮ LIỆU MỚI ===")
for x_val, pred in zip(new_X, predictions):
    print(f"X = {x_val[0]} năm -> ŷ = {pred[0]:.4f} USD")