import numpy as np
import pandas as pd

ten = "diem_7_mon"
ten_file = f"b0_{ten}.csv"

# Đọc dữ liệu
df = pd.read_csv(ten_file)
X = df.to_numpy()

#====================================[B1: Chuẩn hóa]====================================
# 1. Căn tâm (Centering): Q_ij = q_ij - mean(q_j)
mean = X.mean(axis=0)
Q = X - mean

# 2. Chọn scaling factor S_j (mặc định chuẩn L_inf: max |Q_ij|)
S = np.max(np.abs(Q), axis=0)
# Các lựa chọn khác (bỏ comment nếu muốn đổi):
# S = np.sqrt(np.mean(Q**2, axis=0))         # chuẩn L_2: ||c_j||_2 / sqrt(n)
# S = np.mean(np.abs(Q), axis=0)             # chuẩn L_1: ||c_j||_1 / n
# S = np.std(Q, axis=0, ddof=1)              # autoscaling (độ lệch chuẩn)

# 3. Chuẩn hóa dữ liệu: P_ij = Q_ij / S_j
P = Q / S

# 4. Xuất file CSV sau khi chuẩn hóa
ten_file_out = f"b1_chuan_hoa_{ten}.csv"
pd.DataFrame(P, columns=df.columns).to_csv(ten_file_out, index=False, encoding="utf-8-sig")

print("Đã xuất:", ten_file_out)

#====================================[B2: SVD]====================================
ten_kq = f"b2_svd_{ten}.csv"
# 1. Phân rã SVD và gộp U, sigma, V_T vào 1 file CSV (cách nhau 1 cột trống)
U, sigma, V_T = np.linalg.svd(P, full_matrices=False)

df_U = pd.DataFrame(U, columns=["U"] + [""] * (U.shape[1] - 1))
df_S = pd.DataFrame(sigma, columns=["Sigma"])
df_VT = pd.DataFrame(V_T, columns=["V_T"] + [""] * (V_T.shape[1] - 1))
cot_trong = pd.Series(dtype=object, name="")

ket_qua = pd.concat([df_U, cot_trong, df_S, cot_trong, df_VT], axis=1)
ket_qua.to_csv(ten_kq, index=False, encoding="utf-8-sig")

print(f"Đã xuất: {ten_kq}")

#====================================[B3: Chiếu k chiều, khôi phục m chiều & tính sai số]====================================
m = X.shape[1]

# Tìm k nhỏ nhất sao cho R(k) < 0.1
tong_binh_phuong = np.sum(P ** 2)
k_chon = m
for k in range(1, m + 1):
    Z_k = P @ V_T[:k].T
    P_khoi_phuc = Z_k @ V_T[:k]
    R_k = np.sum((P - P_khoi_phuc) ** 2) / tong_binh_phuong
    if R_k < 0.1:
        k_chon = k
        break

print(f"\nk nhỏ nhất sao cho R(k) < 0.1: k = {k_chon}")

for k in dict.fromkeys([1, k_chon, m - 1]):
    # 1. Chiếu dữ liệu lên k chiều (ma trận PCA kích thước n x k)
    Z_k = P @ V_T[:k].T

    # 2. Khôi phục lại m chiều (trên không gian chuẩn hóa và thang điểm gốc)
    P_khoi_phuc = Z_k @ V_T[:k]
    X_khoi_phuc = mean + S * P_khoi_phuc

    # 3. Tính sai số (E_k theo Eq 9.24, sai số tương đối R(k) theo Eq 9.25, và MAE thang 10)
    E_k = np.sum((P - P_khoi_phuc) ** 2)
    R_k = E_k / tong_binh_phuong
    mae = np.mean(np.abs(X - X_khoi_phuc))

    ten_b3 = f"b3_khoi_phuc_k{k}_{ten}.csv"
    pd.DataFrame(np.round(X_khoi_phuc, 2), columns=df.columns).to_csv(
        ten_b3, index=False, encoding="utf-8-sig"
    )
    print(f"k = {k} ->  R(k) = {R_k:.4f} ({R_k*100:.2f}%) | MAE = {mae:.3f}  | Xuất: {ten_b3}")