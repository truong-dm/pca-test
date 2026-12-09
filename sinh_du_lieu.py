import numpy as np
import pandas as pd


mon = ["Toán", "Lý", "Hóa", "Văn", "Sử", "Địa", "Tiếng Anh"]


def chuan_hoa(x):
    return np.clip(np.round(x * 4) / 4, 0, 10)


def sinh_7_mon(n, seed):
    np.random.seed(seed)
    # Học sinh nổi trội Tự nhiên hoặc Xã hội (riêng Tiếng Anh độc lập)
    m = n // 2
    tn = np.hstack([np.random.normal(8.3, 0.7, (m, 3)), np.random.normal(5.5, 0.7, (m, 3))])
    xh = np.hstack([np.random.normal(5.5, 0.7, (n - m, 3)), np.random.normal(8.3, 0.7, (n - m, 3))])
    tn_xh = np.vstack([tn, xh])
    np.random.shuffle(tn_xh)

    diem = chuan_hoa(np.hstack([tn_xh, np.random.normal(6.5, 1.6, (n, 1))]))
    pd.DataFrame(diem, columns=mon).to_csv("b0_diem_7_mon.csv", index=False, encoding="utf-8-sig")


sinh_7_mon(200, np.random.randint(36, 6767))
