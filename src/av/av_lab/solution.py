"""Day 24 · Nhánh AV · Phần bạn tự viết (TODO 1–8 và BONUS).

Mỗi TODO nằm giữa hai dòng ``# BEGIN TODO n`` / ``# END TODO n``. Chỉ sửa phần thân giữa hai dòng
đó; chữ ký hàm, docstring và tên hàm giữ nguyên vì ``scaffold.py``, ``experiments.py`` và bộ test gọi
đúng các tên này.

Quy ước dùng chung:

* trạng thái mục tiêu ``x4 = [x, y, vx, vy]`` trong hệ toạ độ thế giới (mô hình vận tốc không đổi, CV);
* tư thế xe ego ``ego = (ex, ey, eyaw, evx, evy)`` (vị trí, hướng, vận tốc trong hệ thế giới);
* radar đo ``[r, bearing, range_rate]``, camera đo ``[r, bearing]``; bearing đo so với hướng xe ego,
  dương ngược chiều kim đồng hồ, luôn gói về ``[-pi, pi)``;
* dự đoán quỹ đạo cho 12 thời điểm 0.5, 1.0, …, 6.0 s (``HORIZONS``).

Chỉ dùng NumPy (và các hàm tiện ích có sẵn trong ``avsim``).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from avsim.assign import hungarian_numpy
from avsim.metrics import chi2_ppf

__all__ = [
    "HORIZONS", "wrap_angle",
    "cv_transition", "process_noise",
    "h_polar", "H_polar", "joseph_update",
    "nis_statistic", "nis_consistency", "innovation_whiteness",
    "gate_and_associate",
    "estimate_time_offset",
    "predict_cv", "estimate_turn_rate", "predict_ctrv",
    "predict_multimodal", "brier_min_fde",
    "diagnose",
    "ci_fuse", "oosm_reprocess", "cusum",
]

HORIZONS = np.arange(1, 13) * 0.5  # 0.5 … 6.0 s


def wrap_angle(a):
    """Gói góc (rad) về ``[-pi, pi)``; nhận số hoặc mảng."""
    return (np.asarray(a, float) + math.pi) % (2 * math.pi) - math.pi


# =============================================================================== TODO 1
def cv_transition(dt: float) -> np.ndarray:
    """Ma trận chuyển trạng thái F (4×4) của mô hình vận tốc không đổi sau bước ``dt`` giây.

    ``x_{k+1} = F x_k`` với ``x = [x, y, vx, vy]``.
    """
    # BEGIN TODO 1
    F = np.eye(4)
    F[0, 2] = F[1, 3] = float(dt)
    return F
    # END TODO 1


def process_noise(dt: float, sigma_a: float) -> np.ndarray:
    """Nhiễu quá trình Q (4×4) của mô hình gia tốc trắng rời rạc.

    Gia tốc là nhiễu trắng độ lệch chuẩn ``sigma_a`` (m/s²) trên mỗi trục, giữ không đổi trong bước
    ``dt``. Với ``q = sigma_a²``: khối vị trí ``q dt⁴/4``, khối chéo vị trí–vận tốc ``q dt³/2``,
    khối vận tốc ``q dt²``; hai trục x, y độc lập. Q phải đối xứng và nửa xác định dương.
    """
    # BEGIN TODO 1
    q = float(sigma_a) ** 2
    dt = float(dt)
    blk = q * np.array([[dt ** 4 / 4.0, dt ** 3 / 2.0], [dt ** 3 / 2.0, dt ** 2]])
    Q = np.zeros((4, 4))
    for ax in (0, 1):
        idx = np.ix_([ax, ax + 2], [ax, ax + 2])
        Q[idx] = blk
    return Q
    # END TODO 1


# =============================================================================== TODO 2
def h_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Phép đo dự đoán của radar (``m = 3``) hoặc camera (``m = 2``) cho trạng thái ``x4``.

    Returns:
        ``[r, bearing, range_rate][:m]`` với ``r`` khoảng cách ego–mục tiêu, ``bearing`` góc nhìn so với
        hướng xe ego (đã gói về ``[-pi, pi)``), ``range_rate`` vận tốc tương đối chiếu lên đường ngắm.
    """
    # BEGIN TODO 2
    x4 = np.asarray(x4, float)
    ex, ey, eyaw, evx, evy = (float(v) for v in ego[:5])
    dx, dy = x4[0] - ex, x4[1] - ey
    r = math.hypot(dx, dy)
    b = float(wrap_angle(math.atan2(dy, dx) - eyaw))
    rr = ((x4[2] - evx) * dx + (x4[3] - evy) * dy) / max(r, 1e-9)
    return np.array([r, b, rr])[:m]
    # END TODO 2


def H_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Jacobian ``∂h/∂x`` (m×4) của :func:`h_polar` tại ``x4`` (đạo hàm giải tích, không sai phân)."""
    # BEGIN TODO 2
    x4 = np.asarray(x4, float)
    ex, ey, eyaw, evx, evy = (float(v) for v in ego[:5])
    dx, dy = x4[0] - ex, x4[1] - ey
    r2 = max(dx * dx + dy * dy, 1e-12)
    r = math.sqrt(r2)
    dvx, dvy = x4[2] - evx, x4[3] - evy
    rr = (dvx * dx + dvy * dy) / r
    H = np.array([
        [dx / r, dy / r, 0.0, 0.0],
        [-dy / r2, dx / r2, 0.0, 0.0],
        [dvx / r - rr * dx / r2, dvy / r - rr * dy / r2, dx / r, dy / r],
    ])
    return H[:m]
    # END TODO 2


def joseph_update(x, P, z, z_hat, H, R, angle_index=1):
    """Một bước cập nhật EKF dạng Joseph.

    Args:
        x: Trạng thái trước cập nhật ``(n,)``.
        P: Hiệp phương sai trước cập nhật ``(n, n)``.
        z: Phép đo ``(m,)``.
        z_hat: Phép đo dự đoán ``h(x)`` ``(m,)``.
        H: Jacobian ``(m, n)``.
        R: Hiệp phương sai nhiễu đo ``(m, m)``.
        angle_index: Chỉ số thành phần góc trong phép đo cần gói về ``[-pi, pi)`` (``None`` nếu không có).

    Returns:
        ``(x_new, P_new, nu, S)``: trạng thái và hiệp phương sai sau cập nhật, innovation ``nu = z − z_hat``
        (đã gói góc) và hiệp phương sai innovation ``S = H P Hᵀ + R``. ``P_new`` phải đối xứng.
    """
    # BEGIN TODO 2
    x = np.asarray(x, float)
    P = np.asarray(P, float)
    H = np.asarray(H, float)
    R = np.asarray(R, float)
    nu = np.asarray(z, float) - np.asarray(z_hat, float)
    if angle_index is not None:
        nu[angle_index] = wrap_angle(nu[angle_index])
    S = H @ P @ H.T + R
    S = 0.5 * (S + S.T)
    K = np.linalg.solve(S, H @ P).T  # P Hᵀ S⁻¹ (S đối xứng)
    x_new = x + K @ nu
    A = np.eye(len(x)) - K @ H
    P_new = A @ P @ A.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new, nu, S
    # END TODO 2


# =============================================================================== TODO 3
def nis_statistic(nu, S) -> float:
    """Normalised innovation squared ``nuᵀ S⁻¹ nu`` (giải hệ, không nghịch đảo ma trận)."""
    # BEGIN TODO 3
    nu = np.asarray(nu, float).ravel()
    S = np.asarray(S, float).reshape(len(nu), len(nu))
    return float(nu @ np.linalg.solve(S, nu))
    # END TODO 3


def nis_consistency(nis, dof: int, alpha: float = 0.05) -> dict:
    """Kiểm tra một chuỗi NIS có phù hợp phân phối χ²(``dof``) không.

    Returns:
        dict ``mean`` (trung bình NIS), ``mean_per_dof`` (= mean/dof, kỳ vọng ≈ 1), ``lo``/``hi`` (biên
        hai phía mức ``alpha`` cho MỘT giá trị NIS, ví dụ dof = 2: [0.051, 7.378]), ``frac_inside`` (tỉ lệ
        giá trị nằm trong ``[lo, hi]``, kỳ vọng ≈ 1 − alpha) và ``n``. Bỏ qua giá trị NaN.
    """
    # BEGIN TODO 3
    v = np.asarray(nis, float).ravel()
    v = v[np.isfinite(v)]
    lo, hi = chi2_ppf(alpha / 2.0, dof), chi2_ppf(1.0 - alpha / 2.0, dof)
    n = len(v)
    mean = float(v.mean()) if n else float("nan")
    return {"mean": mean, "mean_per_dof": mean / dof if n else float("nan"), "lo": float(lo), "hi": float(hi),
            "frac_inside": float(np.mean((v >= lo) & (v <= hi))) if n else 0.0, "n": int(n)}
    # END TODO 3


def innovation_whiteness(nu, max_lag: int = 20) -> dict:
    """Kiểm tra innovation (chuẩn hoá, một chiều, theo thứ tự thời gian của MỘT track) có trắng không.

    Tự tương quan mẫu chuẩn hoá ``rho[k] = Σ e_t e_{t+k} / Σ e_t²`` (sau khi trừ trung bình) cho
    ``k = 1..max_lag``; với chuỗi trắng dài ``N``, mỗi ``rho[k]`` nằm trong ``±1.96/√N`` với xác suất ≈ 95 %.

    Returns:
        dict ``rho (max_lag,)``, ``bound``, ``n_outside`` (số lag vượt biên), ``white`` (``False`` khi
        ``n_outside >= 4`` trên 20 lag; tổng quát: ``n_outside >= ceil(0.2 · max_lag)``).
    """
    # BEGIN TODO 3
    e = np.asarray(nu, float).ravel()
    e = e[np.isfinite(e)]
    N = len(e)
    rho = np.zeros(max_lag)
    bound = 1.96 / math.sqrt(max(N, 1))
    if N > 1:
        e = e - e.mean()
        den = float(e @ e)
        if den > 0:
            for k in range(1, max_lag + 1):
                if k < N:
                    rho[k - 1] = float(e[:-k] @ e[k:]) / den
    n_out = int(np.sum(np.abs(rho) > bound))
    return {"rho": rho, "bound": float(bound), "n_outside": n_out,
            "white": bool(n_out < math.ceil(0.2 * max_lag))}
    # END TODO 3


# =============================================================================== TODO 4
def gate_and_associate(cost, gate: float):
    """Gating χ² rồi ghép tối ưu (Hungarian) giữa track và phép đo.

    Args:
        cost: ``(n_tracks, n_meas)`` khoảng cách Mahalanobis bình phương (có thể chứa ``inf``).
        gate: Ngưỡng chấp nhận, ví dụ ``chi2_ppf(0.99, m)`` (9.21 với m = 2, 11.34 với m = 3).

    Returns:
        ``(pairs, unmatched_tracks, unmatched_meas)``: ``pairs`` là list ``(i_track, j_meas)``, chỉ gồm cặp
        có ``cost <= gate``; một cặp bị loại vì gate thì cả hai phía đều thành "chưa ghép". Ma trận có thể
        không vuông hoặc rỗng. Dùng ``avsim.assign.hungarian_numpy`` (không cần SciPy).
    """
    # BEGIN TODO 4
    C = np.asarray(cost, float)
    if C.ndim != 2:
        C = C.reshape(0, 0)
    nt, nm = C.shape
    if nt == 0 or nm == 0:
        return [], list(range(nt)), list(range(nm))
    ok = np.isfinite(C) & (C <= gate)
    if not ok.any():
        return [], list(range(nt)), list(range(nm))
    # Cặp ngoài gate nhận chi phí "cấm" lớn hơn tổng mọi cặp hợp lệ: Hungarian ưu tiên nhiều cặp hợp lệ
    # rồi mới tới tổng chi phí nhỏ, và cặp ngoài gate không kéo lời giải của các cặp còn lại.
    big = float(np.abs(C[ok]).sum()) * 10.0 + 1e6
    Cm = np.where(ok, C, big)
    rows, cols = hungarian_numpy(Cm)
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if ok[i, j]]
    mt = {i for i, _ in pairs}
    mm = {j for _, j in pairs}
    return pairs, [i for i in range(nt) if i not in mt], [j for j in range(nm) if j not in mm]
    # END TODO 4


# =============================================================================== TODO 5
def estimate_time_offset(run, taus=None) -> dict:
    """Ước lượng độ trễ thêm ``tau`` (s) của một cảm biến bằng cách quét NIS.

    Args:
        run: Hàm ``run(tau) -> array`` trả về các giá trị NIS/dof của cảm biến cần kiểm tra (được giám sát
            thụ động, không kéo track) sau khi đã trừ ``tau`` khỏi time stamp của nó. ``scaffold.nis_scan_runner``
            tạo sẵn hàm này từ dữ liệu.
        taus: Các giá trị thử (s); mặc định 0, 0.05, …, 0.6.

    Returns:
        dict ``tau`` (ước lượng), ``taus`` và ``score`` (thống kê đã dùng cho từng ``tau``).

    Ý tưởng: dữ liệu cũ nhưng mang time stamp hiện tại làm mục tiêu trông như ở vị trí cũ, nên NIS lớn;
    trừ đúng ``tau`` thì innovation nhỏ nhất. Chọn ``tau`` cực tiểu hoá thống kê, rồi tinh chỉnh bằng
    parabol qua ba điểm quanh cực tiểu.
    """
    # BEGIN TODO 5
    taus = np.round(np.arange(13) * 0.05, 10) if taus is None else np.asarray(taus, float)
    score = []
    for tau in taus:
        v = np.asarray(run(float(tau)), float).ravel()
        v = v[np.isfinite(v)]
        # trung bình NIS/dof, cắt đuôi ở 10 để vài số đo lạc không lấn át đường cong
        score.append(float(np.mean(np.minimum(v, 10.0))) if len(v) else float("inf"))
    score = np.asarray(score)
    i = int(np.argmin(score))
    tau_hat = float(taus[i])
    if 0 < i < len(taus) - 1 and np.all(np.isfinite(score[i - 1:i + 2])):
        s0, s1, s2 = score[i - 1], score[i], score[i + 1]
        den = s0 - 2.0 * s1 + s2
        if den > 0:
            off = 0.5 * (s0 - s2) / den  # trong [-0.5, 0.5] bước
            step = 0.5 * (taus[i + 1] - taus[i - 1])
            tau_hat = float(taus[i] + np.clip(off, -0.5, 0.5) * step)
    return {"tau": tau_hat, "taus": taus, "score": score}
    # END TODO 5


# =============================================================================== TODO 6
def predict_cv(x4, times=HORIZONS) -> np.ndarray:
    """Dự đoán vận tốc không đổi: vị trí ``(H, 2)`` tại các thời điểm ``times``."""
    # BEGIN TODO 6
    x4 = np.asarray(x4, float)
    t = np.asarray(times, float).reshape(-1, 1)
    return x4[None, :2] + t * x4[None, 2:4]
    # END TODO 6


def estimate_turn_rate(vel_hist, dt: float, window: float = 1.0) -> float:
    """Tốc độ quay ω (rad/s) từ lịch sử vận tốc ``(n, 2)`` cách nhau ``dt`` giây.

    Lấy thay đổi hướng (đã gói góc) giữa mẫu cuối và mẫu cách đó ``window`` giây, chia cho thời gian.
    Trả 0 khi lịch sử quá ngắn hoặc một trong hai tốc độ < 1 m/s (hướng không xác định).
    """
    # BEGIN TODO 6
    v = np.asarray(vel_hist, float).reshape(-1, 2)
    n = int(round(window / dt)) if dt > 0 else 0
    if n < 1 or len(v) < n + 1:
        return 0.0
    a, b = v[-1 - n], v[-1]
    if math.hypot(*a) < 1.0 or math.hypot(*b) < 1.0:
        return 0.0
    dyaw = float(wrap_angle(math.atan2(b[1], b[0]) - math.atan2(a[1], a[0])))
    return dyaw / (n * dt)
    # END TODO 6


def predict_ctrv(x4, omega: float, tau: float = 3.0, times=HORIZONS) -> np.ndarray:
    """Dự đoán tốc độ quay và vận tốc không đổi (CTRV), ω giảm dần với hằng số thời gian ``tau``.

    Hướng ``yaw(t) = yaw0 + ω·tau·(1 − e^{−t/tau})`` (``tau = inf`` là CTRV sách giáo khoa), tốc độ giữ
    nguyên; tích phân số bước 0.05 s (điểm giữa). Với ω = 0 kết quả trùng :func:`predict_cv`.

    Returns:
        ``(H, 2)`` vị trí.
    """
    # BEGIN TODO 6
    x4 = np.asarray(x4, float)
    v = math.hypot(x4[2], x4[3])
    yaw0 = math.atan2(x4[3], x4[2])
    times = np.asarray(times, float).ravel()
    out = np.zeros((len(times), 2))
    for k, T in enumerate(times):
        if T <= 0:
            out[k] = x4[:2]
            continue
        n = max(int(math.ceil(T / 0.05 - 1e-9)), 1)
        h = T / n
        tm = (np.arange(n) + 0.5) * h
        if omega == 0.0:
            yaw = np.full(n, yaw0)
        elif math.isinf(tau):
            yaw = yaw0 + omega * tm
        else:
            yaw = yaw0 + omega * tau * (1.0 - np.exp(-tm / tau))
        out[k] = x4[:2] + v * h * np.array([np.cos(yaw).sum(), np.sin(yaw).sum()])
    return out
    # END TODO 6


# =============================================================================== TODO 7
def predict_multimodal(x4, road, times=HORIZONS, t_change: float = 3.5, prior=(0.8, 0.1, 0.1),
                       v_lat: float = 0.6, sigma_vd: float = 0.4):
    """Ba mode bám làn: giữ làn, đổi sang làn trái, đổi sang làn phải.

    Chiếu ``x4`` lên đường (``road.project`` → ``s, d, ryaw``), tách vận tốc dọc ``vs`` và ngang ``vd``.
    Mỗi mode đi dọc đường với ``s + vs·t`` và dịch ngang theo đa thức bậc 5 (smoothstep
    ``u³(10 − 15u + 6u²)``, ``u = min(t/T, 1)``) từ ``d`` hiện tại tới tâm làn đích:

    * mode 0 giữ làn: tâm làn hiện tại, ``T = 2`` s;
    * mode 1 đổi trái (làn chỉ số lớn hơn, ``d`` dương hơn), ``T = t_change``;
    * mode 2 đổi phải, ``T = t_change``.

    Xác suất: ``prior`` nhân với hợp lý Gauss của ``vd`` (trung bình 0, ``+v_lat``, ``−v_lat``; độ lệch
    ``sigma_vd``), rồi chuẩn hoá. Làn không tồn tại có xác suất 0 (mode đó trùng mode giữ làn).

    Returns:
        ``(modes (3, H, 2), prob (3,))`` với ``prob.sum() == 1``.
    """
    # BEGIN TODO 7
    x4 = np.asarray(x4, float)
    times = np.asarray(times, float).ravel()
    s0, d0, ryaw = road.project(x4[0], x4[1])
    c, s = math.cos(ryaw), math.sin(ryaw)
    vs = x4[2] * c + x4[3] * s
    vd = -x4[2] * s + x4[3] * c
    lane = int(road.lane_index(d0))
    targets = (lane, lane + 1, lane - 1)
    durations = (2.0, t_change, t_change)
    means = (0.0, v_lat, -v_lat)
    st = s0 + vs * times
    modes = np.zeros((3, len(times), 2))
    w = np.zeros(3)
    for m, (ln, T, mu) in enumerate(zip(targets, durations, means)):
        if not 0 <= ln < road.lanes:
            continue
        u = np.minimum(times / T, 1.0)
        dd = d0 + (float(road.lane_d(ln)) - d0) * u ** 3 * (10 - 15 * u + 6 * u ** 2)
        xs, ys, _ = road.to_xy(st, dd)
        modes[m, :, 0], modes[m, :, 1] = xs, ys
        w[m] = prior[m] * math.exp(-0.5 * ((vd - mu) / sigma_vd) ** 2)
    for m in (1, 2):
        if not 0 <= targets[m] < road.lanes:
            modes[m] = modes[0]
    if w.sum() <= 0 or not np.isfinite(w.sum()):  # hợp lý Gauss tràn số: quay về prior trên các làn có thật
        w = np.array([prior[m] if 0 <= targets[m] < road.lanes else 0.0 for m in range(3)], float)
    return modes, w / w.sum()
    # END TODO 7


def brier_min_fde(modes, prob, gt) -> dict:
    """minFDE và brier-minFDE của một dự đoán đa mode.

    Args:
        modes: ``(M, H, 2)``.
        prob: ``(M,)`` xác suất các mode.
        gt: ``(H, 2)`` quỹ đạo thật.

    Returns:
        dict ``min_fde`` (sai số điểm cuối nhỏ nhất qua các mode), ``best`` (chỉ số mode đó) và
        ``brier_min_fde = min_fde + (1 − p_best)²``. Đổi xác suất thì brier đổi, minFDE không đổi.
    """
    # BEGIN TODO 7
    modes = np.asarray(modes, float)
    prob = np.asarray(prob, float).ravel()
    gt = np.asarray(gt, float)
    fde = np.linalg.norm(modes[:, -1, :] - gt[None, -1, :], axis=1)
    best = int(np.argmin(fde))
    mn = float(fde[best])
    return {"min_fde": mn, "best": best, "brier_min_fde": mn + (1.0 - float(prob[best])) ** 2}
    # END TODO 7


# =============================================================================== TODO 8
def diagnose(meas: dict, rows: dict) -> dict:
    """Tìm cảm biến lỗi, loại lỗi và thời điểm bắt đầu.

    Args:
        meas: Luồng đo (``t``, ``sensor`` …) từ ``Scenario.measurements()``.
        rows: Innovation "bỏ-một-cảm-biến" (leave-one-out) theo mã cảm biến 0/1/2, do
            ``scaffold.loo_innovations`` tạo: mỗi phần tử là dict ``t (n,)`` (đã sắp xếp), ``nu (n, m)``
            innovation thô, ``sd (n, m)`` độ lệch chuẩn dự đoán, ``g (n, m)`` đạo hàm theo thời gian của
            phép đo dự đoán (dữ liệu cũ ``tau`` giây ≈ ``z_hat + tau·g``), ``z_hat (n, m)``.

    Returns:
        dict ``sensor`` (``'lidar' | 'radar' | 'camera'``), ``type`` (``'bias' | 'latency' | 'dropout'``),
        ``onset`` (s), ``score`` (> 1 là có lỗi), ``code`` (0/1/2), ``estimate`` (bias: dict ``bias (3,)``
        + ``scale``; latency: ``tau`` giây; dropout: ``None``) và ``candidates`` (mọi giả thuyết vượt ngưỡng,
        điểm giảm dần).

    Gợi ý thuật toán:

    1. dropout: khoảng trống > 1 s giữa hai time stamp liên tiếp của một cảm biến;
    2. với từng cảm biến, chuẩn hoá ``nn = nu/sd`` và ``gn = g/sd``; với mỗi onset ứng viên ``i`` (dùng
       tổng tích luỹ ngược) tính thống kê GLR "bias" ``|Σ nn|²/n`` và "latency" ``(Σ gn·nn)²/Σ|gn|²``
       (chỉ khi ``tau = Σ gn·nn / Σ|gn|²`` nằm trong (0.1, 1) s); chia cho ngưỡng báo động giả để được
       ``score``; lấy giả thuyết điểm cao nhất.
    """
    # BEGIN TODO 8
    names = ("lidar", "radar", "camera")
    period = (0.1, 0.05, 0.1)
    # Ngưỡng báo động giả của GLR, hiệu chuẩn trên seed sạch NGOÀI tập eval (max GLR khi không lỗi ≈ 56).
    TH_BIAS = (80.0, 80.0, 80.0)
    TH_LAT = (80.0, 80.0, 80.0)
    t_meas = np.asarray(meas.get("t", []), float)
    s_meas = np.asarray(meas.get("sensor", []), int)
    t_end = float(t_meas.max()) if len(t_meas) else 0.0

    def glr_candidates(rws):
        out = []
        for code, r in (rws or {}).items():
            code = int(code)
            tt = np.asarray(r.get("t", []), float)
            if len(tt) < 40:
                continue
            nu, sd = np.asarray(r["nu"], float), np.asarray(r["sd"], float)
            g, zh = np.asarray(r["g"], float), np.asarray(r["z_hat"], float)
            m = nu.shape[1]
            nn, gn = nu / sd, g / sd
            ok = np.all(np.isfinite(nn), axis=1) & np.all(np.isfinite(gn), axis=1)
            tt, nu, nn, gn, zh = tt[ok], nu[ok], nn[ok], gn[ok], zh[ok]
            n = len(tt)
            if n < 40:
                continue
            # tổng tích luỹ ngược: tổng từ hàng i tới cuối chuỗi
            Sn = np.cumsum(nn[::-1], axis=0)[::-1]
            cnt = np.arange(n, 0, -1, dtype=float)
            A = np.cumsum(np.sum(gn * nn, axis=1)[::-1])[::-1]
            G = np.cumsum(np.sum(gn * gn, axis=1)[::-1])[::-1]
            # onset ứng viên: hàng đầu của mỗi time stamp, cách hai đầu chuỗi ít nhất 2–3 s
            first = np.r_[True, np.diff(tt) > 0]
            idx = np.nonzero(first & (tt >= 2.0) & (tt <= t_end - 3.0) & (cnt >= 20))[0]
            if not len(idx):
                continue
            glr_b = np.sum(Sn[idx] ** 2, axis=1) / cnt[idx]
            tau = A[idx] / np.maximum(G[idx], 1e-12)
            glr_l = np.where((tau > 0.1) & (tau < 1.0), A[idx] ** 2 / np.maximum(G[idx], 1e-12), 0.0)
            kb = int(np.argmax(glr_b))
            i = int(idx[kb])
            bias, scale = np.zeros(3), 1.0
            if code == 2:  # camera: lệch tầm theo tỉ lệ + lệch bearing
                scale = float(1.0 + np.median(nu[i:, 0] / np.maximum(zh[i:, 0], 1.0)))
                bias[1] = float(np.median(nu[i:, 1]))
            else:          # lidar: lệch x, y; radar: lệch range, bearing (range rate giữ nguyên)
                bias[:min(m, 2)] = np.median(nu[i:, :min(m, 2)], axis=0)
            out.append({"sensor": names[code], "code": code, "type": "bias", "onset": float(tt[i]),
                        "score": float(glr_b[kb] / TH_BIAS[code]), "estimate": {"bias": bias, "scale": scale}})
            kl = int(np.argmax(glr_l))
            if glr_l[kl] > 0:
                out.append({"sensor": names[code], "code": code, "type": "latency", "onset": float(tt[idx[kl]]),
                            "score": float(glr_l[kl] / TH_LAT[code]), "estimate": float(tau[kl])})
        return out

    cands = []
    # 1. dropout: khoảng trống > 1 s giữa hai time stamp liên tiếp của cùng một cảm biến
    for code in (0, 1, 2):
        tt = np.unique(t_meas[s_meas == code])
        if len(tt) < 2:
            continue
        gaps = np.diff(tt)
        big = np.nonzero(gaps > 1.0)[0]
        if len(big):
            cands.append({"sensor": names[code], "code": code, "type": "dropout",
                          "onset": float(tt[int(big[0])] + period[code]),
                          "score": 10.0 * float(gaps[big].sum()), "estimate": None})
    # 2. GLR bias / latency trên innovation bỏ-một-cảm-biến
    cands += glr_candidates(rows)
    # 2b. "Sụp tỉ lệ ghép": lệch lớn (vd. bearing camera lệch ~10σ) đẩy hầu hết số đo ra ngoài cổng giám sát,
    # nên innovation của cảm biến đó gần như biến mất sau onset. Tỉ lệ (số innovation / số đo) sau onset chia
    # cho trước onset < 0,4 là dấu hiệu của bias (latency hay seed sạch chỉ làm tỉ lệ giảm còn ≥ 0,6).
    collapsed = None
    for code, r in (rows or {}).items():
        code = int(code)
        tm = np.sort(t_meas[s_meas == code])
        tr = np.sort(np.asarray(r.get("t", []), float))
        if len(tm) < 100 or len(tr) < 40:
            continue
        best_ratio, best_t = 1.0, None
        for t0 in np.arange(4.0, t_end - 5.0, 0.5):
            m_pre, m_post = np.searchsorted(tm, t0), len(tm) - np.searchsorted(tm, t0)
            r_pre, r_post = np.searchsorted(tr, t0), len(tr) - np.searchsorted(tr, t0)
            if m_pre < 50 or m_post < 50 or r_pre < 20:
                continue
            ratio = (r_post / m_post) / (r_pre / m_pre)
            if ratio < best_ratio:
                best_ratio, best_t = ratio, float(t0)
        if best_t is not None and best_ratio < 0.4 and (collapsed is None or best_ratio < collapsed[1]):
            collapsed = (code, best_ratio, best_t)
    if collapsed is not None:
        code, ratio, t0 = collapsed
        prev = [c for c in cands if c["code"] == code and c["type"] == "bias"]
        est = prev[0]["estimate"] if prev else {"bias": np.zeros(3), "scale": 1.0}
        cands = [c for c in cands if not (c["code"] == code and c["type"] == "bias")]
        cands.append({"sensor": names[code], "code": code, "type": "bias", "onset": t0,
                      "score": max(0.4 / ratio, prev[0]["score"] if prev else 0.0) * 100.0, "estimate": est})

    cands.sort(key=lambda c: -c["score"])
    over = [c for c in cands if c["score"] > 1.0]

    # 3. Kiểm giả thuyết bằng bản sửa: một lỗi bias của LiDAR kéo track nên radar cũng "thấy" lệch (và ngược
    # lại). Với tối đa 3 giả thuyết bias/latency đầu bảng, áp bản sửa của giả thuyết, tính lại innovation
    # bỏ-một-cảm-biến và chọn giả thuyết để lại GLR dư (tổng điểm mọi cảm biến) nhỏ nhất.
    fixable = [c for c in over if c["type"] in ("bias", "latency")][:3]
    if over and over[0]["type"] != "dropout" and collapsed is None and len(fixable) >= 2 and meas.get("ego") is not None:
        from av_lab import scaffold as _K  # import muộn: scaffold import solution
        for c in fixable:
            fix = _K.fix_from(c)
            tau_fix = fix[c["code"]].get("tau", 0.0)
            res = glr_candidates(_K.loo_innovations(meas, fix=fix, tau=tau_fix, lag=0.15))
            per = {}
            for r in res:
                per[r["code"]] = max(per.get(r["code"], 0.0), r["score"])
            c["residual"] = float(sum(per.values()))
        fixable.sort(key=lambda c: c["residual"])
        over = fixable + [c for c in over if c not in fixable]

    if not over:
        return {"sensor": None, "type": None, "onset": None, "score": 0, "code": None, "estimate": None,
                "candidates": []}
    best = over[0]
    return {**{k: best[k] for k in ("sensor", "type", "onset", "score", "code", "estimate")}, "candidates": over}
    # END TODO 8


# =============================================================================== BONUS
def ci_fuse(xa, Pa, xb, Pb, n_grid: int = 101):
    """Covariance intersection (B1): hợp nhất hai ước lượng có tương quan chưa biết.

    ``P⁻¹ = ω Pa⁻¹ + (1 − ω) Pb⁻¹``, ``x = P (ω Pa⁻¹ xa + (1 − ω) Pb⁻¹ xb)``, chọn ``ω ∈ [0, 1]`` cực tiểu
    ``trace(P)`` (lưới ``n_grid`` điểm).

    Returns:
        ``(x, P, omega)``.
    """
    # BEGIN BONUS
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    Ia, Ib = np.linalg.inv(np.asarray(Pa, float)), np.linalg.inv(np.asarray(Pb, float))
    best = None
    for w in np.linspace(0.0, 1.0, int(n_grid)):
        P = np.linalg.inv(w * Ia + (1.0 - w) * Ib)
        tr = float(np.trace(P))
        if best is None or tr < best[0] - 1e-15:
            best = (tr, float(w), P)
    _, w, P = best
    P = 0.5 * (P + P.T)
    x = P @ (w * Ia @ xa + (1.0 - w) * Ib @ xb)
    return x, P, w
    # END BONUS


def oosm_reprocess(history: list, scan: tuple):
    """Xử lý phép đo đến muộn (B2) bằng cách sắp xếp lại và chạy lại.

    Args:
        history: List các mục ``(t, sensor, z, ego, snapshot)`` đã xử lý, tăng dần theo ``t``;
            ``snapshot`` là bản sao tracker NGAY TRƯỚC khi xử lý mục đó.
        scan: ``(t, sensor, z, ego)`` của phép đo đến muộn (``t`` nhỏ hơn thời điểm hiện tại của tracker).

    Returns:
        ``(tracker, new_history)``: tracker sau khi đã chạy lại từ snapshot trước ``t`` với ``scan`` chèn
        đúng thứ tự, và lịch sử mới (snapshot được tạo lại cho các mục đã chạy lại). Dùng
        ``copy.deepcopy`` để sao tracker; mỗi mục chạy bằng ``tracker.predict(t)`` rồi
        ``tracker.update(sensor, t, z, ego)``.
    """
    # BEGIN BONUS
    t, sensor, z, ego = scan
    if not history or t < history[0][0]:
        raise ValueError("phép đo đến muộn hơn cửa sổ lịch sử")
    if t > history[-1][0]:
        raise ValueError("phép đo không đến muộn: dùng predict/update thường")
    k = next(i for i, h in enumerate(history) if h[0] > t)  # chèn trước mục đầu tiên muộn hơn t
    tracker = copy.deepcopy(history[k][4])
    entries = [(t, sensor, z, ego)] + [h[:4] for h in history[k:]]
    new_history = list(history[:k])
    for te, se, ze, ee in entries:
        new_history.append((te, se, ze, ee, copy.deepcopy(tracker)))
        tracker.predict(te)
        tracker.update(se, te, ze, ee)
    return tracker, new_history
    # END BONUS


def cusum(s, nu: float = 1.5, h: float = 4.5):
    """CUSUM một phía (B3): ``g_k = max(0, g_{k-1} + s_k − nu)``, báo động khi ``g_k > h``.

    Args:
        s: Chuỗi thống kê (ví dụ NIS/dof theo thời gian).
        nu: Độ trôi cho phép (lớn hơn trung bình lúc bình thường, ≈ 1).
        h: Ngưỡng báo động (≈ 4–5).

    Returns:
        ``(g (n,), alarm_index)``; ``alarm_index`` là ``None`` nếu không báo động.
    """
    # BEGIN BONUS
    s = np.asarray(s, float).ravel()
    g = np.zeros(len(s))
    acc, alarm = 0.0, None
    for k, v in enumerate(s):
        acc = max(0.0, acc + (v if np.isfinite(v) else nu) - nu)
        g[k] = acc
        if alarm is None and acc > h:
            alarm = k
    return g, alarm
    # END BONUS
