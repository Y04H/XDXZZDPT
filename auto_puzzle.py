# -*- coding: utf-8 -*-
"""
横屏拼图 · 自动放置（scrcpy 投屏 + adb 操作）
==============================================
思路：截图 → 找木框棋盘 → 托盘切出碎片 → 用完成图估算每块碎片该去哪一格
      → adb swipe 拖过去 → **再截一张图核对**：碎片离没离开托盘。
      放下了就继续；没放下（游戏拒绝了）就换下一格再试。
因为是"试了立刻核对"，识别不准也不会把棋盘拼乱，只是会多试几次。

【本次优化：替换匹配内核 + 全局唯一分配】
  旧版在整张参考图上滑窗取邻域最大做粗筛，边缘格（最左列/最顶行）邻域被裁、
  且 TM_CCORR_NORMED 对平色块无区分，导致边缘格被挤出粗筛、系统性认错；
  单块在重复花丛/大面积同色块上也容易模糊。

  新内核：每格预存统一尺寸特征，碎片直接对全部格打分，不再滑窗。
  综合分 = 0.40 颜色逐点 CCOEFF 相关 + 0.20 灰度逐点相关
           + 0.25 5×5 颜色布局 + 0.15 16×16 HSV 直方图。
  另加全局唯一分配（匈牙利）：当前托盘碎片一次性配对到空格，强制一片对一格、
  互不占用，消掉两块抢同一格的歧义；全局推荐格会标注〔全局推荐〕优先试。

  安全网不变：仍是"试了立刻核对，游戏拒绝就换下一格"，识别不准只会多试几次，
  不会把棋盘拼乱。

用法：
    1) pip install opencv-python numpy scipy
    2) 把 adb 放进脚本同目录，或在下面 ADB 填全路径
    3) 放一张完成预览图 ref.png（游戏内截图即可）
    4) 在线： python auto_puzzle.py --dry --debug
       正式： python auto_puzzle.py --debug
    5) 离线自测（不连手机）：
       python auto_puzzle.py --image raw.png --ref ref_art.png --dry --debug
"""
import os
import sys
import time
import argparse
import subprocess
import numpy as np
import cv2

try:
    from scipy.optimize import linear_sum_assignment as _lsa
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

# ============================== 配置 ==============================
ADB = "adb.exe"        # 与脚本同目录就写 adb.exe；否则写全路径
ADB_SERIAL = ""        # 多设备时才填
REF_PATH = "ref.png"   # 完成预览图（整张截图也行，会自动裁木框）
DEBUG_DIR = "debug"
GRID_N = 6            # 棋盘 N×N 格；S=16(4×4) M=32 L=64(8×8) XL=100(10×10)，也可用 --N 覆盖
SWIPE_MS = 400         # 拖动时长(ms)，拖不动就加到 600
SETTLE_SEC = 1.4       # 每次放下后等吸附
MIN_SCORE = 0.42       # 综合置信下限；拿不准先跑 --dry 看分数分布
MAX_TRY_PER_PIECE = 4  # 同一块碎片一轮最多试几个格子
MAX_FAIL = 3           # 同一块碎片连续失败几次就换下一块
MAX_ROUNDS = 80
PANEL_RECT = None                # 手工校准 (x,y,w,h) 归一化；None=自动找木框
TRAY_RECT = None
TRAY_RECT_FALLBACK = [0.05, 0.84, 0.90, 0.13]   # 托盘搜索带归一化(含上下余量)；可用 calibrate.py 调
MIN_MARGIN = 0.030       # 第一名须领先第二名这么多，否则视为"认不准"
CORNER_SCALE = 70.0              # 四角颜色距离归一化尺度（越大越宽松）
ASSIGN_MIN_PIECES = 2      # 托盘至少几片才启用全局唯一分配
ASSIGN_MIN_GAP = 0.020     # 全局推荐格须高出候选次优格的分差，否则不强制采用
EMPTY_CONFIRM_FRAMES = 3    # 托盘检测连续这么多帧都为0才判空；单帧漏检/碎片悬半空不退出
EMPTY_RETRY_DELAY = 0.8    # 判空确认时每次重截前等待秒数（让悬着的碎片落回/放下）
# =================================================================
# 可变状态（替代原来的 globals() 偏移 hack）
STATE = {"offset_x": 0, "offset_y": 0, "panel_base": None}


# ------------------------------ adb ------------------------------
def _adb():
    return [ADB] + (["-s", ADB_SERIAL] if ADB_SERIAL else [])


def screencap():
    """两种通道：先试 exec-out（快）；失败再走"手机存盘 + adb pull"（稳）。"""
    try:
        p = subprocess.Popen(_adb() + ["exec-out", "screencap", "-p"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        data, _ = p.communicate(timeout=20)
        if data:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                return img
    except FileNotFoundError:
        sys.exit("[!] 找不到 adb。把 adb.exe 放到脚本目录，或把顶部 ADB 改成全路径")
    remote = "/sdcard/_pz_shot.png"
    local = os.path.join(os.getcwd(), "_pz_shot.png")
    try:
        subprocess.run(_adb() + ["shell", "screencap", "-p", remote],
                       capture_output=True, timeout=20)
        r = subprocess.run(_adb() + ["pull", remote, local],
                            capture_output=True, timeout=30)
        if os.path.exists(local) and os.path.getsize(local) > 1000:
            img = cv2.imread(local)
            if img is not None:
                return img
        print("[!] 截图失败：", r.stdout.decode("utf-8", "ignore")[:200],
              r.stderr.decode("utf-8", "ignore")[:200])
    except Exception as e:
        print("[!] 截图异常：", e)
    show_devices()
    return None


def show_devices():
    """把 adb devices 的结果打出来，方便判断是没连上还是没授权。"""
    try:
        r = subprocess.run(_adb() + ["devices"], capture_output=True, timeout=15)
        txt = (r.stdout + r.stderr).decode("utf-8", "ignore").strip()
        print("[adb devices]\n" + (txt or "(空) 没检测到设备"))
        if not txt.count("device"):
            print("    提示：手机要开 USB 调试；插上后手机弹窗点【允许】；"
                  "若显示 unauthorized，拔插一次数据线并同意调试授权")
    except Exception as e:
        print("[adb devices] 运行失败：", e)


def swipe(x1, y1, x2, y2, ms=None):
    subprocess.run(_adb() + ["shell", "input", "swipe",
                             str(int(x1)), str(int(y1)),
                             str(int(x2)), str(int(y2)),
                             str(int(ms or SWIPE_MS))], capture_output=True)


# ------------------------------ 工具 ------------------------------
def save(name, img):
    os.makedirs(DEBUG_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(DEBUG_DIR, name), img)


def norm_to_px(rect, shape):
    h, w = shape[:2]
    return (int(rect[0] * w), int(rect[1] * h), int(rect[2] * w), int(rect[3] * h))


def find_wood_frame(img):
    """木色画框的包围盒，失败返回 None。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[:, :, 0] >= 8) & (hsv[:, :, 0] <= 22)
         & (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 150)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:8]:
        x, y, w, h = cv2.boundingRect(c)
        if h == 0 or w < img.shape[1] * 0.2 or not (0.75 < w / h < 1.35):
            continue
        if best is None or w * h > best[2] * best[3]:
            best = (x, y, w, h)
    return best


def inset(box, frac=0.035):
    x, y, w, h = box
    dx, dy = int(w * frac), int(h * frac)
    return (x + dx, y + dy, w - 2 * dx, h - 2 * dy)


def dist_mask(img, base, thr=45):
    """和底色差得多的像素 → 拼图内容。"""
    d = np.abs(img.astype(np.int16) - np.array(base, np.int16)).sum(axis=2)
    return (d > thr).astype(np.uint8)


def match_tmpl(img, templ, mask=None):
    """兼容旧版 OpenCV：带掩码匹配失败时自动退回不带掩码。"""
    if mask is not None:
        mask = np.where(mask > 0, 255, 0).astype(np.uint8)
        try:
            return cv2.matchTemplate(img, templ, cv2.TM_CCORR_NORMED, mask=mask)
        except Exception as e:
            print(f"    [warn] 带掩码匹配不被支持，已退回普通匹配：{str(e)[:120]}")
    return cv2.matchTemplate(img, templ, cv2.TM_CCORR_NORMED)


# --------------------------- 参考完成图 ---------------------------
def load_art(path=REF_PATH):
    """完成图直接用整张。注意：find_wood_frame 是给实时截图定位棋盘用的，
    不能套在完成图上——完成图里没有木框，木色阈值会误命中花丛/背景，
    把参考图裁成一小块，导致匹配基准整体错位。"""
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"[!] 找不到完成图 {path}（把完成预览截图存成这个名字）")
    art = img
    save("ref_art.png", art)
    return art


# ----------------------------- 碎片 -----------------------------
def tray_pieces(frame, tray_rect, debug=False):
    """托盘碎片检测（v3：饱和度列投影，适配浅色碎片 / 横屏）。

    旧版为何在横屏浅色碎片上返回 0：碎片坐在灰色玻璃托架上，颜色很浅
    （蓝天 / 草坡 / 白云），旧掩码 (S>55)|(V<88)|(V>172) 抓不住；旧行带还会
    被棋盘下沿那条高占比带抢走，列剖面在错误行带内找不到段。

    v3：灰托架饱和度很低(S≈20)，彩色碎片饱和度明显更高(S≈70+)。
      1) 掩码 = S>45(彩色) 或 V<88(深色本体) 或 V>185(亮白云块)；
      2) 在托盘窗口内做列方向投影，平滑后取连续高占比列段，近邻合并、按段宽过滤；
      3) 每段中心为抓取点，垂直取段内掩码像素中值位置。
    """
    H, W = frame.shape[:2]
    x, y, w, h = norm_to_px(tray_rect, frame.shape)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 - x0 < 50 or y1 - y0 < 50:
        return []

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1].astype(np.int16)
    V = hsv[:, :, 2].astype(np.int16)
    # 灰托架 S低、V中，被排除；彩色碎片 S高，深色/亮白云另作补充
    mask = ((S > 45) | (V < 88) | (V > 185)).astype(np.uint8)
    roi_m = mask[y0:y1, x0:x1]

    if debug:
        save("tray_mask.png", (roi_m * 255).astype(np.uint8))

    # 列方向投影：碎片横向排成一排，连续彩色列即为一块
    col = roi_m.mean(axis=0)
    sp = np.convolve(col, np.ones(9) / 9.0, mode="same")
    runs, st = [], None
    for i, v in enumerate(sp):
        if v > 0.10 and st is None:
            st = i
        elif v <= 0.10 and st is not None:
            if i - st >= 20:
                runs.append((x0 + st, x0 + i))
            st = None
    if st is not None and len(sp) - st >= 20:
        runs.append((x0 + st, x0 + len(sp)))

    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < 30:
            merged[-1] = (merged[-1][0], r[1])
        else:
            merged.append(r)
    merged = [(u, v) for u, v in merged if 40 <= v - u <= 220]
    if not merged:
        return []

    out = []
    for u, v in merged:
        sub = mask[y0:y1, u:v]
        ys, _ = np.where(sub > 0)
        if len(ys) >= 5:
            gy0, gy1 = int(ys.min()) + y0, int(ys.max()) + y0
            cy = (gy0 + gy1) / 2.0
        else:
            cy = (y0 + y1) / 2.0
        cx = (u + v) / 2.0
        half_x = int((v - u) / 2) + 6
        bx0 = max(0, int(cx - half_x)); bx1 = min(W, int(cx + half_x))
        bh = max(40, int((v - u) * 0.9))
        by0 = max(0, int(cy - bh // 2)); by1 = min(H, int(cy + bh // 2))
        if bx1 - bx0 < 20 or by1 - by0 < 20:
            continue
        crop = frame[by0:by1, bx0:bx1].copy()
        m = mask[by0:by1, bx0:bx1] * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        nn, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        if nn > 1:
            k = 1 + int(np.argmax(stats[1:, 4]))
            keep = (lab == k).astype(np.uint8) * 255
            if keep.sum() > 0:
                m = keep
        out.append({
            "cx": float(cx), "cy": float(cy),
            "grab": (float(cx), float(cy)),
            "crop": crop, "mask": m,
            "sig": cv2.cvtColor(cv2.resize(crop, (8, 8)), cv2.COLOR_BGR2RGB)
                    .reshape(-1).astype(np.int16),
        })
    return out


def piece_key(p):
    """碎片指纹：8x8 缩略图均值块，避免用坐标（托盘点会重排）。"""
    q = (p["sig"] // 32).astype(np.int16)
    return tuple(q.tolist())


# --------------------- 四角颜色特征（本次新增） ---------------------
def _mean_color(sub, mask=None):
    if mask is not None and mask.sum() > 0:
        return sub[mask].mean(0)
    if sub.size == 0:
        return np.zeros(3, dtype=np.float32)
    return sub.reshape(-1, 3).mean(0)


def piece_corner_colors(crop, mask):
    """碎片本体正方形四角的平均颜色，返回 4×3(BGR)；空角用整体均值兜底。"""
    x0, y0, side = core_square(mask)
    side = max(side, 12)
    x0 = max(0, x0); y0 = max(0, y0)
    r = max(4, int(side * 0.12))
    H, W = crop.shape[:2]
    overall = _mean_color(crop, mask > 0)
    corners = [(x0, y0), (x0 + side, y0), (x0, y0 + side), (x0 + side, y0 + side)]
    cols = []
    for cx, cy in corners:
        xa, xb = max(0, cx - r), min(W, cx + r)
        ya, yb = max(0, cy - r), min(H, cy + r)
        sub = crop[ya:yb, xa:xb]
        msub = mask[ya:yb, xa:xb]
        c = _mean_color(sub, msub > 0)
        if not np.isfinite(c).all() or (msub.size and msub.sum() == 0):
            c = overall
        cols.append(c)
    return np.array(cols, dtype=np.float32)


def ref_cell_corners(art, rect, inset_frac=0.12):
    """参考图某格四角的平均颜色，返回 4×3(BGR)。"""
    x0, y0, x1, y1 = rect
    W, H = x1 - x0, y1 - y0
    pts = [(x0 + W * inset_frac, y0 + H * inset_frac),
           (x1 - W * inset_frac, y0 + H * inset_frac),
           (x0 + W * inset_frac, y1 - H * inset_frac),
           (x1 - W * inset_frac, y1 - H * inset_frac)]
    cols = []
    for px, py in pts:
        patch = art[int(py - 6):int(py + 6), int(px - 6):int(px + 6)]
        cols.append(_mean_color(patch))
    return np.array(cols, dtype=np.float32)


def corner_similarity(a, b):
    """两组四角颜色的相似度 0~1，越大越像。"""
    d = np.linalg.norm(a - b, axis=1).mean()
    return float(np.exp(-d / CORNER_SCALE))


# ----------------------------- 匹配 -----------------------------
def core_square(mask):
    """取碎片"本体正方形"：距离变换找内接方，排除外凸榫头。返回 (x0,y0,side)。"""
    ys, xs = np.where(mask > 0)
    bw = xs.max() - xs.min() + 1
    bh = ys.max() - ys.min() + 1
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, v, _, p = cv2.minMaxLoc(dt)
    side = int(2 * v)
    # v 过小或算出的边比碎片外框还大 → 视为异常，退回外框
    if v < 4 or side > max(bw, bh) + 10:
        side = min(bw, bh)
        return int(xs.min()), int(ys.min()), int(side)
    return int(p[0] - side // 2), int(p[1] - side // 2), side


def masked_ncc(T, R, M):
    """手动掩码 NCC（兼容旧版 OpenCV），返回 0~1。"""
    m = M.astype(bool)
    if m.sum() < 20:
        return 0.0
    Tf = T.astype(np.float32)
    Rf = R.astype(np.float32)
    if Tf.ndim == 2:
        Tf = Tf[:, :, None]
        Rf = Rf[:, :, None]
    chans = []
    for ch in range(Tf.shape[2]):
        t = Tf[:, :, ch][m]
        r = Rf[:, :, ch][m]
        t0, r0 = t - t.mean(), r - r.mean()
        denom = np.sqrt((t0 ** 2).sum() * (r0 ** 2).sum())
        if denom < 1e-6:
            chans.append(0.0)
            continue
        chans.append(float(np.clip((t0 * r0).sum() / denom, -1, 1)))
    return float(np.clip((np.mean(chans) + 1) / 2, 0, 1))


def block_color_vec(img, mask, g=3):
    """3×3 分块平均颜色，保留颜色空间布局。"""
    h, w = mask.shape[:2]
    m = mask > 0
    gm = img[m].mean(axis=0) if m.sum() > 0 else np.zeros(3)
    vec = []
    for i in range(g):
        for j in range(g):
            y0, y1 = i * h // g, (i + 1) * h // g
            x0, x1 = j * w // g, (j + 1) * w // g
            bm = m[y0:y1, x0:x1]
            vec.append(img[y0:y1, x0:x1][bm].mean(0) if bm.sum() >= 5 else gm)
    v = np.array(vec, dtype=np.float32)
    nv = np.linalg.norm(v, axis=1, keepdims=True)
    nv[nv < 1e-6] = 1.0
    return (v / nv).flatten()


def block_corr(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.clip((a * b).sum() / (na * nb), 0, 1))


# -------------------- 新匹配内核：直接全格特征打分 --------------------
FEAT_SIZE = 96          # 碎片/格子统一缩放到的边长，做逐点相关
HIST_BINS = [16, 16]    # HSV 直方图桶数（比旧版 12 更细）


def ccoeff_ncc(a, b):
    """逐点 CCOEFF_NORMED（去均值相关），比旧版 TM_CCORR_NORMED 对
    平色块/亮度偏移稳健。彩色多通道取均值，灰度单通道直接算。返回 0~1。"""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    if a.ndim == 2:
        a = a[:, :, None]
        b = b[:, :, None]
    chans = []
    for k in range(a.shape[2]):
        x, y = a[:, :, k], b[:, :, k]
        x0, y0 = x - x.mean(), y - y.mean()
        denom = np.sqrt((x0 ** 2).sum() * (y0 ** 2).sum())
        chans.append(0.0 if denom < 1e-6 else float((x0 * y0).sum() / denom))
    return float(np.clip((np.mean(chans) + 1) / 2, 0, 1))


def _body_bbox(crop):
    """从 crop 自身按颜色重找碎片本体：排除灰托架/纯黑背景，取最大连通块的紧包围盒。
    返回 (x0,y0,x1,y1)，找不到返回整图。"""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1].astype(np.int16); V = hsv[:, :, 2].astype(np.int16)
    m = ((S > 45) | (V < 90) | (V > 185)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        k = 1 + int(np.argmax(stats[1:, 4]))
        ys, xs = np.where(lab == k)
        if len(xs) >= 15:
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            # 彩色连通块占比过小（只是一片叶子/杂点）→ 不框，退回整图
            if (x1 - x0) * (y1 - y0) >= 0.25 * crop.shape[0] * crop.shape[1]:
                return x0, y0, x1, y1
    return 0, 0, crop.shape[1], crop.shape[0]


def piece_descriptor(piece):
    """从碎片 crop 按颜色重找本体 → 统一尺寸描述符 (T, Tg, b5, hist16)。
    提取不到时返回 None。"""
    crop = piece["crop"]
    x0, y0, x1, y1 = _body_bbox(crop)
    core = crop[y0:y1, x0:x1]
    if core.size == 0 or core.shape[0] < 8 or core.shape[1] < 8:
        return None
    T = cv2.resize(core, (FEAT_SIZE, FEAT_SIZE), interpolation=cv2.INTER_AREA)
    Tg = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY)
    b5 = block_color_vec(T, np.full(T.shape[:2], 255, np.uint8), g=5)
    th = cv2.calcHist([cv2.cvtColor(T, cv2.COLOR_BGR2HSV)], [0, 1], None,
                      HIST_BINS, [0, 180, 0, 256])
    cv2.normalize(th, th, 0, 1, cv2.NORM_MINMAX)
    return T, Tg, b5, th


def score_piece_cell(desc, cell):
    """一片碎片描述符 vs 一格预存特征 → 综合分 0~1。
    0.40 颜色逐点相关 / 0.20 灰度逐点相关 / 0.25 5×5颜色布局 / 0.15 HSV直方图。"""
    _, _, _, hist, _, _, B, Bg, b5 = cell
    T, Tg, b5p, th = desc
    sc_color = ccoeff_ncc(T, B)
    sc_gray = ccoeff_ncc(Tg, Bg)
    sc_b5 = block_corr(b5p, b5)
    sc_h = max(0.0, cv2.compareHist(th, hist, cv2.HISTCMP_CORREL))
    return 0.40 * sc_color + 0.20 * sc_gray + 0.25 * sc_b5 + 0.15 * sc_h


def build_cell_index(art, n):
    """预切完成图每格，并一次性预存该格用于匹配的特征：
    内缩 BGR 补丁、灰度补丁、5×5 颜色块向量、16×16 HSV 直方图、四角颜色。
    碎片匹配时直接取用，不再每片重复计算。
    """
    H, W = art.shape[:2]
    cw, ch = W / n, H / n
    cells = []
    art_hsv = cv2.cvtColor(art, cv2.COLOR_BGR2HSV)
    f = 0.06
    for r in range(n):
        for c in range(n):
            x0, y0 = int(c * cw), int(r * ch)
            x1, y1 = int((c + 1) * cw), int((r + 1) * ch)
            ix0, iy0 = int(x0 + cw * f), int(y0 + ch * f)
            ix1, iy1 = int(x1 - cw * f), int(y1 - ch * f)
            patch_bgr = art[iy0:iy1, ix0:ix1]
            patch_hsv = art_hsv[iy0:iy1, ix0:ix1]
            hist = cv2.calcHist([patch_hsv], [0, 1], None, HIST_BINS,
                                [0, 180, 0, 256])
            cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
            # 统一尺寸的 BGR / 灰度，供逐点 CCOEFF 相关
            B = cv2.resize(patch_bgr, (FEAT_SIZE, FEAT_SIZE),
                           interpolation=cv2.INTER_AREA)
            Bg = cv2.cvtColor(B, cv2.COLOR_BGR2GRAY)
            b5 = block_color_vec(B, np.full(B.shape[:2], 255, np.uint8), g=5)
            corners = ref_cell_corners(art, (x0, y0, x1, y1))
            cells.append((r, c, (x0, y0, x1, y1), hist, patch_bgr, corners,
                          B, Bg, b5))
    return cells, cw, ch


def locate_candidates(piece, art_bgr=None, art_gray=None, art_edge=None,
                      cells=None, cw=None, ch=None, n=None, topk=4):
    """直接全格特征打分（替换旧版滑窗粗筛 + 精排）。

    旧版在整张参考图上滑窗取邻域最大：边缘格（最左列/最顶行）邻域被裁、
    且 TM_CCORR_NORMED 对平色块无区分，导致边缘格被挤出粗筛、系统性认错。
    新版对每格直接算统一特征相关，不再滑窗。
    返回 [(综合分,(r,c),(px,py),四角sim), ...]，按综合分降序。
    art_bgr/gray/edge 为兼容旧调用而保留，新内核不再使用。
    """
    desc = piece_descriptor(piece)
    if desc is None:
        return []
    crop = piece["crop"]
    mask = piece["mask"]
    scored = []
    for cell in cells:
        r, c, rect = cell[0], cell[1], cell[2]
        ccorn = cell[5]
        s = score_piece_cell(desc, cell)
        x0, y0, x1, y1 = rect
        px = (x0 + x1) / 2.0
        py = (y0 + y1) / 2.0
        csim = corner_similarity(piece_corner_colors(crop, mask), ccorn)
        scored.append((float(s), (r, c), (px, py), float(csim)))
    scored.sort(key=lambda t: -t[0])
    return scored[:topk]


def global_assign(pieces, cells, occupied):
    """托盘碎片 → 未占格 的唯一最优分配（匈牙利算法）。

    单块特征在重复花丛/大面积同色块上会模糊，但"一局里一片碎片只能落一格、
    一格只能放一片"。把当前托盘碎片一次性配对到空格，强制互不占用，
    两块抢同一格的歧义会被全局解消。
    返回 {piece_index: (r,c)}；碎片过少、无空格、无 scipy 时返回 {}。
    """
    if not _HAVE_SCIPY or len(pieces) < ASSIGN_MIN_PIECES:
        return {}
    descs = [piece_descriptor(p) for p in pieces]
    valid = [i for i, d in enumerate(descs) if d is not None]
    if len(valid) < ASSIGN_MIN_PIECES:
        return {}
    free = [c for c in cells if (c[0], c[1]) not in occupied]
    if not free:
        return {}
    rows, cols = valid, free
    BIG = 1e4
    C = np.full((len(rows), len(cols)), BIG, dtype=np.float64)
    for ii, pi in enumerate(rows):
        d = descs[pi]
        for jj, cell in enumerate(cols):
            C[ii, jj] = -score_piece_cell(d, cell)
    ri, ci = _lsa(C)
    recommend = {}
    for ii, jj in zip(ri, ci):
        if C[ii, jj] > -ASSIGN_MIN_GAP:
            continue  # 配对分不够突出，不强制采用
        recommend[rows[ii]] = (cols[jj][0], cols[jj][1])
    return recommend


def panel_box(frame):
    if PANEL_RECT:
        return norm_to_px(PANEL_RECT, frame.shape)
    box = find_wood_frame(frame)
    if box:
        return inset(box)
    sys.exit("[!] 找不到棋盘木框，请用 calibrate.py 量出 PANEL_RECT 填进配置")


def measure_offset(frame, tx, ty, win):
    """量出刚放下的那块实际落在哪里，返回 (dx, dy)。"""
    H, W = frame.shape[:2]
    x0, y0 = max(0, int(tx - win)), max(0, int(ty - win))
    x1, y1 = min(W, int(tx + win)), min(H, int(ty + win))
    sub = frame[y0:y1, x0:x1]
    if sub.size == 0:
        return None
    base = STATE["panel_base"] if STATE["panel_base"] is not None else \
        np.median(sub.reshape(-1, 3), axis=0)
    m = dist_mask(sub, base, 55)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if m.mean() < 0.35:
        return None
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    _, v, _, pt = cv2.minMaxLoc(dt)
    if v < 5:
        return None
    cx, cy = x0 + pt[0], y0 + pt[1]
    return (cx - tx, cy - ty)


def occupied_cells(frame, pbox, n):
    """已占格识别：用更严的色差阈值，只认内部明显不是底色的格子，
    避免把棋盘外圈的熊猫/竹装饰背景误判成已占。"""
    x, y, w, h = pbox
    # 先去掉外圈一格的装饰边，只在内部判定
    cw, chh = w / n, h / n
    inner_x0 = x + int(cw * 1.0)
    inner_y0 = y + int(chh * 1.0)
    inner_x1 = x + w - int(cw * 1.0)
    inner_y1 = y + h - int(chh * 1.0)
    inner = frame[inner_y0:inner_y1, inner_x0:inner_x1]
    if inner.size == 0:
        return set()
    base = np.median(inner.reshape(-1, 3), axis=0)
    STATE["panel_base"] = base
    occ = set()
    for r in range(1, n - 1):
        for c in range(1, n - 1):
            cell = frame[int(y + r * chh):int(y + (r + 1) * chh),
                         int(x + c * cw):int(x + (c + 1) * cw)]
            if cell.size and dist_mask(cell, base, 70).mean() > 0.40:
                occ.add((r, c))
    return occ


# ----------------------------- 主流程 ---------------------------
def prepare(art_path=REF_PATH):
    art = load_art(art_path)
    art_gray = cv2.GaussianBlur(cv2.cvtColor(art, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    art_edge = cv2.Canny(art_gray, 60, 140)
    cells, cw_ref, ch_ref = build_cell_index(art, GRID_N)
    return art, art_gray, art_edge, cells, cw_ref, ch_ref


def report_once(frame, art, art_gray, art_edge, cells, cw_ref, ch_ref, n, debug=False):
    """离线/单次：对每个托盘碎片打印候选，不拖拽。"""
    pbox = panel_box(frame)
    tray = TRAY_RECT or TRAY_RECT_FALLBACK
    pieces = tray_pieces(frame, tray, debug)
    occupied = occupied_cells(frame, pbox, n)
    print(f"[*] 棋盘 {pbox}，网格 {n}x{n}，托盘碎片 {len(pieces)} 块，已占 {len(occupied)} 格")
    recommend = global_assign(pieces, cells, occupied)
    for idx, p in enumerate(pieces):
        key = piece_key(p)
        try:
            cand = locate_candidates(p, art, art_gray, art_edge, cells,
                                     cw_ref, ch_ref, n, topk=MAX_TRY_PER_PIECE + 2)
        except Exception as e:
            print(f"  [warn] 碎片匹配异常：{str(e)[:120]}")
            continue
        cand = [t for t in cand if t[0] >= MIN_SCORE and t[1] not in occupied]
        rec_cell = recommend.get(idx)
        rec_mark = f"〔全局推荐→{rec_cell}〕" if rec_cell is not None else ""
        if not cand:
            print(f"  碎片 @({p['cx']:.0f},{p['cy']:.0f}) 无达标候选 {rec_mark}")
            continue
        top = [(round(v, 3), cell, round(csim, 2)) for v, cell, _px, csim in cand[:3]]
        marg = cand[0][0] - cand[1][0] if len(cand) > 1 else 0.0
        tag = "" if marg >= MIN_MARGIN else "  (认不准)"
        print(f"  碎片 @({p['cx']:.0f},{p['cy']:.0f}) → {top} 领先{marg:+.3f}{tag} {rec_mark}")
        if debug:
            save(f"piece_{int(p['cx'])}.png", p["crop"])


def detect_only(frame, debug=False):
    """诊断模式：只跑托盘检测，打印块数并画框存图，用来调 TRAY_RECT。"""
    tray = TRAY_RECT or TRAY_RECT_FALLBACK
    pieces = tray_pieces(frame, tray, debug=True)
    print(f"[*] 托盘检测到 {len(pieces)} 块碎片（TRAY_RECT={tray}）")
    vis = frame.copy()
    for p in pieces:
        mk = p["mask"] > 0
        if mk.any():
            ys, xs = np.where(mk)
            bx0 = int(p["cx"] - p["crop"].shape[1] / 2 + xs.min())
            bx1 = int(p["cx"] - p["crop"].shape[1] / 2 + xs.max())
            by0 = int(p["cy"] - p["crop"].shape[0] / 2 + ys.min())
            by1 = int(p["cy"] - p["crop"].shape[0] / 2 + ys.max())
            cv2.rectangle(vis, (bx0, by0), (bx1, by1), (0, 0, 255), 3)
        cv2.circle(vis, (int(p["grab"][0]), int(p["grab"][1])), 8, (0, 0, 255), -1)
        cv2.circle(vis, (int(p["grab"][0]), int(p["grab"][1])), 16, (0, 255, 0), 2)
        cv2.putText(vis, f"{p['cx']:.0f}", (int(p["cx"]), int(p["cy"]) - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    save("detect_result.png", vis)
    print("    已存 debug/detect_result.png（绿圈=抓取点）；0 块就去 calibrate.py 框托盘条")


def main(dry=False, debug=False, image=None, ref=REF_PATH, detect=False):
    # 诊断模式：只检测托盘，不需要完成图
    if detect:
        frame = cv2.imread(image) if image else screencap()
        if frame is None:
            sys.exit("[!] 拿不到画面：用 --image 传本地图，或确认 adb 连上")
        detect_only(frame, debug)
        return

    art, art_gray, art_edge, cells, cw_ref, ch_ref = prepare(ref)
    n = GRID_N

    # 离线模式：读图代替 adb，只出候选不操作
    if image:
        frame = cv2.imread(image)
        if frame is None:
            sys.exit(f"[!] 读不到图片 {image}")
        report_once(frame, art, art_gray, art_edge, cells, cw_ref, ch_ref, n, debug)
        return

    first = screencap()
    if first is None:
        sys.exit("[!] 截图失败，先确认 adb devices 能列出设备")
    save("raw.png", first)
    pbox = panel_box(first)
    print(f"[*] 屏幕 {first.shape[1]}x{first.shape[0]}，棋盘 {pbox}，网格 {n}x{n}")

    tried = {}
    fails = {}
    last_count = None
    pending = None
    pending_drop = None
    last_occ = set()
    placed_ok = 0

    for k in range(MAX_ROUNDS):
        frame = screencap()
        if frame is None:
            time.sleep(1)
            continue
        pieces = tray_pieces(frame, TRAY_RECT or TRAY_RECT_FALLBACK, debug)
        n_pieces = len(pieces)
        if n_pieces == 0:
            # 单帧漏检很常见：行带/列剖面阈值抖动、碎片刚被抓起悬在半空、
            # 窗口没盖住剩余碎片。连续多帧都为0才认定托盘真的空，期间重截确认。
            confirmed_empty = True
            for _ in range(EMPTY_CONFIRM_FRAMES):
                time.sleep(EMPTY_RETRY_DELAY)
                f2 = screencap()
                if f2 is None:
                    continue
                p2 = tray_pieces(f2, TRAY_RECT or TRAY_RECT_FALLBACK, debug)
                if len(p2) > 0:
                    frame, pieces, n_pieces = f2, p2, len(p2)
                    confirmed_empty = False
                    break
            if confirmed_empty:
                if placed_ok == 0 and k == 0:
                    print("[!] 托盘检测到 0 块碎片（不是真的空）。")
                    print("    请运行 python calibrate.py 框准【底部托盘条】，把 TRAY_RECT 填进配置；")
                    print("    或检查 --debug 里的 debug/tray_mask.png 看检测窗口对不对。")
                else:
                    print("[*] 托盘已连续多帧为空，全部放完。")
                    print("    若底部明明还有碎片没被拖走：说明托盘窗口没盖住剩余碎片，")
                    print("    跑 python auto_puzzle.py --detect --debug 看 debug/detect_result.png 的碎片框，")
                    print("    或用 --tray x,y,w,h 归一化重新框住整排碎片后再跑。")
                break

        # 核对上一轮
        if pending is not None and k > 0:
            key, cell = pending
            struck = n_pieces < last_count
            if not struck:
                occ_now = occupied_cells(frame, pbox, n)
                struck = cell in occ_now and cell not in last_occ
            if struck:
                placed_ok += 1
                print(f"    [√] 格{cell} 放上了（已成功 {placed_ok} 块）")
                if pending_drop is not None:
                    d = measure_offset(frame, pending_drop[0], pending_drop[1],
                                       int(pbox[2] / n * 1.1))
                    if d is not None and 3 < (abs(d[0]) + abs(d[1])) < 80:
                        STATE["offset_x"] += int(round(d[0] * 0.5))
                        STATE["offset_y"] += int(round(d[1] * 0.5))
                        print(f"    自动校正偏移 dx={d[0]:+.0f} dy={d[1]:+.0f} "
                              f"→ OFFSET=({STATE['offset_x']},{STATE['offset_y']})")
            else:
                tried.setdefault(key, set()).add(cell)
                fails[key] = fails.get(key, 0) + 1
                print(f"    [x] 格{cell} 不接受这块（已失败 {fails[key]} 次）")
            pending = None

        occ = occupied_cells(frame, pbox, n)
        last_occ = occ

        if debug:
            vis = frame.copy()
            cw, chh = pbox[2] / n, pbox[3] / n
            for r in range(n):
                for c in range(n):
                    col = (80, 80, 220) if (r, c) in occ else (190, 190, 190)
                    cv2.rectangle(vis, (int(pbox[0] + c * cw), int(pbox[1] + r * chh)),
                                  (int(pbox[0] + (c + 1) * cw), int(pbox[1] + (r + 1) * chh)),
                                  col, 1)
            for p in pieces:
                cv2.circle(vis, (int(p["grab"][0]), int(p["grab"][1])), 6, (0, 0, 255), -1)
                cv2.circle(vis, (int(p["grab"][0]), int(p["grab"][1])), 12, (0, 255, 255), 2)
            save("board_state.png", vis)

        chosen = None
        if k == 0:
            print(f"[*] 托盘 {n_pieces} 块，棋盘已占 {len(occ)} 格 / 共 {n * n} 格")
        # 全局唯一分配：当前托盘碎片一次性配对到空格，消掉两块抢同一格的歧义
        recommend = global_assign(pieces, cells, occ)
        for idx, p in enumerate(pieces):
            key = piece_key(p)
            if fails.get(key, 0) >= MAX_FAIL:
                continue
            try:
                cand = locate_candidates(p, art, art_gray, art_edge, cells,
                                        cw_ref, ch_ref, n,
                                        topk=MAX_TRY_PER_PIECE + 2)
            except Exception as e:
                print(f"    [warn] 碎片匹配异常，跳过该块：{str(e)[:120]}")
                cand = []
            cand = [t for t in cand
                    if t[0] >= MIN_SCORE and t[1] not in occ
                    and t[1] not in tried.get(key, set())]
            # 全局推荐格：若单块候选里也认可，置顶并给予选片加成
            rec_cell = recommend.get(idx)
            rec_top = False
            if rec_cell is not None and rec_cell not in occ \
                    and rec_cell not in tried.get(key, set()):
                rec_entry = next((t for t in cand if t[1] == rec_cell), None)
                if rec_entry is not None and rec_entry[0] >= MIN_SCORE * 0.8:
                    cand = [rec_entry] + [t for t in cand if t[1] != rec_cell]
                    rec_top = True
            if len(cand) > 1 and cand[0][0] - cand[1][0] < MIN_MARGIN and not rec_top:
                print(f"    [~] 认不准：第一名{cand[0][0]:.3f} 仅领先 {cand[0][0]-cand[1][0]:.3f}，仍按顺序试")
            cand = cand[:MAX_TRY_PER_PIECE]
            if not cand:
                continue
            sel_score = cand[0][0] + (0.05 if rec_top else 0.0)
            if chosen is None or sel_score > chosen[3]:
                chosen = (p, key, cand, sel_score, rec_top)

        if chosen is None:
            print("[!] 没有可试的组合了，停止。可能是 GRID_N / 完成图 不对。")
            break

        p, key, cand, _sel, rec_top = chosen
        cw, chh = pbox[2] / n, pbox[3] / n
        best_v, (br, bc), (apx, apy), csim = cand[0]
        tx = pbox[0] + apx / art.shape[1] * pbox[2] + STATE["offset_x"]
        ty = pbox[1] + apy / art.shape[0] * pbox[3] + STATE["offset_y"]
        tx = min(max(tx, pbox[0] + bc * cw + cw * 0.15),
                 pbox[0] + (bc + 1) * cw - cw * 0.15)
        ty = min(max(ty, pbox[1] + br * chh + chh * 0.15),
                 pbox[1] + (br + 1) * chh - chh * 0.15)
        tag = "〔全局推荐〕" if rec_top else ""
        print(f"--- 第 {k + 1} 轮：托盘 {n_pieces} 块，试 碎片({p['cx']:.0f},{p['cy']:.0f})"
              f" → 格({br},{bc}){tag}  分数 {best_v:.3f} 四角sim {csim:.2f} ---")

        if debug:
            vis = frame.copy()
            cv2.circle(vis, (int(p["grab"][0]), int(p["grab"][1])), 6, (0, 0, 255), -1)
            cv2.circle(vis, (int(p["grab"][0]), int(p["grab"][1])), 14, (0, 0, 255), 2)
            cv2.circle(vis, (int(tx), int(ty)), 14, (0, 255, 0), 3)
            cv2.putText(vis, f"({br},{bc})", (int(tx) + 16, int(ty)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            save(f"round_{k + 1:02d}.png", vis)

        if dry:
            print("    [预演] 不操作。候选：",
                  [(round(v, 3), kk, round(cs, 2)) for v, kk, _px, cs in cand])
            time.sleep(0.3)
            break

        pending = (key, (br, bc))
        pending_drop = (tx, ty)
        last_count = n_pieces
        swipe(p["grab"][0], p["grab"][1], tx, ty)
        time.sleep(SETTLE_SEC)
    print("[*] 结束。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="只算不操作")
    ap.add_argument("--debug", action="store_true", help="存调试图")
    ap.add_argument("--image", help="离线模式：本地棋盘截图，不连 adb")
    ap.add_argument("--ref", default=REF_PATH, help="完成图路径（默认 ref.png）")
    ap.add_argument("--N", type=int, default=GRID_N, help="网格 N×N")
    ap.add_argument("--detect", action="store_true", help="只诊断托盘检测，不匹配不拖拽")
    ap.add_argument("--tray", help="手动框托盘条：归一化 x,y,w,h（0~1），如 0.187,0.855,0.64,0.095")
    a = ap.parse_args()
    GRID_N = a.N
    if a.tray:
        try:
            TRAY_RECT = [float(t) for t in a.tray.split(",")]
            if len(TRAY_RECT) != 4:
                raise ValueError
        except ValueError:
            sys.exit("[!] --tray 格式应为 4 个 0~1 的数：x,y,w,h")
    main(dry=a.dry, debug=a.debug, image=a.image, ref=a.ref, detect=a.detect)
