# -*- coding: utf-8 -*-
"""
汽水音乐 —— 自动看广告领时长（纯文字识别版 v2）
==================================================

本版只做一件事：**把屏幕上写着什么读准，再决定点不点**。
不使用任何图片模板、颜色或图标匹配，全部判断来自 OCR 文字。

相比旧版的三处关键修改
--------------------------------------------------
1) 纯文字 + 降置信度
   旧版 OCR_SCORE=0.5。小字、浅色字（如右上角倒计时）常被直接丢掉，
   于是「看不清 → 乱点」。本版把收字门槛降到 0.35 先把字收进来，
   再用**文本等式**严格筛，真正点击前还要求 >= 0.42。

2) ★「可领取」不点，「领取」才点（核心需求）
   屏幕上同时存在两类文字：
     · 提示语：「10秒后可领取奖励」「再看2个视频提前得」「第10日免费听」
     · 按钮  ：「领取奖励」「继续观看」
   旧版的模糊匹配是「目标字都出现过就算命中」，导致
   「10秒后可领取**奖励**」被当成按钮 → 点在说明文字上（点了没反应，死循环）。
   本版规则：
     - 含「可领取 / 再看 / 提前得 / 免费听 / 秒后」→ 一律不点，只等待
     - 只有整行文字**等于**「领取奖励」这类按钮文案时才点
     - 长度差超过 1 个字直接判死（长句子永远不可能是按钮）

3) ★ 错位容错（界面把按钮拆成几块）
   APP 有时把按钮文字渲染成「领」+「取奖励」两个分开的识别框，
   单框比对必然失败。本版先按行把相邻碎片拼回整行，再判断。
   拼接只合并水平间隙小于约 1 个字高的碎片，不会把
   「坚持退出 | 换一个」并成一行。

另外保留的防护
--------------------------------------------------
· 同屏防呆：连续多轮文字完全一致就不再重复点（旧版曾对同一帧连点 47 次）
· 同坐标去重：6 秒内不在同一位置重复点击
· 只点屏幕中部区域，避开右上角「×」和底部广告 banner
· 「领取成功」是到账提示，点了没意义还可能误触 ×，不点
· 「继续互动」是广告互动引导，点了可能跳落地页，不点

用法
--------------------------------------------------
    python qishui_auto.py              # 正常运行
    python qishui_auto.py --selftest   # 离线回放 debug_clicks 里的历史截图，只判定不点
    QISHUI_DRY=1 python qishui_auto.py # 实时识别但不点击
"""

import cv2
import numpy as np
import subprocess
import time
import re
import os
import sys
import difflib
from datetime import datetime

from rapidocr_onnxruntime import RapidOCR

# ============================ 配置区 ============================

# --- OCR 置信度 ---
# 收字门槛（低）：先把可能带错字的候选都收进来
OCR_SCORE = 0.35
# 真正点击前的门槛（高一点，防手抖）
CLICK_MIN_SCORE = 0.42
# 文本相似度阈值（1.0 = 完全相同）
TEXT_SIM_MIN = 0.70
# 四字以内的短按钮（如「领取成功」）允许更松：
# 右上角那枚药丸按钮幅面很小，OCR 常吃掉或认错 1 个字（「领耶功」「领取功」）
SHORT_LABEL_SIM = 0.66

# --- 时序 ---
POLL_INTERVAL = 1.2
CLICK_COOLDOWN = 2.0
# 同一坐标在该秒数内不重复点
CLICK_DEDUP_SEC = 6.0
# 「领取成功」这是「一次性」动作：点完就该消失/到账。
# 若点完界面没变，说明还没生效，慢一点重试，别每轮都点。
CLAIM_RETRY_SEC = 20.0
# 同一目标连着点这么多次界面都没变化，就认为卡住，按返回继续下一轮任务
MAX_SAME_TARGET_CLICKS = 2

# --- 可点的按钮文案 ---
# 顺序即优先级。「领取奖励」是中央大按钮，排最前。
#   「领取成功」是右上角那枚药丸按钮：倒计时走完「33秒后可领取奖励」会变成「领取成功」，
#    必须点它才真正到账。它右边紧贴一个 × 关闭键，所以点击点要往左偏（见 click_point_for）。
CLICK_TARGETS = ["领取奖励", "领取成功", "继续观看"]
TARGET_ALIASES = {
    "领取奖励": ["领取奖励", "立即领取", "点击领取", "领取福利", "领取"],
    "领取成功": ["领取成功", "领取完成", "领取"],
    "继续观看": ["继续观看", "继续看"],
}

# --- 互动引导按钮：平时绝不点，只在倒计时冻结时当作「解冻」手段 ---
# 汽水的互动广告会弹「完成互动，双奖励福利 / 继续互动」，此时倒计时停住不动，
# 必须点一下才会继续走。若一直不点，就会永远卡在「10秒后可领取奖励」。
INTERACT_TARGETS = ["继续互动"]
INTERACT_ALIASES = {
    "继续互动": ["继续互动", "继续参与", "去互动"],
}
# 倒计时/画面连续多少轮完全没变化，才认为「冻住了」，去点一次互动按钮
STUCK_REACT_ROUNDS = 12
# 解冻点击的最小间隔（秒），防止连续狂点
INTERACT_COOLDOWN = 10.0

# --- 出现这些词的整行 = 提示语 / 无关控件，绝不点击 ---
# 注意 "可领取" 必须在，它正是「还不能领」的标志
# 注意 不要 把「领取成功」放进来：它是右上角真正可点的领取按钮
BLOCK_WORDS = (
    "可领取", "再看", "提前得", "提前领", "免费听", "秒后", "秒可",
    "倒计时", "解锁", "坚持退出", "换一个", "查看详情", "立即打开",
    "立即下载", "立即使用", "上滑", "反馈", "品牌优选", "商家热卖",
    "好评", "优惠", "满", "券", "广告",
)

# --- 出现这些词说明「还在广告流程里」，此时不该按返回键 ---
AD_CONTEXT_HINTS = (
    "广告", "反馈", "坚持退出", "继续互动", "继续观看", "领取",
    "可领取", "免费时长", "分钟", "再看", "免费听", "短剧", "详情", "视频",
)

# --- 图像 / 区域 ---
OCR_MAX_WIDTH = 720
TARGET_ROI = {
    "领取奖励": {"x": (0.20, 0.80), "y": (0.28, 0.82)},
    # 右上角那枚药丸按钮：允许贴到很右上，但排除最左的「广告」角和屏幕最右边缘
    "领取成功": {"x": (0.45, 1.00), "y": (0.00, 0.20)},
    "继续观看": {"x": (0.20, 0.80), "y": (0.28, 0.82)},
}

# --- 顶部小字二次识别 ---
# 右上角「33秒后可领取奖励 / 领取成功」是幅面很小的字，
# 整屏缩到 720 宽后只剩十来像素高，OCR 会漏读（历史截图里只读出一个「领」字）。
# 所以单独把顶部一条按较高分辨率再 OCR 一次。
TOP_STRIP_RATIO = 0.18      # 顶部占比
TOP_STRIP_MIN_WIDTH = 1100  # 顶部条重新放大到这个宽度再识别
TOP_STRIP_OCR_SCORE = 0.30  # 顶部条收字门槛（再松一点）

# --- 防呆 ---
# 同一画面连续多少轮不变 -> 视为卡死，轻点/返回
STUCK_SAME_SCREEN = 6
# 完全认不出广告界面时，连续多少轮按一次返回
UNKNOWN_BACK_AFTER = 6

# --- 其他 ---
SAVE_CLICK_DEBUG = True
DRY_RUN = os.environ.get("QISHUI_DRY", "0") == "1"

# ===============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEBUG_DIR = os.path.join(SCRIPT_DIR, "debug_clicks")
ocr_engine = None
click_seq = 0

# ---------- 文本归一化 ----------
_PUNCT = set("，。！？、,.!?;；:：\"'“”‘’()（）[]【】{}<>《》-—_~·•|丨/\\*#@￥$%^&+=×xX ")
# 常见 OCR 字形混淆 -> 正确字（仅在比对时替换，日志仍显示原字）
_CONFUSE = str.maketrans({
    "収": "取", "职": "取", "织": "取", "敢": "取",
    "劢": "励", "厉": "励", "历": "励",
    "蒋": "奖", "奨": "奖", "奬": "奖", "桨": "奖",
    "颌": "领",
})
_LEAD_WORDS = ("点击", "立即", "马上", "一键", "去")


def normalize_text(s) -> str:
    """去掉空格与标点，得到可比对的纯文字"""
    if s is None:
        return ""
    s = str(s).strip().replace("\u3000", "")
    return "".join(ch for ch in s if ch not in _PUNCT)


def _strip_lead(s: str) -> str:
    for w in _LEAD_WORDS:
        if s.startswith(w) and len(s) > len(w) + 1:
            s = s[len(w):]
    return s


def _sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def is_waiting_text(text: str) -> bool:
    """这一行是不是「还不能领，再等等」的提示"""
    raw = normalize_text(text)
    return any(w in raw for w in ("可领取", "再看", "提前得", "免费听", "秒后", "秒可"))


def in_top_right(it, rect):
    """是否在右上角药丸按钮那一带（不依赖 rect 推算，直接用比例）"""
    x0, y0, x1, y1 = rect
    w = max(1, x1 - x0)
    return it["cy"] <= y0 + (y1 - y0) * 0.18 and it["cx"] >= x0 + w * 0.50


def pill_has_countdown(text: str) -> bool:
    """
    右上角药丸按钮是常驻的：[11s | 领取成功 ×]
    左侧「11s」是剩余秒数，说明**还没到**，此时点它没用。
    秒数消失（变成纯「领取成功」）才是真可领。
    """
    raw = str(text)
    if re.search(r"\d+\s*[sSＳ]", raw):
        return True
    if re.search(r"\d+\s*秒", raw):
        return True
    return False


def is_pill_pending(items, rect):
    """
    右上角药丸还在倒计时：形如「11s | 领取成功」「26s 领取成功」。
    这种状态下「领取成功」四个字已经在了，但还没到时间，点它没用。
    （OCR 常把「领取」读成「钙」「歌或」，所以这里不强求文字完全对得上，
      只看「右上角 + 带秒数」这个形状。）
    """
    return any(in_top_right(it, rect) and pill_has_countdown(it["text"]) for it in items)


def button_match(text: str, target: str, aliases=None) -> float:
    """
    判断一行文字是不是「目标按钮」。返回 0 = 不是；>0 = 匹配度（越高越可信）。

    判定顺序：
      1. 空 -> 0
      2. 含 BLOCK_WORDS 任何词 -> 0（提示语 / 无关控件）
      3. 与任一别名归一化+纠错后完全相等 -> 1.0
      4. 长度差 <= 1 且相似度 >= TEXT_SIM_MIN -> 相似度（容忍 1 个错字）
      5. 其余 -> 0（长句子永远不命中）
    """
    raw = normalize_text(text)
    if not raw:
        return 0.0
    if any(w in raw for w in BLOCK_WORDS):
        return 0.0

    # 右上角药丸按钮：[11s | 领取成功 ×]
    # 「领取成功」是常驻文案，左边还有秒数就说明没到时间，不许点。
    if pill_has_countdown(text):
        return 0.0

    cand = _strip_lead(raw.translate(_CONFUSE))
    if not cand:
        return 0.0

    table = aliases if aliases is not None else TARGET_ALIASES
    best = 0.0
    for alias in table.get(target, [target]):
        goal = _strip_lead(normalize_text(alias).translate(_CONFUSE))
        if not goal:
            continue
        if cand == goal:
            return 1.0
        # 短标签（如「领取成功」4 字）只允许差 1 个字，
        # 再松就会把不相干的字认成按钮。
        if abs(len(cand) - len(goal)) > 1:
            continue
        # 只认出 1 个字就别当按钮：太容易撞车（「领」可能是「领取成功」的残字，
        # 也可能是别的「领xxx」）。这种残字交给下面「反馈」锚点的兜底处理。
        if len(cand) <= 1:
            continue
        sc = _sim(cand, goal)
        # 四字按钮在右上角幅面很小，OCR 常吃掉/认错 1 个字
        # （「领取成功」→「领耶功」「领取功」）。此时相似度约 0.75~0.86，
        # 用条目标自己的阈值放宽一点，避免明明能领却不动。
        need = SHORT_LABEL_SIM if len(goal) <= 4 else TEXT_SIM_MIN
        if sc >= need and sc > best:
            best = sc

    # 右上角小字兜底：OCR 把小字吃残时，「领 + 功/成」基本就只可能是「领取成功」
    # （同区域里带「领」的只有这一枚按钮；「领取奖励」不含功/成，不会误入）
    if best <= 0 and target == "领取成功":
        core = normalize_text(cand)
        if "领" in core and ("功" in core or "成" in core) and len(core) <= 4:
            best = 0.60
    return best


# ---------- 设备 / 截图 ----------
def adb_command(cmd):
    return subprocess.run(["adb"] + cmd, capture_output=True, text=True)


def screenshot():
    result = subprocess.run(["adb", "exec-out", "screencap", "-p"], capture_output=True)
    if result.returncode != 0 or not result.stdout:
        return None
    return cv2.imdecode(np.frombuffer(result.stdout, np.uint8), cv2.IMREAD_COLOR)


def get_ocr():
    global ocr_engine
    if ocr_engine is None:
        print("⏳ 加载 OCR 模型...")
        ocr_engine = RapidOCR()
        print("✅ OCR 就绪")
    return ocr_engine


# ---------- OCR ----------
def _ocr_region(img, scale, offset_x=0, offset_y=0, min_score=OCR_SCORE):
    """对 img 做 OCR，把坐标按 scale/offset 还原回原图坐标系"""
    result, _ = get_ocr()(img)
    items = []
    if not result:
        return items
    inv = 1.0 / scale
    for row in result:
        if not row or len(row) < 3:
            continue
        box, text, score = row[0], row[1], float(row[2])
        if score < min_score:
            continue
        pts = np.array(box, dtype=np.float32) * inv
        x0 = float(pts[:, 0].min()) + offset_x
        y0 = float(pts[:, 1].min()) + offset_y
        x1 = float(pts[:, 0].max()) + offset_x
        y1 = float(pts[:, 1].max()) + offset_y
        items.append({
            "text": str(text), "score": score,
            "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "cx": (x0 + x1) / 2.0, "cy": (y0 + y1) / 2.0,
            "w": x1 - x0, "h": y1 - y0,
            "parts": 1,
        })
    return items


def run_ocr(screen):
    """全屏识别（缩到 OCR_MAX_WIDTH 提速），坐标已还原到原图像素"""
    h, w = screen.shape[:2]
    scale = 1.0
    img = screen
    if w > OCR_MAX_WIDTH:
        scale = OCR_MAX_WIDTH / float(w)
        img = cv2.resize(screen, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return _ocr_region(img, scale)


def run_ocr_top(screen):
    """
    顶部小字专项识别。
    右上角「33秒后可领取奖励 / 领取成功」字号很小，整屏缩到 720 宽后
    只剩十来个像素高，OCR 经常只读出一个「领」字。
    这里把顶部一条单独按 TOP_STRIP_MIN_WIDTH 重新放大再识别一次。
    """
    h, w = screen.shape[:2]
    strip_h = int(h * TOP_STRIP_RATIO)
    if strip_h < 20:
        return []
    strip = screen[0:strip_h, 0:w]
    scale = 1.0
    if w < TOP_STRIP_MIN_WIDTH:
        scale = TOP_STRIP_MIN_WIDTH / float(w)
        strip = cv2.resize(strip, (TOP_STRIP_MIN_WIDTH, int(strip_h * scale)),
                           interpolation=cv2.INTER_CUBIC)
    return _ocr_region(strip, scale, offset_y=0, min_score=TOP_STRIP_OCR_SCORE)


def merge_ocr(screen):
    """
    全屏 OCR + 顶部小字 OCR 合并去重。
    同一块文字若两路都识别到，保留置信度更高的那个，
    并把位置/尺寸取并集（顶部那路更准）。
    """
    base = run_ocr(screen)
    top = run_ocr_top(screen)
    if not top:
        return merge_lines(base)

    merged = list(base)
    for it in top:
        dup = None
        for ex in merged:
            same_text = normalize_text(ex["text"]) == normalize_text(it["text"])
            near = abs(ex["cy"] - it["cy"]) < max(12.0, it["h"]) and \
                abs(ex["cx"] - it["cx"]) < max(40.0, it["w"])
            if same_text or near:
                dup = ex
                break
        if dup is None:
            merged.append(it)
        elif it["score"] > dup["score"] + 0.02:
            # 顶部这路更清楚 -> 用它，位置取并集
            dup.update({k: it[k] for k in ("text", "score", "x0", "y0", "x1", "y1",
                                           "cx", "cy", "w", "h")})
    return merge_lines(merged)


def merge_lines(items, gap_ratio=1.0):
    """
    把同一行被切碎的文字拼回整行（应对按钮文字「错位」被拆成几块）。
    相邻两块的水平间隙 <= 约 1 个字高才拼，避免把
    「坚持退出 | 换一个」这种真正独立的两个按钮并成一行。
    """
    if not items:
        return []

    # 1) 纵向聚行：中心 y 相差在 0.6 个字高以内视为同一行
    rows = []
    for it in sorted(items, key=lambda x: (x["cy"], x["cx"])):
        for row in rows:
            ref = row[-1]
            if abs(it["cy"] - ref["cy"]) <= 0.6 * max(it["h"], ref["h"], 1.0):
                row.append(it)
                break
        else:
            rows.append([it])

    # 2) 行内横向拼接
    merged = []
    for row in rows:
        row.sort(key=lambda x: x["x0"])
        cur = dict(row[0])
        for nxt in row[1:]:
            gap = nxt["x0"] - cur["x1"]
            if gap <= gap_ratio * max(6.0, min(cur["h"], nxt["h"])):
                cur["text"] += nxt["text"]
                cur["score"] = min(cur["score"], nxt["score"])
                cur["parts"] += nxt.get("parts", 1)
                cur["x0"] = min(cur["x0"], nxt["x0"])
                cur["y0"] = min(cur["y0"], nxt["y0"])
                cur["x1"] = max(cur["x1"], nxt["x1"])
                cur["y1"] = max(cur["y1"], nxt["y1"])
                cur["cx"] = (cur["x0"] + cur["x1"]) / 2.0
                cur["cy"] = (cur["y0"] + cur["y1"]) / 2.0
                cur["w"] = cur["x1"] - cur["x0"]
                cur["h"] = cur["y1"] - cur["y0"]
            else:
                merged.append(cur)
                cur = dict(nxt)
        merged.append(cur)
    return merged


# ---------- 画面几何 ----------
def content_rect(screen, margin=4):
    """找出真正有画面的区域（部分设备截图两侧是黑边）。返回 (x0, y0, x1, y1)"""
    h, w = screen.shape[:2]
    try:
        gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
        xs = np.where(gray.max(axis=0) > 20)[0]
        ys = np.where(gray.max(axis=1) > 20)[0]
        if len(xs) < 10 or len(ys) < 10:
            return 0, 0, w, h
        x0, x1 = int(xs[0]) + margin, int(xs[-1]) - margin
        y0, y1 = int(ys[0]) + margin, int(ys[-1]) - margin
        if x1 - x0 < w * 0.3 or y1 - y0 < h * 0.3:
            return 0, 0, w, h
        return x0, y0, x1, y1
    except Exception:
        return 0, 0, w, h


def in_roi(cx, cy, rect, target):
    x0, y0, x1, y1 = rect
    rw, rh = max(1, x1 - x0), max(1, y1 - y0)
    roi = TARGET_ROI.get(target, {"x": (0.0, 1.0), "y": (0.0, 1.0)})
    return (x0 + roi["x"][0] * rw <= cx <= x0 + roi["x"][1] * rw and
            y0 + roi["y"][0] * rh <= cy <= y0 + roi["y"][1] * rh)


def pos_pct(cx, cy, sw, sh):
    return cx / sw * 100.0, cy / sh * 100.0


# ---------- 调试图 ----------
def save_click_debug(screen, cand, target, seq, ts, tap_x=None, tap_y=None):
    """只画空心框，不遮挡按钮文字（避免下次 OCR 读到自己画的东西）"""
    if not SAVE_CLICK_DEBUG:
        return None
    os.makedirs(DEBUG_DIR, exist_ok=True)
    vis = screen.copy()
    sh = screen.shape[0]
    x0, y0 = int(cand["x0"]), int(cand["y0"])
    x1, y1 = int(cand["x1"]), int(cand["y1"])
    cv2.rectangle(vis, (x0 - 8, y0 - 8), (x1 + 8, y1 + 8), (0, 255, 0), 1)
    tx = int(tap_x if tap_x is not None else cand["cx"])
    ty = int(tap_y if tap_y is not None else cand["cy"])
    cv2.drawMarker(vis, (tx, ty), (0, 0, 255),
                   markerType=cv2.MARKER_TILTED_CROSS, markerSize=14, thickness=1)
    # 标签用纯 ASCII，避免 cv2.putText 把中文画成 "???"
    label = f"#{seq} score={cand['score']:.3f} tap=({tx},{ty})"
    cv2.putText(vis, label, (8, sh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    safe = re.sub(r"[^\w\u4e00-\u9fff]+", "_", target)
    path = os.path.join(DEBUG_DIR, f"{ts}_{seq:04d}_{safe}_{tx}_{ty}.png")
    cv2.imwrite(path, vis)
    return path


def log_click(screen, target, cand, candidates, seq, tap_x=None, tap_y=None):
    sh, sw = screen.shape[:2]
    tx = int(tap_x if tap_x is not None else cand["cx"])
    ty = int(tap_y if tap_y is not None else cand["cy"])
    px, py = pos_pct(tx, ty, sw, sh)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    print()
    print("=" * 62)
    print(f"  >>> 点击 #{seq}  [{datetime.now().strftime('%H:%M:%S')}]  <<<")
    print("=" * 62)
    print(f"  命中按钮   : 「{target}」")
    print(f"  OCR 原文   : 「{cand['text']}」   (由 {cand.get('parts', 1)} 块拼接)")
    print(f"  归一化文本 : 「{normalize_text(cand['text'])}」")
    print(f"  置信度     : {cand['score']:.3f}  (阈值>={CLICK_MIN_SCORE})")
    print(f"  点击坐标   : ({tx}, {ty})   屏幕={sw}x{sh}")
    print(f"  相对位置   : 水平 {px:.1f}%  垂直 {py:.1f}%")
    for i, c in enumerate(candidates[:6], 1):
        mark = " <-- 实际点击" if c is cand else ""
        print(f"    [{i}] 「{c['text']}」 score={c['score']:.3f} "
              f"match={button_match(c['text'], target):.2f}{mark}")
    path = save_click_debug(screen, cand, target, seq, ts, tx, ty)
    if path:
        print(f"  调试截图   : {path}")
    print("=" * 62)
    print()


def click_point_for(cand, target):
    """
    算点击点。
    右上角「领取成功」是药丸按钮，右边紧贴 × 关闭键；
    OCR 若把「领取成功×」并成一块，中心点会偏向 ×，
    点过去容易把广告关掉而不是领取。所以这类目标往左偏一点。
    """
    if target == "领取成功":
        return cand["x0"] + cand["w"] * 0.42, cand["y0"] + cand["h"] * 0.5
    return cand["cx"], cand["cy"]


# ---------- 决策 ----------
def find_top_pill(items, rect):
    """
    右上角药丸按钮兜底（定位锚点 = 「反馈」）。
    顶部工具条固定是：广告 … 反馈 … 领取按钮 … ×
    所以领取按钮一定落在「反馈」右侧、同一水平线上、宽度不大的位置。
    用它当锚点，既不依赖屏幕宽高比推 ROI（部分机型截图两侧有黑边会算偏），
    也不会误抓到左边的「广告」。

    用来兜住 OCR 把右上角小字吃残的情况：
    「领耶功」「领取功」「令职尤了」「领」。
    """
    h, w = rect[3] - rect[1], rect[2] - rect[0]
    fb = None
    for it in items:
        if "反馈" in normalize_text(it["text"]):
            if it["cy"] <= rect[1] + h * 0.20:
                fb = it
                break
    if fb is None:
        return None

    best = None
    for it in items:
        if it is fb:
            continue
        # 同一水平线
        if abs(it["cy"] - fb["cy"]) > max(14.0, fb["h"] * 1.2):
            continue
        # 必须在「反馈」右侧，且距离不超过约 6 个字宽
        dx = it["cx"] - fb["cx"]
        if dx <= fb["w"] * 0.8 or dx > fb["w"] * 6.0:
            continue
        # 不能伸到屏幕最右边（那里是 ×）
        if it["x1"] > rect[0] + w * 0.985:
            continue
        raw = normalize_text(it["text"]).translate(_CONFUSE)
        if not raw or len(raw) > 6:
            continue
        if any(wd in raw for wd in BLOCK_WORDS):
            continue
        if is_waiting_text(it["text"]):
            continue
        # 药丸上还有秒数（11s | 领取成功）说明没到时间，不能点
        if pill_has_countdown(it["text"]):
            continue
        if not re.search(r"[\u4e00-\u9fff]", raw):
            continue
        it["_sc"] = 0.55
        if best is None or it["score"] > best["score"]:
            best = it
    return best


def find_click_target(items, rect, targets=None, aliases=None):
    """找可点按钮。返回 (target, cand, candidates) 或 (None, None, [])"""
    targets = targets or CLICK_TARGETS
    for target in targets:
        candidates = []
        for it in items:
            sc = button_match(it["text"], target, aliases)
            if sc <= 0:
                continue
            if it["score"] < CLICK_MIN_SCORE:
                print(f"· 跳过低置信「{it['text']}」{it['score']:.2f} < {CLICK_MIN_SCORE}")
                continue
            if not in_roi(it["cx"], it["cy"], rect, target):
                print(f"· 跳过区域外「{it['text']}」@({int(it['cx'])},{int(it['cy'])})")
                continue
            it["_sc"] = sc
            candidates.append(it)

        if not candidates:
            # 「领取成功」这一档：REGION 里只有它一枚按钮带「领」字，
            # 走一次兜底，容忍 OCR 只剩「领耶功」「领」这类残字
            if target == "领取成功" and not aliases:
                pill = find_top_pill(items, rect)
                if pill is not None:
                    return target, pill, [pill]
            continue
        # 文本匹配度 > OCR 置信度 > 字更大（按钮字号通常更大）
        candidates.sort(key=lambda c: (-c["_sc"], -c["score"], -(c["h"] * c["w"])))
        return target, candidates[0], candidates
    return None, None, []


def is_ad_context(items):
    blob = "".join(normalize_text(it["text"]) for it in items)
    return any(w in blob for w in AD_CONTEXT_HINTS)


def print_screen(items, limit=14):
    shown = [it for it in items if re.search(r"[\u4e00-\u9fff]", it["text"])]
    if shown:
        print("· 识别:", " | ".join(f"{it['text']}({it['score']:.2f})" for it in shown[:limit]))


# ---------- 主循环 ----------
def main():
    global click_seq

    print("🚀 汽水音乐自动看广告脚本启动（纯文字识别 v2）")
    print(f"   可点按钮 : {CLICK_TARGETS}")
    print(f"   OCR>={OCR_SCORE}  点击>={CLICK_MIN_SCORE}  相似度>={TEXT_SIM_MIN}")
    print("   ★ 规则  : 「可领取奖励/再看N秒」只等待；「领取奖励」才点")
    print(f"   调试图目录: {DEBUG_DIR}")
    if DRY_RUN:
        print("   ⚠️ DRY RUN：只识别，不点击")

    miss_count = 0
    same_streak = 0
    last_sig = None
    recent_clicks = {}
    same_target_clicked = {}
    wait_frozen = 0
    last_wait_text = None
    last_interact_at = 0.0

    while True:
        try:
            screen = screenshot()
            if screen is None:
                print("⚠️ 截图失败，检查 adb 连接")
                time.sleep(3)
                continue

            sh = screen.shape[0]
            items = merge_ocr(screen)
            rect = content_rect(screen)

            # --- 直播间秒退 ---
            live = next((it for it in items
                         if it["cy"] < sh * 0.25
                         and ("更多直播" in normalize_text(it["text"])
                              or normalize_text(it["text"]) == "关注")), None)
            if live:
                print("⚡ 检测到顶部[关注/更多直播]，秒退直播间！")
                if not DRY_RUN:
                    adb_command(["shell", "input", "keyevent", "4"])
                time.sleep(1.5)
                continue

            print_screen(items)

            waiting = any(is_waiting_text(it["text"]) for it in items)
            # 药丸上还挂着秒数（「11s | 领取成功」）= 还没到时间，也算等待
            pill_pending = is_pill_pending(items, rect)
            target, cand, candidates = find_click_target(items, rect)

            if target is not None:
                tap_x, tap_y = click_point_for(cand, target)
                tap_x, tap_y = int(round(tap_x)), int(round(tap_y))
                key = (tap_x // 40, tap_y // 40)
                now = time.time()

                # 「领取成功」是一次性动作：点完就该消失。
                # 若点完界面没变，慢速重试几次；一直不变就按返回，别原地死磕。
                if target == "领取成功":
                    gap = CLAIM_RETRY_SEC
                    if same_target_clicked.get(target, 0) >= MAX_SAME_TARGET_CLICKS:
                        print(f"⚠️ 「{target}」已连点 {same_target_clicked[target]} 次界面无变化，"
                              f"按返回跳过")
                        if not DRY_RUN:
                            adb_command(["shell", "input", "keyevent", "4"])
                        same_target_clicked[target] = 0
                        miss_count = 0
                        time.sleep(2)
                        continue
                else:
                    gap = CLICK_DEDUP_SEC

                if now - recent_clicks.get(key, 0) < gap:
                    print(f"· 同位置刚点过，稍后重试（防重复）: 「{cand['text']}」")
                    time.sleep(POLL_INTERVAL)
                    continue
                recent_clicks[key] = now
                same_target_clicked[target] = same_target_clicked.get(target, 0) + 1

                click_seq += 1
                log_click(screen, target, cand, candidates, click_seq, tap_x, tap_y)
                if not DRY_RUN:
                    adb_command(["shell", "input", "tap", str(tap_x), str(tap_y)])
                miss_count = 0
                wait_frozen = 0
                last_wait_text = None
                time.sleep(CLICK_COOLDOWN)
                continue

            # 没再看到按钮 = 上一次点击生效了，清零连点计数
            same_target_clicked.clear()

            # --- 同屏指纹 ---
            sig = "|".join(sorted(normalize_text(it["text"]) for it in items))
            if sig == last_sig:
                same_streak += 1
            else:
                same_streak = 0
                last_sig = sig

            # --- 等待中：这是正常流程，不算走丢 ---
            if waiting or pill_pending:
                if waiting:
                    wait_hit = next((it["text"] for it in items if is_waiting_text(it["text"])), "")
                else:
                    wait_hit = next((it["text"] for it in items
                                     if in_top_right(it, rect) and pill_has_countdown(it["text"])), "")
                print(f"⏳ 等待中（不可点）：「{wait_hit}」")
                miss_count = 0

                # 倒计时文案本身也要跟着变（10秒→09秒→08秒…）。
                # 若连「等待文案」都一直不变，说明广告画面冻住了：
                # 互动广告会弹「完成互动/继续互动」挡住进度，必须点一下才继续走。
                if wait_hit == last_wait_text:
                    wait_frozen += 1
                else:
                    wait_frozen = 0
                    last_wait_text = wait_hit

                if wait_frozen >= STUCK_REACT_ROUNDS:
                    now = time.time()
                    if now - last_interact_at >= INTERACT_COOLDOWN:
                        itg, icand, _ = find_click_target(
                            items, rect, INTERACT_TARGETS, INTERACT_ALIASES)
                        if itg is not None:
                            print(f"🔓 倒计时已冻结 {wait_frozen} 轮，点「{icand['text']}」解冻")
                            if not DRY_RUN:
                                adb_command(["shell", "input", "tap",
                                             str(int(round(icand["cx"]))),
                                             str(int(round(icand["cy"])))])
                            last_interact_at = now
                            wait_frozen = 0
                            time.sleep(CLICK_COOLDOWN)
                            continue
                        else:
                            print("⚠️ 已冻结但屏幕上没有可点的互动按钮，轻点屏幕唤醒")
                            if not DRY_RUN:
                                cx = rect[0] + (rect[2] - rect[0]) // 2
                                cy = rect[1] + (rect[3] - rect[1]) // 2
                                adb_command(["shell", "input", "tap", str(cx), str(cy)])
                            last_interact_at = now
                            wait_frozen = 0

                time.sleep(POLL_INTERVAL)
                continue

            # 非等待态，清空冻结计数
            wait_frozen = 0
            last_wait_text = None

            # --- 还在广告里，只是没的可点 ---
            if is_ad_context(items):
                miss_count = 0
                if same_streak >= STUCK_SAME_SCREEN:
                    print("⚠️ 同一画面停留过久，按返回尝试回到任务页")
                    if not DRY_RUN:
                        adb_command(["shell", "input", "keyevent", "4"])
                    same_streak = 0
                    time.sleep(2)
                time.sleep(POLL_INTERVAL)
                continue

            # --- 完全认不出：兜底返回 ---
            miss_count += 1
            print(f"· 未识别到目标（第 {miss_count} 次）")
            if miss_count >= UNKNOWN_BACK_AFTER:
                print("⚠️ 连续未匹配，疑似停在未知页面，执行返回")
                if not DRY_RUN:
                    adb_command(["shell", "input", "keyevent", "4"])
                miss_count = 0
                time.sleep(2)
            time.sleep(POLL_INTERVAL)

        except KeyboardInterrupt:
            print("\n已停止")
            break
        except Exception as e:
            print(f"⚠️ 错误: {e}")
            time.sleep(5)


# ---------- 离线回放自检 ----------
def selftest():
    import glob
    from collections import Counter

    files = sorted(glob.glob(os.path.join(DEBUG_DIR, "*.png")))
    if not files:
        print(f"没有找到历史调试图：{DEBUG_DIR}")
        return

    clicks, waits, idles = [], [], []
    for f in files:
        img = cv2.imdecode(np.fromfile(f, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        items = merge_ocr(img)
        rect = content_rect(img)
        target, cand, _ = find_click_target(items, rect)
        if target:
            clicks.append((target, cand["text"], round(cand["score"], 3)))
        elif is_pill_pending(items, rect):
            waits.append(next(it["text"] for it in items
                              if in_top_right(it, rect) and pill_has_countdown(it["text"])))
        elif any(is_waiting_text(it["text"]) for it in items):
            waits.append(next(it["text"] for it in items if is_waiting_text(it["text"])))
        else:
            idles.append(os.path.basename(f))

    print(f"\n历史截图 {len(files)} 张")
    print(f"  会点击   {len(clicks)}")
    print(f"  判定等待 {len(waits)}")
    print(f"  无动作   {len(idles)}")

    print("\n【会点击的画面】")
    for t, txt, sc in clicks:
        print(f"  {t:6s} | OCR原文「{txt}」 | score={sc}")

    print("\n【判定为等待的提示语】")
    for k, c in Counter(waits).most_common():
        print(f"  {c:3d} 次  「{k}」")

    print("\n【安全检查】")
    bad = [c for c in clicks if "可领取" in c[1] or "再看" in c[1]]
    print("  ✅ 没有「可领取/再看」提示语被当作按钮" if not bad
          else f"  ❌ 有提示语被误判为按钮: {bad}")

    # 右上角药丸：带秒数的不能点（那是还在倒计时）
    bad2 = [c for c in clicks if pill_has_countdown(c[1])]
    print("  ✅ 没有把「11s|领取成功」这种倒计时药丸当按钮" if not bad2
          else f"  ❌ 倒计时药丸被点: {bad2}")

    # 领取成功只应出现在右上角
    print(f"  右上角「领取成功」共 {len([c for c in clicks if c[0]=='领取成功'])} 次")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
