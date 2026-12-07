import os
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

import sys
import re
import csv
import json
import time
import threading
from datetime import datetime
from collections import Counter, defaultdict
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import mss
import numpy as np
import pygetwindow as gw
from paddleocr import PaddleOCR

BASE_DIR = os.path.dirname(sys.executable) if getattr(sys, 'frozen', False) else os.path.dirname(os.path.abspath(__file__))
ICONS_DIR = os.path.join(BASE_DIR, "icons")
CAPTURED_DIR = os.path.join(BASE_DIR, "captured_icons")
RECORDS_DIR = os.path.join(BASE_DIR, "records")
PRICES_FILE = os.path.join(BASE_DIR, "prices.json")
TRANS_DISABLED_FILE = os.path.join(BASE_DIR, "transparent_disabled.json")
FRAME_PATH = os.path.join(BASE_DIR, "frame_template.png")

for d in (ICONS_DIR, CAPTURED_DIR, RECORDS_DIR):
    os.makedirs(d, exist_ok=True)

ITEM_PATTERN = re.compile(
    r'(?:님이|념이|됩미|비님이)?\s*[\[\(1I\|]?\s*([^\[\]\n]{2,25}?)\s*[\]\)]?\s*(?:\d+\s*)?개를\s*[획확][득특독]'
)
ICON_LIFETIME = 2.97
PERFECT_SIM_THRESHOLD = 0.995
PERFECT_STREAK_TARGET = 3


def safe_match_result(res):
    cleaned = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(cleaned, -1.0, 1.0)


def save_image(filepath, img):
    success, encoded = cv2.imencode(".png", img)
    if success:
        encoded.tofile(filepath)
        return True
    return False


def clean_item_name(raw_text):
    for sep in ("님이", "념이", "됩미", "비님이"):
        if sep in raw_text:
            raw_text = raw_text.split(sep)[-1]
    name = raw_text.strip(" []()1|I")
    if "거래불가" in name and "(거래불가)" not in name:
        name = re.sub(r'[\(\s]*거래불가[\)\s]*', '', name).strip() + "(거래불가)"
    return re.sub(r'[\\/:*?"<>|]', '', name.replace("))", ")")).strip()


def extract_core(img, pad=0):
    h, w = img.shape[:2]
    my = max(6, int(h * 0.12) - pad)
    mx = max(6, int(w * 0.12) - pad)
    return img[my:h - my, mx:w - mx]


def refine_transparent_cumulative(existing_raw, new_img, tolerance=26):
    h1, w1 = existing_raw.shape[:2]
    h2, w2 = new_img.shape[:2]

    if (h1, w1) != (h2, w2):
        new_img = cv2.resize(new_img, (w1, h1))
        h2, w2 = h1, w1

    base_bgr = existing_raw[:, :, :3]
    if len(existing_raw.shape) == 3 and existing_raw.shape[2] == 4:
        prev_alpha = existing_raw[:, :, 3].copy()
    else:
        prev_alpha = np.full((h1, w1), 255, dtype=np.uint8)

    margin_y = max(4, int(h1 * 0.1))
    margin_x = max(4, int(w1 * 0.1))
    patch = base_bgr[margin_y:h1 - margin_y, margin_x:w1 - margin_x]

    if h2 < patch.shape[0] or w2 < patch.shape[1]:
        return None, "패치 크기 초과"

    res = safe_match_result(cv2.matchTemplate(new_img, patch, cv2.TM_CCOEFF_NORMED))
    _, max_val, _, max_loc = cv2.minMaxLoc(res)

    if max_val < 0.65:
        return None, f"정렬 매칭률 부족 ({max_val:.6f} < 0.65)"

    offset_x = max_loc[0] - margin_x
    offset_y = max_loc[1] - margin_y

    if abs(offset_x) > w1 * 0.25 or abs(offset_y) > h1 * 0.25:
        return None, f"위치 오프셋 과다 (dx={offset_x}, dy={offset_y})"

    x1_start = max(0, -offset_x)
    y1_start = max(0, -offset_y)
    x2_start = max(0, offset_x)
    y2_start = max(0, offset_y)

    overlap_w = min(w1 - x1_start, w2 - x2_start)
    overlap_h = min(h1 - y1_start, h2 - y2_start)

    if overlap_w <= 10 or overlap_h <= 10:
        return None, "겹침 영역 부족"

    aligned_base = base_bgr[y1_start:y1_start + overlap_h, x1_start:x1_start + overlap_w]
    aligned_new = new_img[y2_start:y2_start + overlap_h, x2_start:x2_start + overlap_w]

    diff = cv2.absdiff(aligned_base, aligned_new)
    is_common = np.max(diff, axis=2) <= tolerance

    new_mask = np.zeros((h1, w1), dtype=np.uint8)
    new_mask[y1_start:y1_start + overlap_h, x1_start:x1_start + overlap_w] = np.where(is_common, 255, 0)

    combined_alpha = cv2.bitwise_and(prev_alpha, new_mask)

    core_alpha = extract_core(combined_alpha, pad=0)
    valid_ratio = (int(np.count_nonzero(core_alpha)) / max(1, core_alpha.size)) * 100.0

    if valid_ratio < 22.0:
        return None, f"본체 보존율 부족 ({valid_ratio:.2f}% < 22%)"

    prev_kept = int(np.count_nonzero(prev_alpha))
    curr_kept = int(np.count_nonzero(combined_alpha))
    removed_px = max(0, prev_kept - curr_kept)

    result = np.zeros((h1, w1, 4), dtype=np.uint8)
    result[:, :, :3] = base_bgr
    result[:, :, 3] = combined_alpha

    info = {
        "dx": offset_x,
        "dy": offset_y,
        "align_score": float(max_val),
        "kept_ratio": valid_ratio,
        "removed_px": removed_px,
        "is_first_pass": len(existing_raw.shape) < 3 or existing_raw.shape[2] != 4
    }
    return result, info


def load_frame_template():
    if not os.path.exists(FRAME_PATH):
        return None, None
    raw = cv2.imdecode(np.fromfile(FRAME_PATH, np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None, None
    bgr = raw[:, :, :3]
    if len(raw.shape) == 3 and raw.shape[2] == 4:
        mask = np.where(raw[:, :, 3] > 128, 255, 0).astype(np.uint8)
    else:
        is_white = (bgr[:, :, 0] > 245) & (bgr[:, :, 1] > 245) & (bgr[:, :, 2] > 245)
        mask = np.where(~is_white, 255, 0).astype(np.uint8)
    return bgr, mask


def load_registered_icons():
    templates = {}
    for fname in os.listdir(ICONS_DIR):
        if fname != "frame_template.png" and fname.lower().endswith((".png", ".jpg", ".jpeg")):
            raw = cv2.imdecode(np.fromfile(os.path.join(ICONS_DIR, fname), np.uint8), cv2.IMREAD_UNCHANGED)
            if raw is None:
                continue
            core_raw = extract_core(raw, pad=0)
            bgr = core_raw[:, :, :3]
            if len(core_raw.shape) == 3 and core_raw.shape[2] == 4:
                alpha = core_raw[:, :, 3]
                mask = np.where(alpha > 128, 255, 0).astype(np.uint8)
                if np.count_nonzero(mask) < 25:
                    mask = None
            else:
                mask = None
            templates[os.path.splitext(fname)[0]] = (bgr, mask)
    return templates


def load_prices():
    if os.path.exists(PRICES_FILE):
        try:
            with open(PRICES_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_prices(prices_dict):
    with open(PRICES_FILE, "w", encoding="utf-8") as f:
        json.dump(prices_dict, f, ensure_ascii=False, indent=2)


def load_trans_disabled():
    if os.path.exists(TRANS_DISABLED_FILE):
        try:
            with open(TRANS_DISABLED_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return set(data) if isinstance(data, list) else set()
        except Exception:
            pass
    return set()


def save_trans_disabled(disabled_set):
    with open(TRANS_DISABLED_FILE, "w", encoding="utf-8") as f:
        json.dump(sorted(disabled_set), f, ensure_ascii=False, indent=2)


def find_gersang_window():
    for w in gw.getWindowsWithTitle("Gersang"):
        if not any(x in w.title for x in ("Chrome", "Edge", "Whale", "Discord", "메모장", "거상")) and w.width >= 600 and w.height >= 400:
            return w
    return None


class EditItemDialog(tk.Toplevel):
    def __init__(self, parent, item_name, current_price, trans_enabled=True):
        super().__init__(parent)
        self.title("아이템 정보 수정")
        self.geometry("320x185")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        self.result = None

        frame = ttk.Frame(self, padding=15)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="아이템 이름:").grid(row=0, column=0, sticky="w", pady=5)
        self.var_name = tk.StringVar(value=item_name)
        ttk.Entry(frame, textvariable=self.var_name, width=24).grid(row=0, column=1, pady=5, padx=(5, 0))

        ttk.Label(frame, text="개당 단가(냥):").grid(row=1, column=0, sticky="w", pady=5)
        self.var_price = tk.StringVar(value=str(current_price))
        ent_price = ttk.Entry(frame, textvariable=self.var_price, width=24)
        ent_price.grid(row=1, column=1, pady=5, padx=(5, 0))
        ent_price.focus_set()
        ent_price.select_range(0, tk.END)

        self.var_trans = tk.BooleanVar(value=trans_enabled)
        ttk.Checkbutton(
            frame,
            text="이 아이템 배경 투명화 사용",
            variable=self.var_trans
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 2))

        btn_frame = ttk.Frame(frame)
        btn_frame.grid(row=3, column=0, columnspan=2, pady=(10, 0))
        ttk.Button(btn_frame, text="저장", command=self._on_save, width=10).pack(side="left", padx=5)
        ttk.Button(btn_frame, text="취소", command=self.destroy, width=10).pack(side="left", padx=5)

        self.bind("<Return>", lambda e: self._on_save())
        self.bind("<Escape>", lambda e: self.destroy())

    def _on_save(self):
        new_name = re.sub(r'[\\/:*?"<>|]', '', self.var_name.get()).strip()
        if not new_name:
            messagebox.showwarning("입력 오류", "아이템 이름을 입력해주세요.", parent=self)
            return
        raw_price = self.var_price.get().replace(",", "").strip()
        try:
            price = int(float(raw_price)) if raw_price else 0
            if price < 0:
                raise ValueError
        except ValueError:
            messagebox.showwarning("입력 오류", "단가는 0 이상의 숫자로 입력해주세요.", parent=self)
            return
        self.result = (new_name, price, self.var_trans.get())
        self.destroy()


class GersangAutoCounterApp:
    WIN_WIDTH = 620
    WIN_HEIGHT_EXPANDED = 700
    WIN_HEIGHT_COLLAPSED = 560

    def __init__(self, root):
        self.root = root
        self.root.title("거상 드랍 & 수익 카운터")
        self.root.geometry(f"{self.WIN_WIDTH}x{self.WIN_HEIGHT_EXPANDED}")
        self.root.resizable(False, False)

        self.is_running = False
        self.ocr_engine = None
        self.start_time = None
        self.elapsed_saved = 0.0
        self.log_visible = True

        self.total_acquired = Counter()
        self.active_drops = defaultdict(list)
        self.last_x_positions = {}
        self.expiry_guard = {}
        self.saved_unknown_cores = []

        self.perfect_streak = Counter()
        self.transparent_done = set()
        self.last_transparent_time = {}
        self.log_cooldowns = {}
        self.tk_icon_cache = {}

        self.frame_tpl, self.frame_mask = load_frame_template()
        self.registered_icons = load_registered_icons()
        self.item_prices = load_prices()
        self.trans_disabled_items = load_trans_disabled()

        self._build_ui()
        self._update_loop()

        if self.frame_tpl is None:
            self.log("⚠️ 실행 폴더에 'frame_template.png' 파일이 없습니다.")
        else:
            fh, fw = self.frame_tpl.shape[:2]
            self.log(f"✅ 준비 완료 (테두리크기: {fw}x{fh} | 등록: {len(self.registered_icons)}개 | 개별투명화OFF: {len(self.trans_disabled_items)}개)")

        threading.Thread(target=self._init_ocr, daemon=True).start()

    def _init_ocr(self):
        try:
            self.ocr_engine = PaddleOCR(
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                enable_mkldnn=False,
                lang='korean'
            )
            self.log("✅ 자동 등록 OCR 준비 완료")
        except Exception as e:
            self.log(f"⚠️ OCR 로드 실패: {e}")

    def _build_ui(self):
        top_frame = ttk.Frame(self.root, padding=(10, 10, 10, 6))
        top_frame.pack(fill="x")

        self.btn_toggle = ttk.Button(top_frame, text="▶ 감지 시작", command=self.toggle_tracking, width=11)
        self.btn_toggle.pack(side="left", padx=(0, 2))
        ttk.Button(top_frame, text="🔄 초기화", command=self.reset_stats, width=8).pack(side="left", padx=2)
        ttk.Button(top_frame, text="📷 영역확인", command=self.capture_debug_area, width=9).pack(side="left", padx=2)
        ttk.Button(top_frame, text="💾 기록저장", command=self.save_record, width=9).pack(side="left", padx=2)
        ttk.Button(top_frame, text="📂 불러오기", command=self.load_record, width=9).pack(side="left", padx=2)

        self.topmost_var = tk.BooleanVar(value=True)
        self.root.attributes("-topmost", True)
        ttk.Checkbutton(
            top_frame,
            text="창 항상 위",
            variable=self.topmost_var,
            command=lambda: self.root.attributes("-topmost", self.topmost_var.get())
        ).pack(side="right")

        profit_frame = ttk.LabelFrame(self.root, text="실시간 수익 현황", padding=(12, 8))
        profit_frame.pack(fill="x", padx=10, pady=(0, 6))

        left_p = ttk.Frame(profit_frame)
        left_p.pack(side="left", fill="x", expand=True)
        ttk.Label(left_p, text="총 획득 수익", font=("맑은 고딕", 8), foreground="#555555").pack(anchor="w")
        self.lbl_total_profit = ttk.Label(left_p, text="0 냥", font=("맑은 고딕", 13, "bold"), foreground="#0055cc")
        self.lbl_total_profit.pack(anchor="w")

        right_p = ttk.Frame(profit_frame)
        right_p.pack(side="right", fill="x", expand=True)
        ttk.Label(right_p, text="시간당 예상 수익", font=("맑은 고딕", 8), foreground="#555555").pack(anchor="e")
        self.lbl_hourly_profit = ttk.Label(right_p, text="0 냥 / 시간", font=("맑은 고딕", 13, "bold"), foreground="#008844")
        self.lbl_hourly_profit.pack(anchor="e")

        coord_frame = ttk.Frame(self.root, padding=(10, 0, 10, 6))
        coord_frame.pack(fill="x")

        ttk.Label(coord_frame, text="Y 시작:").pack(side="left")
        self.var_y = tk.IntVar(value=25)
        ttk.Spinbox(coord_frame, from_=0, to=300, textvariable=self.var_y, width=5).pack(side="left", padx=(2, 10))

        ttk.Label(coord_frame, text="높이(H):").pack(side="left")
        self.var_h = tk.IntVar(value=120)
        ttk.Spinbox(coord_frame, from_=60, to=300, textvariable=self.var_h, width=5).pack(side="left", padx=(2, 10))

        self.lbl_timer = ttk.Label(coord_frame, text="사냥 시간: 00:00:00", font=("맑은 고딕", 9, "bold"))
        self.lbl_timer.pack(side="right")

        tree_frame = ttk.Frame(self.root, padding=(10, 0, 10, 4))
        tree_frame.pack(fill="both", expand=True)

        style = ttk.Style()
        style.configure("Item.Treeview", rowheight=28)

        self.tree = ttk.Treeview(
            tree_frame,
            columns=("trans", "count", "price", "subtotal"),
            show="tree headings",
            height=9,
            style="Item.Treeview"
        )
        self.tree.heading("#0", text="아이템 이름 (더블클릭 수정)")
        self.tree.heading("trans", text="투명화")
        self.tree.heading("count", text="수량")
        self.tree.heading("price", text="단가(냥)")
        self.tree.heading("subtotal", text="합계(냥)")

        self.tree.column("#0", width=225, anchor="w")
        self.tree.column("trans", width=55, anchor="center")
        self.tree.column("count", width=55, anchor="center")
        self.tree.column("price", width=110, anchor="e")
        self.tree.column("subtotal", width=125, anchor="e")
        self.tree.bind("<Double-1>", lambda e: self.edit_selected_item())

        self.ctx_menu = tk.Menu(self.root, tearoff=0)
        self.ctx_menu.add_command(label="✏️ 아이템 정보 수정", command=self.edit_selected_item)
        self.ctx_menu.add_command(label="🎨 선택 아이템 투명화 On/Off", command=self.toggle_selected_item_transparent)
        self.tree.bind("<Button-3>", self._on_tree_right_click)

        scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        mid_frame = ttk.Frame(self.root, padding=(10, 4))
        mid_frame.pack(fill="x")

        ttk.Button(mid_frame, text="✏️ 수정", command=self.edit_selected_item).pack(side="left", padx=(0, 2))
        ttk.Button(mid_frame, text="🎨 선택 투명화 On/Off", command=self.toggle_selected_item_transparent).pack(side="left", padx=2)
        ttk.Button(mid_frame, text="📂 icons", command=lambda: self._open_folder(ICONS_DIR)).pack(side="left", padx=2)
        ttk.Button(mid_frame, text="📂 기록폴더", command=lambda: self._open_folder(RECORDS_DIR)).pack(side="left", padx=2)
        ttk.Button(mid_frame, text="새로고침", command=self.reload_icons).pack(side="left", padx=2)
        ttk.Button(mid_frame, text="📋 복사", command=self.copy_summary).pack(side="right")

        log_header = ttk.Frame(self.root, padding=(10, 2, 10, 4))
        log_header.pack(fill="x")
        ttk.Label(log_header, text="상세 인식 & 분류 로그", font=("맑은 고딕", 8, "bold")).pack(side="left")

        self.btn_toggle_log = ttk.Button(log_header, text="🔽 로그 숨기기", command=self.toggle_log_visibility, width=13)
        self.btn_toggle_log.pack(side="right", padx=(4, 0))
        self.btn_clear_log = ttk.Button(log_header, text="로그 지우기", command=self.clear_log, width=10)
        self.btn_clear_log.pack(side="right")

        self.log_frame = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        self.log_frame.pack(fill="x")
        self.txt_log = tk.Text(self.log_frame, height=8, font=("맑은 고딕", 8), state="disabled", bg="#f7f7f7")
        log_scroll = ttk.Scrollbar(self.log_frame, orient="vertical", command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=log_scroll.set)
        self.txt_log.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")

    def toggle_log_visibility(self):
        if self.log_visible:
            self.log_frame.pack_forget()
            self.btn_clear_log.pack_forget()
            self.btn_toggle_log.configure(text="🔼 로그 보이기")
            self.root.geometry(f"{self.WIN_WIDTH}x{self.WIN_HEIGHT_COLLAPSED}")
            self.log_visible = False
        else:
            self.btn_clear_log.pack(side="right")
            self.log_frame.pack(fill="x")
            self.btn_toggle_log.configure(text="🔽 로그 숨기기")
            self.root.geometry(f"{self.WIN_WIDTH}x{self.WIN_HEIGHT_EXPANDED}")
            self.txt_log.see("end")
            self.log_visible = True

    def _on_tree_right_click(self, event):
        row_id = self.tree.identify_row(event.y)
        if row_id:
            self.tree.selection_set(row_id)
            self.ctx_menu.post(event.x_root, event.y_root)

    def toggle_selected_item_transparent(self):
        selected = self.tree.selection()
        if not selected:
            messagebox.showinfo("선택 필요", "투명화 설정을 변경할 아이템을 표에서 먼저 선택해주세요.")
            return

        item_name = self.tree.item(selected[0], "text").strip()
        if item_name in self.trans_disabled_items:
            self.trans_disabled_items.remove(item_name)
            self.transparent_done.discard(item_name)
            self.perfect_streak[item_name] = 0
            self.log(f"🎨 개별 투명화 켜짐: '{item_name}' (배경 제거 정제 활성화)")
        else:
            self.trans_disabled_items.add(item_name)
            self.log(f"⛔ 개별 투명화 꺼짐: '{item_name}' (배경 제거 정제 중지)")

        save_trans_disabled(self.trans_disabled_items)
        self._refresh_table()

    def _get_tk_icon(self, item_name):
        if item_name in self.tk_icon_cache:
            return self.tk_icon_cache[item_name]

        icon_path = os.path.join(ICONS_DIR, f"{item_name}.png")
        if not os.path.exists(icon_path):
            return None

        raw = cv2.imdecode(np.fromfile(icon_path, np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None:
            return None

        core = extract_core(raw, pad=2)
        resized = cv2.resize(core, (22, 22), interpolation=cv2.INTER_AREA)

        if len(resized.shape) == 3 and resized.shape[2] == 4:
            alpha = resized[:, :, 3:4].astype(np.float32) / 255.0
            bgr = resized[:, :, :3].astype(np.float32)
            bg = np.full_like(bgr, 255.0)
            blended = (bgr * alpha + bg * (1.0 - alpha)).astype(np.uint8)
            rgb = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
        else:
            rgb = cv2.cvtColor(resized[:, :, :3], cv2.COLOR_BGR2RGB)

        h, w = rgb.shape[:2]
        ppm_header = f"P6 {w} {h} 255\n".encode("ascii")
        ppm_data = ppm_header + rgb.tobytes()
        photo = tk.PhotoImage(data=ppm_data, format="PPM")
        self.tk_icon_cache[item_name] = photo
        return photo

    def clear_log(self):
        self.txt_log.configure(state="normal")
        self.txt_log.delete("1.0", "end")
        self.txt_log.configure(state="disabled")

    def _open_folder(self, path):
        try:
            os.startfile(path)
        except Exception as e:
            messagebox.showerror("폴더 열기 실패", f"폴더를 열 수 없습니다:\n{e}")

    def log(self, msg, cooldown_key=None, cooldown_sec=2.5):
        if cooldown_key is not None:
            now = time.time()
            if now - self.log_cooldowns.get(cooldown_key, 0) < cooldown_sec:
                return
            self.log_cooldowns[cooldown_key] = now

        def _append():
            self.txt_log.configure(state="normal")
            self.txt_log.insert("end", f"[{time.strftime('%H:%M:%S')}] {msg}\n")
            self.txt_log.see("end")
            self.txt_log.configure(state="disabled")
        self.root.after(0, _append)

    def _is_transparent_active(self, item_name):
        return item_name not in self.trans_disabled_items

    def _match_icon_score(self, search_core, tpl_core, tpl_mask):
        if search_core.shape[0] < tpl_core.shape[0] or search_core.shape[1] < tpl_core.shape[1]:
            return 0.0

        if tpl_mask is not None:
            res_masked = safe_match_result(cv2.matchTemplate(search_core, tpl_core, cv2.TM_CCOEFF_NORMED, mask=tpl_mask))
            score_masked = float(np.max(res_masked))
            res_raw = safe_match_result(cv2.matchTemplate(search_core, tpl_core, cv2.TM_CCOEFF_NORMED))
            score_raw = float(np.max(res_raw))
            return max(score_masked, score_raw * 0.96)
        else:
            res = safe_match_result(cv2.matchTemplate(search_core, tpl_core, cv2.TM_CCOEFF_NORMED))
            return float(np.max(res))

    def _try_make_item_transparent(self, item_name, new_norm_box, current_score):
        if not self._is_transparent_active(item_name) or item_name in self.transparent_done:
            return

        now = time.time()
        if now - self.last_transparent_time.get(item_name, 0) < 3.2:
            return

        icon_path = os.path.join(ICONS_DIR, f"{item_name}.png")
        if not os.path.exists(icon_path):
            return

        raw = cv2.imdecode(np.fromfile(icon_path, np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None:
            return

        is_already_rgba = (len(raw.shape) == 3 and raw.shape[2] == 4)

        if is_already_rgba and current_score >= PERFECT_SIM_THRESHOLD:
            self.perfect_streak[item_name] += 1
            self.last_transparent_time[item_name] = now
            streak = self.perfect_streak[item_name]
            if streak >= PERFECT_STREAK_TARGET:
                self.transparent_done.add(item_name)
                self.trans_disabled_items.add(item_name)
                save_trans_disabled(self.trans_disabled_items)
                self._refresh_table()
                self.log(f"✅ [배경제거 최종완료 → 개별투명화 OFF 저장] '{item_name}' (유사도 {current_score:.6f} 연속 {streak}회 달성)")
                return
            else:
                self.log(f"✨ [완벽매칭 검증 {streak}/{PERFECT_STREAK_TARGET}회] '{item_name}' (유사도 {current_score:.6f})")
        elif current_score < PERFECT_SIM_THRESHOLD:
            self.perfect_streak[item_name] = 0

        base_bgr = raw[:, :, :3]
        if base_bgr.shape == new_norm_box.shape:
            same_ratio = float(np.mean(np.max(cv2.absdiff(base_bgr, new_norm_box), axis=2) <= 10))
            if same_ratio > 0.92:
                return

        rgba_result, info = refine_transparent_cumulative(raw, new_norm_box, tolerance=26)
        self.last_transparent_time[item_name] = now

        if rgba_result is not None:
            if info["is_first_pass"] or info["removed_px"] >= 5:
                if save_image(icon_path, rgba_result):
                    core_raw = extract_core(rgba_result, pad=0)
                    bgr = core_raw[:, :, :3]
                    mask = np.where(core_raw[:, :, 3] > 128, 255, 0).astype(np.uint8)
                    self.registered_icons[item_name] = (bgr, mask)
                    self.tk_icon_cache.pop(item_name, None)
                    self._refresh_table()
                    tag = "초기 투명화" if info["is_first_pass"] else f"추가삭제 {info['removed_px']}px"
                    self.log(
                        f"🎨 [배경제거 정제] '{item_name}' ({tag} | 본체보존 {info['kept_ratio']:.1f}%)"
                    )

    def edit_selected_item(self):
        selected = self.tree.selection()
        if not selected:
            messagebox.showinfo("선택 필요", "수정할 아이템을 표에서 먼저 선택해주세요.")
            return

        old_name = self.tree.item(selected[0], "text").strip()
        is_trans_on = old_name not in self.trans_disabled_items
        dialog = EditItemDialog(self.root, old_name, self.item_prices.get(old_name, 0), trans_enabled=is_trans_on)
        self.root.wait_window(dialog)
        if dialog.result is None:
            return

        new_name, new_price, new_trans_on = dialog.result
        if new_name != old_name:
            old_path = os.path.join(ICONS_DIR, f"{old_name}.png")
            new_path = os.path.join(ICONS_DIR, f"{new_name}.png")
            if os.path.exists(old_path):
                if os.path.exists(new_path):
                    os.remove(old_path)
                else:
                    os.rename(old_path, new_path)
            if old_name in self.registered_icons:
                self.registered_icons[new_name] = self.registered_icons.pop(old_name)
            if old_name in self.tk_icon_cache:
                self.tk_icon_cache.pop(old_name)
            if old_name in self.perfect_streak:
                self.perfect_streak[new_name] = self.perfect_streak.pop(old_name)
            if old_name in self.transparent_done:
                self.transparent_done.remove(old_name)
                self.transparent_done.add(new_name)
            if old_name in self.trans_disabled_items:
                self.trans_disabled_items.remove(old_name)
            if old_name in self.total_acquired:
                self.total_acquired[new_name] += self.total_acquired.pop(old_name)
            if old_name in self.active_drops:
                self.active_drops[new_name].extend(self.active_drops.pop(old_name))
                self.active_drops[new_name].sort()
            if old_name in self.last_x_positions:
                self.last_x_positions[new_name] = self.last_x_positions.pop(old_name)
            self.item_prices.pop(old_name, None)

        if new_trans_on:
            self.trans_disabled_items.discard(new_name)
            self.transparent_done.discard(new_name)
            self.perfect_streak[new_name] = 0
        else:
            self.trans_disabled_items.add(new_name)
        save_trans_disabled(self.trans_disabled_items)

        self.item_prices[new_name] = new_price
        save_prices(self.item_prices)
        self._refresh_table()
        trans_label = "ON" if new_trans_on else "OFF"
        self.log(f"✏️ 수정 완료: {new_name} ({new_price:,} 냥 | 투명화 {trans_label})")

    def save_record(self):
        total_sec = int(self.elapsed_saved + (time.time() - self.start_time if self.is_running and self.start_time else 0))
        hrs, rem = divmod(total_sec, 3600)
        mins, secs = divmod(rem, 60)
        time_str = f"{hrs:02d}:{mins:02d}:{secs:02d}"

        total_profit = sum(cnt * self.item_prices.get(item, 0) for item, cnt in self.total_acquired.items())
        hourly_profit = int(total_profit / (total_sec / 3600)) if total_sec > 0 else 0
        now_dt = datetime.now()
        now_str = now_dt.strftime("%Y%m%d_%H%M%S")

        txt_path = os.path.join(RECORDS_DIR, f"사냥기록_{now_str}.txt")
        csv_path = os.path.join(RECORDS_DIR, f"사냥기록_{now_str}.csv")
        json_path = os.path.join(RECORDS_DIR, f"사냥기록_{now_str}.json")

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"=== 거상 사냥 정산 ({now_dt.strftime('%Y-%m-%d %H:%M:%S')}) ===\n")
            f.write(f"사냥 시간: {time_str} | 총 수익: {total_profit:,} 냥 | 시간당: {hourly_profit:,} 냥\n" + "-" * 45 + "\n")
            for item, cnt in self.total_acquired.most_common():
                price = self.item_prices.get(item, 0)
                f.write(f"- {item}: {cnt}개 (단가 {price:,}냥 / 합계 {cnt * price:,}냥)\n")

        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["기록일시", "사냥시간", "아이템명", "획득수량", "단가(냥)", "합계(냥)", "총수익(냥)", "시간당수익(냥)"])
            for item, cnt in self.total_acquired.most_common():
                price = self.item_prices.get(item, 0)
                writer.writerow([now_dt.strftime("%Y-%m-%d %H:%M:%S"), time_str, item, cnt, price, cnt * price, total_profit, hourly_profit])

        # 불러오기용 세션 JSON 저장
        session_data = {
            "saved_at": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": total_sec,
            "items": dict(self.total_acquired),
            "prices_snapshot": {item: self.item_prices.get(item, 0) for item in self.total_acquired}
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(session_data, f, ensure_ascii=False, indent=2)

        self.log(f"💾 기록 저장 완료: 사냥기록_{now_str} (.txt / .csv / .json)")
        messagebox.showinfo("저장 완료", f"기록이 저장되었습니다.\n사냥 시간: {time_str}\n총 수익: {total_profit:,} 냥\n시간당 수익: {hourly_profit:,} 냥")

    def load_record(self):
        filepath = filedialog.askopenfilename(
            title="불러올 사냥 기록(.json) 파일을 선택하세요",
            initialdir=RECORDS_DIR,
            filetypes=[("사냥 기록 파일", "*.json"), ("모든 파일", "*.*")]
        )
        if not filepath:
            return

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)

            loaded_items = data.get("items", {})
            loaded_sec = int(data.get("elapsed_sec", 0))
            loaded_prices = data.get("prices_snapshot", {})
            saved_at = data.get("saved_at", os.path.basename(filepath))

            if not isinstance(loaded_items, dict):
                raise ValueError("올바른 사냥 기록 파일 형식이 아닙니다.")

            # 현재 기록이 있으면 덮어쓸지 합산할지 선택
            merge_mode = False
            if sum(self.total_acquired.values()) > 0 or self.elapsed_saved > 0:
                ans = messagebox.askyesnocancel(
                    "불러오기 방식 선택",
                    "현재 진행 중인 사냥 내역이 있습니다.\n\n"
                    "[예] 현재 내역에 합산하여 이어하기\n"
                    "[아니오] 현재 내역을 지우고 불러온 기록으로 덮어쓰기\n"
                    "[취소] 불러오기 취소"
                )
                if ans is None:
                    return
                merge_mode = ans

            if not merge_mode:
                self.total_acquired.clear()
                self.active_drops.clear()
                self.last_x_positions.clear()
                self.expiry_guard.clear()
                self.elapsed_saved = float(loaded_sec)
            else:
                self.elapsed_saved += float(loaded_sec)

            if self.is_running:
                self.start_time = time.time()

            for item, cnt in loaded_items.items():
                self.total_acquired[item] += int(cnt)
                # 현재 단가표에 없는 아이템이면 저장 당시 단가 복원
                if item not in self.item_prices and item in loaded_prices:
                    self.item_prices[item] = int(loaded_prices[item])

            save_prices(self.item_prices)
            self._refresh_table()
            self.log(f"📂 기록 불러오기 완료 ({saved_at} | {'합산' if merge_mode else '덮어쓰기'})")
        except Exception as e:
            messagebox.showerror("불러오기 실패", f"기록 파일을 읽는 중 오류가 발생했습니다:\n{e}")

    def capture_debug_area(self):
        win = find_gersang_window()
        if not win:
            messagebox.showwarning("창 찾기 실패", "거상 게임 창을 찾을 수 없습니다.")
            return
        y, h = self.var_y.get(), self.var_h.get()
        with mss.MSS() as sct:
            shot = np.array(sct.grab({"left": win.left, "top": win.top, "width": win.width, "height": win.height}))[:, :, :3].copy()
            cv2.rectangle(shot, (0, y), (win.width - 1, y + h), (0, 0, 255), 3)
            cv2.rectangle(shot, (8, 80), (480, 220), (255, 0, 0), 2)
            out_path = os.path.join(BASE_DIR, "check_scan_area.png")
            if save_image(out_path, shot):
                self._open_folder(out_path)

    def reload_icons(self):
        self.frame_tpl, self.frame_mask = load_frame_template()
        self.registered_icons = load_registered_icons()
        self.item_prices = load_prices()
        self.trans_disabled_items = load_trans_disabled()
        self.tk_icon_cache.clear()
        self.saved_unknown_cores.clear()
        self.log_cooldowns.clear()
        self.expiry_guard.clear()
        self.perfect_streak.clear()
        self.transparent_done.clear()
        self._refresh_table()
        self.log(f"🔄 새로고침 완료 (등록: {len(self.registered_icons)}개 | 개별투명화OFF: {len(self.trans_disabled_items)}개)")

    def toggle_tracking(self):
        if not self.is_running:
            if self.frame_tpl is None:
                messagebox.showerror("파일 없음", "실행 폴더에 'frame_template.png' 파일이 필요합니다.")
                return
            win = find_gersang_window()
            if not win:
                messagebox.showwarning("창 찾기 실패", "거상 게임 창을 찾을 수 없습니다.")
                return
            self.is_running = True
            self.start_time = time.time()
            self.btn_toggle.configure(text="⏸ 일시정지")
            self.log(f"▶ 감지 시작 (창 크기: {win.width}x{win.height})")
            threading.Thread(target=self._detection_loop, daemon=True).start()
        else:
            self.is_running = False
            if self.start_time:
                self.elapsed_saved += time.time() - self.start_time
                self.start_time = None
            self.btn_toggle.configure(text="▶ 감지 시작")
            self.log("⏸ 일시정지")

    def reset_stats(self):
        self.total_acquired.clear()
        self.active_drops.clear()
        self.last_x_positions.clear()
        self.expiry_guard.clear()
        self.log_cooldowns.clear()
        self.elapsed_saved = 0.0
        if self.is_running:
            self.start_time = time.time()
        self._refresh_table()
        self.log("🔄 통계 초기화")

    def copy_summary(self):
        total_profit = sum(cnt * self.item_prices.get(item, 0) for item, cnt in self.total_acquired.items())
        lines = [f"[거상 사냥 정산 - {self.lbl_timer.cget('text')}]", f"총 수익: {total_profit:,} 냥 ({self.lbl_hourly_profit.cget('text')})"]
        for item, cnt in self.total_acquired.most_common():
            lines.append(f"- {item}: {cnt}개 ({cnt * self.item_prices.get(item, 0):,}냥)")
        self.root.clipboard_clear()
        self.root.clipboard_append("\n".join(lines))
        self.log("📋 클립보드에 복사되었습니다.")

    def _refresh_table(self):
        def _update():
            for row in self.tree.get_children():
                self.tree.delete(row)
            for item, cnt in self.total_acquired.most_common():
                price = self.item_prices.get(item, 0)
                trans_status = "OFF" if item in self.trans_disabled_items else "ON"
                icon_img = self._get_tk_icon(item)
                kwargs = {
                    "text": f" {item}",
                    "values": (trans_status, f"{cnt}개", f"{price:,}", f"{cnt * price:,}")
                }
                if icon_img is not None:
                    kwargs["image"] = icon_img
                self.tree.insert("", "end", **kwargs)
        self.root.after(0, _update)

    def _update_loop(self):
        total_sec = int(self.elapsed_saved + (time.time() - self.start_time if self.is_running and self.start_time else 0))
        hrs, rem = divmod(total_sec, 3600)
        mins, secs = divmod(rem, 60)
        self.lbl_timer.configure(text=f"사냥 시간: {hrs:02d}:{mins:02d}:{secs:02d}")

        total_profit = sum(cnt * self.item_prices.get(item, 0) for item, cnt in self.total_acquired.items())
        hourly_profit = int(total_profit / (total_sec / 3600.0)) if total_sec > 0 else 0
        self.lbl_total_profit.configure(text=f"{total_profit:,} 냥")
        self.lbl_hourly_profit.configure(text=f"{hourly_profit:,} 냥 / 시간")
        self.root.after(500, self._update_loop)

    def _read_latest_item_name(self, sct, win):
        if self.ocr_engine is None:
            return None, []
        msg_img = np.array(sct.grab({"left": win.left + 8, "top": win.top + 80, "width": 480, "height": 140}))[:, :, :3]
        found = []
        raw_texts = []
        for res in self.ocr_engine.predict(msg_img):
            for text in res['rec_texts']:
                if any(k in text for k in ("획득", "확득", "획특", "획독", "개를")):
                    raw_texts.append(text)
                    match = ITEM_PATTERN.search(text)
                    if match:
                        cleaned = clean_item_name(match.group(1))
                        if len(cleaned) >= 2:
                            found.append(cleaned)
        return (found[-1] if found else None), raw_texts

    def _detection_loop(self):
        win = find_gersang_window()
        if not win:
            self.is_running = False
            return

        fh, fw = self.frame_tpl.shape[:2]
        prev_total_frames = 0

        with mss.MSS() as sct:
            while self.is_running:
                try:
                    if win.isMinimized:
                        time.sleep(0.2)
                        continue

                    now = time.time()

                    strip_img = np.array(sct.grab({
                        "left": win.left, "top": win.top + self.var_y.get(),
                        "width": win.width, "height": self.var_h.get()
                    }))[:, :, :3]

                    if strip_img.shape[0] < fh or strip_img.shape[1] < fw:
                        time.sleep(0.05)
                        continue

                    if float(np.mean(strip_img)) < 15 or float(np.std(strip_img)) < 12:
                        time.sleep(0.05)
                        continue

                    res = safe_match_result(
                        cv2.matchTemplate(strip_img, self.frame_tpl, cv2.TM_CCOEFF_NORMED, mask=self.frame_mask)
                    )
                    max_score = float(np.max(res))

                    detected_frames = []
                    if 0.62 <= max_score <= 1.0:
                        for pt in zip(*np.where(res >= 0.62)[::-1]):
                            if all(abs(pt[0] - fx) > fw * 0.7 for fx, _ in detected_frames):
                                detected_frames.append(pt)
                    detected_frames.sort(key=lambda p: p[0], reverse=True)

                    current_counts = Counter()
                    current_x_positions = defaultdict(list)
                    unknown_boxes = []

                    for (fx, fy) in detected_frames:
                        box_img = strip_img[fy:fy + fh, fx:fx + fw]
                        if box_img.shape[:2] != (fh, fw) or np.mean(box_img) < 30 or np.std(box_img) < 35:
                            continue

                        search_core = extract_core(box_img, pad=3)
                        exact_core = extract_core(box_img, pad=0)

                        best_item, best_score = None, 0.0
                        second_item, second_score = None, 0.0

                        for item_name, (tpl_core, tpl_mask) in self.registered_icons.items():
                            score = self._match_icon_score(search_core, tpl_core, tpl_mask)
                            if score > best_score:
                                second_score, second_item = best_score, best_item
                                best_score, best_item = score, item_name
                            elif score > second_score:
                                second_score, second_item = score, item_name

                        slot_bucket = int(fx // max(1, fw * 0.5))
                        sub_info = f" (2순위: {second_item} {second_score:.6f})" if second_item and second_score >= 0.40 else ""

                        if best_item and best_score >= 0.62:
                            current_counts[best_item] += 1
                            current_x_positions[best_item].append(fx)
                            if best_item in self.trans_disabled_items:
                                state_tag = "개별투명화OFF"
                            elif best_item in self.transparent_done:
                                state_tag = "투명확정"
                            elif self.perfect_streak[best_item] > 0:
                                state_tag = f"완벽검증 {self.perfect_streak[best_item]}/{PERFECT_STREAK_TARGET}"
                            else:
                                state_tag = "배경제거중"

                            self.log(
                                f"🔍 [인식/분류] X={fx} → '{best_item}' 확정 (유사도 {best_score:.6f}, {state_tag}){sub_info}",
                                cooldown_key=f"det_{best_item}_{slot_bucket}",
                                cooldown_sec=2.8
                            )
                            if self._is_transparent_active(best_item) and best_item not in self.transparent_done:
                                self._try_make_item_transparent(best_item, box_img, best_score)

                        else:
                            cand_msg = f"최유사 '{best_item}'({best_score:.6f})" if best_item else "비교대상 없음"
                            self.log(
                                f"❓ [미분류 감지] X={fx} → 미등록 아이콘 ({cand_msg})",
                                cooldown_key=f"unk_{slot_bucket}",
                                cooldown_sec=2.2
                            )
                            unknown_boxes.append((box_img, exact_core, search_core, fx))

                    if unknown_boxes:
                        if len(unknown_boxes) == 1:
                            box_img, exact_core, search_core, fx = unknown_boxes[0]
                            name, raw_texts = self._read_latest_item_name(sct, win)
                            ocr_raw_str = f" | OCR원문: {raw_texts[-1]}" if raw_texts else ""

                            if name and name not in self.registered_icons:
                                save_image(os.path.join(ICONS_DIR, f"{name}.png"), box_img)
                                self.registered_icons[name] = (exact_core.copy(), None)
                                current_counts[name] += 1
                                current_x_positions[name].append(fx)
                                self.log(f"✨ [자동등록] X={fx} → '{name}' 신규 등록 완료{ocr_raw_str}")
                            elif name in self.registered_icons:
                                reg_core, reg_mask = self.registered_icons[name]
                                sim = self._match_icon_score(search_core, reg_core, reg_mask)
                                if sim >= 0.45:
                                    current_counts[name] += 1
                                    current_x_positions[name].append(fx)
                                    self.log(
                                        f"📝 [OCR보정분류] X={fx} → '{name}' (기존아이콘 유사도 {sim:.6f}){ocr_raw_str}",
                                        cooldown_key=f"ocr_fix_{name}",
                                        cooldown_sec=2.0
                                    )
                                    if self._is_transparent_active(name) and name not in self.transparent_done:
                                        self._try_make_item_transparent(name, box_img, sim)
                                else:
                                    self.log(
                                        f"🚫 [OCR충돌보류] X={fx} → OCR '{name}' 판독됐으나 기존 이미지와 불일치(유사도 {sim:.6f} < 0.45)",
                                        cooldown_key=f"ocr_conf_{name}",
                                        cooldown_sec=2.0
                                    )
                                    self._save_unknown(box_img, exact_core, f"conflict_{int(now * 10)}.png")
                            else:
                                self.log(
                                    f"📝 [OCR판독실패] X={fx} → 채팅창에서 아이템명 미발견{ocr_raw_str}",
                                    cooldown_key="ocr_none",
                                    cooldown_sec=2.0
                                )
                                self._save_unknown(box_img, exact_core, f"new_{int(now * 10)}.png")
                        else:
                            for box_img, exact_core, _, _ in unknown_boxes:
                                self._save_unknown(box_img, exact_core, f"multi_{int(now * 10)}.png")

                    updated = False
                    curr_total_frames = len(detected_frames)
                    all_items = set(current_counts.keys()) | set(self.active_drops.keys())

                    for item in all_items:
                        old_queue = self.active_drops[item]
                        queue = [exp for exp in old_queue if exp > now]
                        if len(queue) < len(old_queue):
                            self.expiry_guard[item] = now + 0.22

                        curr = current_counts[item]
                        x_list = sorted(current_x_positions[item], reverse=True)
                        prev_x_list = self.last_x_positions.get(item, [])

                        if curr > len(queue):
                            if now < self.expiry_guard.get(item, 0) and curr_total_frames <= prev_total_frames:
                                pass
                            else:
                                diff = curr - len(queue)
                                self.total_acquired[item] += diff
                                for _ in range(diff):
                                    queue.append(now + ICON_LIFETIME)
                                self.log(f"★ [획득카운트] {item} +{diff}개 (누적 {self.total_acquired[item]}개)")
                                updated = True

                        elif curr > 0 and curr == len(queue) and curr_total_frames >= prev_total_frames:
                            oldest_remaining = queue[0] - now
                            rightmost_x = x_list[0]
                            prev_rx = prev_x_list[0] if prev_x_list else None

                            shifted_near_expiry = (
                                oldest_remaining <= 0.35
                                and prev_rx is not None
                                and abs(rightmost_x - prev_rx) >= fw * 0.30
                            )
                            new_slot_appeared = (
                                len(prev_x_list) == len(x_list)
                                and any(
                                    all(abs(nx - px) >= fw * 0.45 for px in prev_x_list)
                                    for nx in x_list
                                )
                                and oldest_remaining <= 1.2
                            )

                            if shifted_near_expiry or new_slot_appeared:
                                queue.pop(0)
                                queue.append(now + ICON_LIFETIME)
                                self.total_acquired[item] += 1
                                reason = "만료직전 이동" if shifted_near_expiry else "신규슬롯 등장"
                                self.log(f"★ [연속교체:{reason}] {item} +1개 (누적 {self.total_acquired[item]}개)")
                                updated = True

                        if queue:
                            self.active_drops[item] = queue
                        else:
                            self.active_drops.pop(item, None)

                        if x_list:
                            self.last_x_positions[item] = x_list
                        elif not queue:
                            self.last_x_positions.pop(item, None)

                    prev_total_frames = curr_total_frames
                    if updated:
                        self._refresh_table()
                    time.sleep(0.01)

                except Exception as e:
                    self.log(f"오류: {e}")
                    time.sleep(0.5)

    def _save_unknown(self, box_img, core_img, fname):
        is_dup = any(
            float(np.max(safe_match_result(cv2.matchTemplate(core_img, prev, cv2.TM_CCOEFF_NORMED)))) >= 0.78
            for prev in self.saved_unknown_cores if prev.shape == core_img.shape
        )
        if not is_dup:
            self.saved_unknown_cores.append(core_img.copy())
            save_image(os.path.join(CAPTURED_DIR, fname), box_img)
            self.log(f"📸 [미등록저장] captured_icons/{fname}")


if __name__ == "__main__":
    root = tk.Tk()
    GersangAutoCounterApp(root)
    root.mainloop()
