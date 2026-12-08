"""SCORER CHÍNH THỨC CỦA BTC: copy NGUYÊN VĂN từ official_tutorial_qwen2_vl_2b_ocr-1.ipynb (cell 4).

KHÔNG SỬA FILE NÀY. Đây là nguồn sự thật duy nhất để tính điểm (xem CONTRACTS.md, mục 5).
Nếu BTC cập nhật notebook: copy lại toàn bộ cell, ghi ngày cập nhật vào CONTRACTS.md.
Các hằng PART1_SYSTEM_PROMPT / PART2_SYSTEM_PROMPT / SUBMISSION_CONFIG bên dưới là của notebook,
KHÔNG phải prompt của đội; prompt của đội nằm ở prompts/.
"""
import json
import re
import unicodedata
import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment


def normalize_key(text: str) -> str:
    """Hàm chuẩn hóa key chính thức của BTC cho Phần 2 (Schema Induction)."""
    if not text:
        return ""
    s = str(text).strip().lower().replace("đ", "d").replace("Đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_")


assert normalize_key("SĐT liên hệ:") == "sdt_lien_he"
assert normalize_key("Đơn vị phát hành (VN)") == "don_vi_phat_hanh_vn"
print("normalize_key() OK!")

PART1_SYSTEM_PROMPT = (
    "Bạn là hệ thống trích xuất thông tin tài liệu tiếng Việt. "
    "Hãy đọc ảnh tài liệu và điền giá trị vào đúng JSON Schema được cung cấp.\n"
    "Quy tắc: (1) Ánh xạ ngữ nghĩa từ nhãn trên ảnh sang key trong schema; "
    "(2) Trả về null nếu trường không có trên ảnh, bị che hoặc ô trống; "
    "(3) Nếu có trường 'is_total_valid', kiểm tra phép tính tổng trên ảnh và trả về true/false; "
    "(4) Chỉ xuất duy nhất 1 JSON object hợp lệ."
)

PART2_SYSTEM_PROMPT = (
    "Bạn là hệ thống Schema Induction tiếng Việt tuân thủ Hybrid Rulebook.\n"
    "1. Đổi nhãn trên ảnh thành key bằng viết thường, bỏ dấu (đ -> d), thay ký tự đặc biệt/khoảng trắng bằng '_'.\n"
    "2. Chỉ trích xuất 3 vùng không nhãn: 'document_title', 'header_info', 'footer_note' (không có thì không sinh).\n"
    "3. Có nhãn luôn thắng Không nhãn (vd 'MST: ...' tách thành 'mst', không gộp vào 'header_info').\n"
    "4. Bỏ qua số trang, slogan, watermark. Ảnh trắng/mờ hoàn toàn -> {}.\n"
    "5. Mục trùng nhãn (Bên A / Bên B) gom thành nested object; bảng biểu dạng List[Dict]; ô trống -> null.\n"
    "Chỉ xuất duy nhất 1 JSON object hợp lệ."
)

SUBMISSION_CONFIG = {
    "base_model": "Qwen/Qwen2-VL-2B-Instruct",
    "lora_path": "qwen2_vl_2b_ocr_lora",
    "prompts": {
        "part1_schema_guided": {
            "system_prompt": PART1_SYSTEM_PROMPT,
            "user_prompt_template": "Hãy trích xuất thông tin từ ảnh tài liệu theo đúng JSON Schema sau:\n{schema}\nChỉ trả về JSON hợp lệ.",
        },
        "part2_schema_induction": {
            "system_prompt": PART2_SYSTEM_PROMPT,
            "user_prompt_template": "Hãy trích xuất toàn bộ thông tin tài liệu trong ảnh thành JSON theo đúng bộ quy tắc. Chỉ trả về JSON hợp lệ.",
        },
    },
    "sampling_params": {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "repetition_penalty": 1.0,
        "max_tokens": 1024,
        "enable_thinking": False,
    },
}

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def parse_model_output(raw_text: str):
    if not raw_text or not isinstance(raw_text, str):
        return {}, False
    text = _THINK_RE.sub("", raw_text).strip()
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    for candidate in (text, text[text.find("{") : text.rfind("}") + 1] if "{" in text and "}" in text else ""):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj, True
        except Exception:
            pass
    return {}, False


def _norm_val(v):
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return str(v)
    return re.sub(r"\s+", " ", str(v)).strip()


def values_match(p, g, threshold: float = 0.9) -> bool:
    p, g = _norm_val(p), _norm_val(g)
    if g is None:
        return p is None
    if p is None:
        return False
    if isinstance(g, bool):
        return p == g if isinstance(p, bool) else (str(p).lower() == str(g).lower())
    ps, gs = str(p), str(g)
    if ps == gs:
        return True
    ml = max(len(ps), len(gs))
    return (1.0 - Levenshtein.distance(ps, gs) / ml) >= threshold if ml > 0 else True


def _align_flatten(pred, gt, prefix=""):
    pf, gf = {}, {}
    if isinstance(gt, dict):
        pd = pred if isinstance(pred, dict) else {}
        for k in list(gt.keys()) + [x for x in pd.keys() if x not in gt]:
            path = f"{prefix}.{k}" if prefix else str(k)
            a, b = _align_flatten(pd.get(k), gt.get(k), path)
            pf.update(a); gf.update(b)
        return pf, gf
    if isinstance(gt, list):
        pl = pred if isinstance(pred, list) else []
        if all(isinstance(x, dict) for x in gt) and all(isinstance(x, dict) for x in pl) and pl and gt:
            sim = np.zeros((len(pl), len(gt)))
            for i, pr in enumerate(pl):
                for j, gr in enumerate(gt):
                    ks = set(gr.keys())
                    sim[i, j] = sum(1 for k in ks if k in pr and values_match(pr[k], gr[k])) / max(len(ks), len(pr), 1)
            ri, ci = linear_sum_assignment(-sim)
            mp, mg = set(ri.tolist()), set(ci.tolist())
            for r, c in zip(ri, ci):
                a, b = _align_flatten(pl[r], gt[c], f"{prefix}[{c}]")
                pf.update(a); gf.update(b)
            for j in range(len(gt)):
                if j not in mg:
                    _, b = _align_flatten(None, gt[j], f"{prefix}[{j}]"); gf.update(b)
            for i in range(len(pl)):
                if i not in mp:
                    a, _ = _align_flatten(pl[i], None, f"{prefix}[extra_{i}]"); pf.update(a)
            return pf, gf
        for idx in range(max(len(pl), len(gt))):
            a, b = _align_flatten(pl[idx] if idx < len(pl) else None, gt[idx] if idx < len(gt) else None, f"{prefix}[{idx}]")
            pf.update(a); gf.update(b)
        return pf, gf
    if pred is not None:
        pf[prefix] = pred
    if gt is not None or (prefix and pred is None):
        if not (gt is None and pred is not None):
            gf[prefix] = gt
    return pf, gf


def score_part1_sample(pred: dict, gt: dict) -> dict:
    pf, gf = _align_flatten(pred if isinstance(pred, dict) else {}, gt)
    tp = fp = fn = 0
    for k, gv in gf.items():
        if gv is None:
            if k in pf and pf[k] is not None:
                fp += 1
        elif k in pf and pf[k] is not None:
            if values_match(pf[k], gv):
                tp += 1
            else:
                fp += 1; fn += 1
        else:
            fn += 1
    for k, pv in pf.items():
        if k not in gf and pv is not None:
            fp += 1
    if tp == fp == fn == 0:
        return {"score": 1.0}
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return {"score": (2 * p * r / (p + r)) if (p + r) else 0.0}


def score_part2_sample(pred: dict, gt: dict) -> dict:
    pd = pred if isinstance(pred, dict) else {}
    if not gt:
        return {"f1_schema": 1.0, "f1_pair": 1.0, "score": 1.0} if not pd else {"f1_schema": 0.0, "f1_pair": 0.0, "score": 0.0}
    pf, gf = _align_flatten(pd, gt)
    pk, gk = set(pf.keys()), set(gf.keys())
    ktp = len(pk & gk)
    ps, rs = (ktp / len(pk) if pk else 0.0), (ktp / len(gk) if gk else 0.0)
    f1_s = (2 * ps * rs / (ps + rs)) if (ps + rs) else 0.0
    ptp = sum(1 for k in (pk & gk) if values_match(pf[k], gf[k]))
    pp, rp = (ptp / len(pk) if pk else 0.0), (ptp / len(gk) if gk else 0.0)
    f1_p = (2 * pp * rp / (pp + rp)) if (pp + rp) else 0.0
    return {"f1_schema": f1_s, "f1_pair": f1_p, "score": 0.3 * f1_s + 0.7 * f1_p}


def evaluate_predictions(records: list) -> dict:
    p1 = [r["metrics"]["score"] for r in records if r["task"] == "part1_schema_guided"]
    p2 = [r["metrics"]["score"] for r in records if r["task"] == "part2_schema_induction"]
    m1, m2 = (float(np.mean(p1)) if p1 else 0.0), (float(np.mean(p2)) if p2 else 0.0)
    final = 0.4 * m1 + 0.6 * m2 if (p1 and p2) else (m1 or m2)
    return {"num_samples": len(records), "score_p1": m1, "score_p2": m2, "final_score": final}

