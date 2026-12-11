"""Render Doc AST → HTML (Jinja2) → ảnh PNG (Playwright/Chromium).

4 biến thể bố cục (`variant` 1..4). Theo 05.1 §3.4, biến thể 4 dành RIÊNG cho tập val để đo khả
năng tổng quát hóa sang bố cục chưa thấy. Mọi chuỗi in ra lấy nguyên văn từ AST (không
text-transform), nên nhãn luôn khớp ảnh.
"""
from __future__ import annotations

import json
import random

from jinja2 import Environment

from .doc_ast import Doc, Field, Group, Table

FONTS_SANS = ["Arial", "Helvetica", "Roboto", "Inter", "Noto Sans", "Open Sans", "Tahoma", "Verdana",
              "Segoe UI", "Fira Sans", "Liberation Sans", "DejaVu Sans", "Montserrat"]
FONTS_SERIF = ["Times New Roman", "Georgia", "Noto Serif", "Liberation Serif", "DejaVu Serif", "Lora", "Gelasio"]
FONTS_MONO = ["Courier New", "Liberation Mono", "DejaVu Sans Mono", "Menlo", "Consolas", "FreeMono"]
EMPTY_MARKS = ["....................", "...............", "________________", "…………………………", ""]

TEMPLATE = r"""<!doctype html><html><head><meta charset="utf-8">
{%- if s.webfont %}<link href="https://fonts.googleapis.com/css2?family={{ s.webfont|replace(' ', '+') }}&display=block&subset=vietnamese" rel="stylesheet">{% endif -%}
<style>
body{margin:0;background:{{s.page_bg}};}
#doc{position:relative;width:{{s.width}}px;padding:{{s.pad}}px {{s.pad+6}}px;background:{{s.bg}};color:{{s.fg}};
 font-family:'{{s.font}}',{{s.fallback}};font-size:{{s.fs}}px;line-height:{{s.lh}};box-sizing:border-box;overflow:hidden}
.hdr{display:flex;justify-content:space-between;gap:16px;align-items:flex-start;margin-bottom:6px}
.hdr.center{flex-direction:column;align-items:center;text-align:center}
.hl{font-weight:{{s.hl_weight}}}
.hfield{white-space:nowrap}
.title{text-align:center;font-weight:700;font-size:{{s.fs*s.title_scale}}px;margin:{{s.gap}}px 0 {{s.gap}}px;letter-spacing:{{s.title_ls}}px}
.f{margin:{{s.fgap}}px 0}
.lb{font-weight:{{s.lb_weight}};font-size:{{s.lb_scale|default(1)}}em;opacity:{{s.lb_op|default(1)}};{{s.lb_extra|default("")}}}
.grid2{display:grid;grid-template-columns:1fr 1fr;column-gap:22px}
.kv{border-collapse:collapse;width:100%;margin:4px 0}
.kv td{border:1px solid {{s.line}};padding:3px 6px;vertical-align:top}
.kv td.k{width:38%;font-weight:600;background:{{s.cellbg}}}
.stack .lb{display:block;font-size:{{s.fs*0.78}}px;opacity:.75}
.groups{display:flex;gap:14px;margin:{{s.gap}}px 0}
.groups.col{flex-direction:column}
.grp{flex:1;border:{{s.grp_border}};padding:6px 8px;border-radius:{{s.radius}}px}
.gt{font-weight:700;margin-bottom:3px}
.tt{font-weight:700;margin:{{s.gap}}px 0 3px}
table.t{border-collapse:collapse;width:100%}
table.t th,table.t td{padding:{{s.cellpad}}px 5px;text-align:left;{{s.tborder}}}
table.t th{font-weight:700;background:{{s.thbg}};color:{{s.thfg|default('inherit')}}}
.rt{text-align:right}.rt .grid2{display:block}
.sep{border-top:1px {{s.sep_style}} {{s.line}};margin:6px 0}
.footer{font-style:italic;margin-top:{{s.gap}}px;{{'text-align:center' if s.center_footer else ''}}}
.slogan{text-align:center;margin-top:8px;font-style:{{s.slogan_style}}}
.page{text-align:right;font-size:{{s.fs*0.8}}px;margin-top:8px;opacity:.8}
{%- if s.hand_values %}.v{font-family:'{{ s.webfont }}',cursive;font-size:1.12em;color:{{ s.ink }}}{% endif %}
.wm{position:absolute;left:50%;top:{{s.wm_top}}%;transform:translate(-50%,-50%) rotate({{s.wm_rot}}deg);
 font-size:{{s.fs*4}}px;font-weight:800;color:rgba(200,30,30,{{s.wm_alpha}});white-space:nowrap;pointer-events:none}
</style></head><body><div id="doc">

{%- macro val(v) -%}{%- if v is none -%}<span class="empty">{{ s.empty }}</span>{%- else -%}<span class="v">{{ v }}</span>{%- endif -%}{%- endmacro -%}
{%- macro field(f) -%}
 {%- if s.kv_mode == 'stack' -%}<div class="f stack"><span class="lb">{{ f.label }}</span>{{ val(f.value) }}</div>
 {%- else -%}<div class="f"><span class="lb">{{ f.label }}{{ s.colon }}</span> {{ val(f.value) }}</div>{%- endif -%}
{%- endmacro -%}
{%- macro fields_block(fs) -%}
 {%- if s.kv_mode == 'table' -%}<table class="kv">{% for f in fs %}<tr><td class="k">{{ f.label }}</td><td>{{ val(f.value) }}</td></tr>{% endfor %}</table>
 {%- elif s.kv_mode == 'grid2' and fs|length > 2 -%}<div class="grid2">{% for f in fs %}{{ field(f) }}{% endfor %}</div>
 {%- else -%}{% for f in fs %}{{ field(f) }}{% endfor %}{%- endif -%}
{%- endmacro -%}

{%- if header_lines or header_fields -%}
<div class="hdr {{ 'center' if s.hdr_center else '' }}">
  {%- if header_lines %}<div>{% for l in header_lines %}<div class="hl">{{ l }}</div>{% endfor %}</div>{% endif -%}
  {%- if header_fields %}<div>{% for f in header_fields %}<div class="hfield"><span class="lb">{{ f.label }}{{ s.colon }}</span> {{ val(f.value) }}</div>{% endfor %}</div>{% endif -%}
</div>
{%- endif -%}
{%- if s.sep_after_header %}<div class="sep"></div>{% endif -%}
{%- if title %}<div class="title">{{ title }}</div>{% endif -%}

{%- for blk in blocks -%}
 {%- if blk.kind == 'fields' -%}{% if blk.right %}<div class="rt">{{ fields_block(blk.data) }}</div>{% else %}{{ fields_block(blk.data) }}{% endif %}
 {%- elif blk.kind == 'groups' -%}
  <div class="groups {{ 'col' if s.groups_col else '' }}">{% for g in blk.data %}<div class="grp"><div class="gt">{{ g.label }}{{ s.group_colon }}</div>{{ fields_block(g.fields) }}</div>{% endfor %}</div>
 {%- elif blk.kind == 'table' -%}{% set t = blk.data %}
  {%- if s.sep_around_table %}<div class="sep"></div>{% endif -%}
  <div class="tt">{{ t.title }}{{ s.table_colon }}</div>
  <table class="t"><tr>{% for c in t.columns %}<th>{{ c.label }}</th>{% endfor %}</tr>
  {% for r in t.rows %}<tr>{% for c in r %}<td>{%- if c is not none -%}<span class="v">{{ c }}</span>{%- endif -%}</td>{% endfor %}</tr>{% endfor %}</table>
  {%- if s.sep_around_table %}<div class="sep"></div>{% endif -%}
 {%- endif -%}
{%- endfor -%}

{%- if footer_note %}<div class="footer">{{ footer_note }}</div>{% endif -%}
{%- if noise.slogan %}<div class="slogan">{{ noise.slogan }}</div>{% endif -%}
{%- if noise.page_no %}<div class="page">{{ noise.page_no }}</div>{% endif -%}
{%- if noise.watermark %}<div class="wm">{{ noise.watermark }}</div>{% endif -%}
</div></body></html>"""

_env = Environment(autoescape=True)
_tpl = _env.from_string(TEMPLATE)


def sample_style(rng: random.Random, doc: Doc, variant: int) -> dict:
    receipt = doc.layout_hint == "receipt"
    contract = doc.layout_hint == "contract"
    if receipt:
        font = rng.choice(FONTS_MONO + FONTS_SANS)
    elif contract:
        font = rng.choice(FONTS_SERIF + FONTS_SANS[:4])
    else:
        font = rng.choice(FONTS_SANS + FONTS_SERIF)
    fallback = "monospace" if font in FONTS_MONO else ("serif" if font in FONTS_SERIF else "sans-serif")
    kv_mode = {1: "line", 2: "grid2", 3: "table", 4: "stack"}[variant]
    if receipt and kv_mode in ("grid2", "table"):
        kv_mode = "line"
    tone = rng.choice(["#ffffff", "#fdfcf7", "#f8f6ef", "#fbfbfb", "#f4f1e8"])
    return dict(
        font=font, fallback=fallback,
        width=rng.randint(330, 430) if receipt else rng.randint(680, 920),
        pad=rng.randint(14, 34), bg=tone, page_bg=tone,
        fg=rng.choice(["#111", "#1a1a1a", "#222", "#2b2b2b", "#0f1b33"]),
        fs=rng.randint(13, 17) if not receipt else rng.randint(12, 15),
        lh=rng.choice([1.3, 1.4, 1.5, 1.6]),
        hl_weight=rng.choice([400, 600, 700]), lb_weight=rng.choice([400, 600, 700]),
        title_scale=rng.choice([1.2, 1.35, 1.5, 1.7]), title_ls=rng.choice([0, 0.5, 1, 2]),
        gap=rng.randint(6, 14), fgap=rng.randint(1, 5),
        colon=rng.choice([":", ":", ": ", ""]) if kv_mode != "stack" else "",
        group_colon=rng.choice(["", ":"]), table_colon=rng.choice(["", ":"]),
        kv_mode=kv_mode,
        hdr_center=receipt or (variant == 2) or rng.random() < 0.2,
        sep_after_header=receipt or rng.random() < 0.3,
        sep_around_table=receipt,
        sep_style=rng.choice(["dashed", "dotted", "solid"]),
        line=rng.choice(["#333", "#555", "#777", "#999"]),
        cellbg=rng.choice(["transparent", "#f0f0f0", "#eef3fb"]),
        thbg=rng.choice(["transparent", "#eeeeee", "#e8eef7"]) if not receipt else "transparent",
        tborder=("border-bottom:1px dashed #777" if receipt else rng.choice([
            "border:1px solid #444", "border:1px solid #888", "border-bottom:1px solid #aaa", "border:1px dashed #666"])),
        cellpad=rng.randint(2, 5),
        grp_border=rng.choice(["1px solid #555", "1px dashed #777", "none", "2px solid #333"]),
        radius=rng.choice([0, 0, 4, 8]),
        groups_col=receipt or variant == 4 or rng.random() < 0.3,
        empty=rng.choice(EMPTY_MARKS),
        center_footer=receipt or rng.random() < 0.4,
        slogan_style=rng.choice(["italic", "normal"]),
        wm_top=rng.randint(25, 60), wm_rot=rng.randint(-35, -15), wm_alpha=rng.choice([0.12, 0.18, 0.25]),
    )


THBG_BTC = [("#d9e2f3", None), ("#dbeafe", None), ("#e2efda", None), ("#fce4d6", None), ("#e7e6e6", None),
            ("#1f4e79", "#ffffff"), ("#2f5597", "#ffffff"), ("#385723", "#ffffff"), ("#c00000", "#ffffff")]


def btc_style(rng: random.Random, doc: Doc) -> dict:
    """Bố cục kiểu đề BTC chung kết: header trái (tên + địa chỉ) & MST phải, tiêu đề giữa, trường 2 cột,
    bảng có hàng tiêu đề tô màu, tổng căn phải, ghi chú nghiêng, watermark đỏ chéo."""
    s = sample_style(rng, doc, rng.choice([1, 2, 2, 3]))
    bg, fg = rng.choice(THBG_BTC)
    s.update(font=rng.choice(["Arial", "Roboto", "Noto Sans", "Open Sans", "Segoe UI", "Tahoma", "Times New Roman", "Inter"]),
             fallback="sans-serif", hdr_center=False, hl_weight=700, kv_mode="grid2" if rng.random() < 0.65 else "line",
             thbg=bg, thfg=fg or "inherit", tborder=rng.choice(["border:1px solid #444", "border:1px solid #888", "border:1px solid #bbb"]),
             post_table_right=rng.random() < 0.7, title_scale=rng.choice([1.4, 1.5, 1.7]), sep_after_header=rng.random() < 0.6,
             center_footer=rng.random() < 0.3, wm_alpha=rng.choice([0.12, 0.18, 0.25, 0.32]), wm_rot=rng.randint(-40, -20),
             colon=":", width=rng.randint(720, 900) if doc.layout_hint != "receipt" else s["width"])
    return s


def to_html(doc: Doc, style: dict) -> str:
    header_fields = [it for it in doc.items if isinstance(it, Field) and it.zone == "header"]
    blocks: list[dict] = []
    for it in doc.items:
        if isinstance(it, Field):
            if it.zone == "header":
                continue
            if blocks and blocks[-1]["kind"] == "fields":
                blocks[-1]["data"].append(it)
            else:  # khối trường ngay sau bảng (Tổng cộng...) căn phải nếu style yêu cầu (kiểu BTC)
                right = bool(style.get("post_table_right")) and bool(blocks) and blocks[-1]["kind"] == "table"
                blocks.append({"kind": "fields", "data": [it], "right": right})
        elif isinstance(it, Group):
            if blocks and blocks[-1]["kind"] == "groups" and len(blocks[-1]["data"]) < 2:
                blocks[-1]["data"].append(it)
            else:
                blocks.append({"kind": "groups", "data": [it]})
        elif isinstance(it, Table):
            blocks.append({"kind": "table", "data": it})
    return _tpl.render(s=style, title=doc.title, header_lines=doc.header_lines, header_fields=header_fields,
                       blocks=blocks, footer_note=doc.footer_note, noise=doc.noise)


class Renderer:
    """Giữ một trình duyệt Chromium mở để render hàng loạt."""

    def __init__(self):
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        try:
            self._browser = self._pw.chromium.launch()
        except Exception:  # máy chưa chạy `playwright install chromium` → thử Chrome hệ thống
            self._browser = self._pw.chromium.launch(channel="chrome")
        self._pages: dict[float, object] = {}

    def _page(self, scale: float):
        if scale not in self._pages:
            self._pages[scale] = self._browser.new_page(viewport={"width": 1200, "height": 900}, device_scale_factor=scale)
        return self._pages[scale]

    def render(self, html: str, out_path: str, scale: float = 1.0) -> str:
        """Ghi PNG; trả về innerText của tài liệu (cho chốt QC so khớp chuỗi)."""
        return self.render_boxes(html, out_path, scale)[0]

    def render_boxes(self, html: str, out_path: str, scale: float = 1.0) -> tuple[str, list[dict]]:
        """Như render() nhưng trả thêm hộp bao (pixel trên ảnh PNG) của từng giá trị `<span class="v">`.
        Dùng để che cục bộ (lóa/mờ) đúng vị trí một giá trị → nhãn của trường đó = null."""
        page = self._page(scale)
        web = "fonts.googleapis.com" in html
        page.set_content(html, wait_until="networkidle" if web else "load")
        if web:
            page.evaluate("document.fonts.ready.then(() => true)")
        el = page.query_selector("#doc")
        el.screenshot(path=out_path)
        boxes = page.evaluate("""() => {
            const d = document.querySelector('#doc').getBoundingClientRect();
            return [...document.querySelectorAll('#doc .v')].map(e => {
                const r = e.getBoundingClientRect();
                return {text: e.innerText, x0: r.left - d.left, y0: r.top - d.top, x1: r.right - d.left, y1: r.bottom - d.top};
            });
        }""")
        for b in boxes:
            for k in ("x0", "y0", "x1", "y1"):
                b[k] *= scale
        return el.inner_text(), boxes

    def webfont_ok(self, family: str, scale: float = 1.0) -> bool:
        """Font web vừa render có thật sự được tải không (máy offline → rơi về font hệ thống)."""
        css = json.dumps(f"16px '{family}'")  # vd "16px 'Patrick Hand'"
        return bool(self._page(scale).evaluate(f"document.fonts.check({css})"))

    def close(self):
        self._browser.close()
        self._pw.stop()
