"""Canonical Document AST: nguồn sự thật duy nhất để sinh CẢ ảnh (HTML) lẫn nhãn P1/P2.

Thiết kế "Single-AST Dual-Target" (docs/baseline/pipeline/05.1): domain sinh ra một `Doc`,
renderer vẽ đúng những gì có trong `Doc`, compiler biên dịch `Doc` → nhãn. Vì cả hai đều đọc
cùng một cây, nhãn không bao giờ lệch chữ so với ảnh.

Quy ước:
- `label` là nhãn hiển thị trên ảnh, KHÔNG kèm dấu ':' (renderer tự thêm).
- `value=None` nghĩa là nhãn có mặt nhưng ô trống → renderer vẽ "......", nhãn P2 = null.
- `sem` là tên key tiếng Anh dùng cho Phần 1; có thể là tuple các từ đồng nghĩa để compiler
  bốc ngẫu nhiên (đa dạng schema).
- Mọi chuỗi phải được viết đúng như sẽ hiển thị (in hoa sẵn nếu muốn in hoa; KHÔNG dùng
  CSS text-transform vì sẽ làm lệch nhãn).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union

Sem = Union[str, tuple]


@dataclass
class Field:
    label: str
    value: str | None
    sem: Sem
    zone: str = "body"  # "header": nhãn nằm ở vùng đầu trang (vd MST cạnh tên công ty) — Luật 3


@dataclass
class Group:
    """Khối có nhãn nhóm (Bên A / Bên B, Người gửi / Người nhận) → nested object (Luật 5)."""
    label: str
    sem: Sem
    fields: list[Field]


@dataclass
class Column:
    label: str
    sem: Sem


@dataclass
class Table:
    """Bảng có tiêu đề → key = normalize_key(title), giá trị List[Dict] (Luật 5)."""
    title: str
    sem: Sem
    columns: list[Column]
    rows: list[list[str | None]]


Item = Union[Field, Group, Table]


@dataclass
class Noise:
    """Các thành phần hiển thị nhưng BỊ BỎ QUA trong nhãn (Luật 4)."""
    slogan: str | None = None
    page_no: str | None = None
    watermark: str | None = None


@dataclass
class Doc:
    domain: str
    title: str | None                      # → document_title (vùng không nhãn)
    header_lines: list[str]                # → header_info (nối bằng 1 dấu cách)
    items: list[Item]                      # header-zone fields + body
    footer_note: str | None = None         # → footer_note
    noise: Noise = field(default_factory=Noise)
    distractors: list[Sem] = field(default_factory=list)  # key P1 hợp lý nhưng KHÔNG có trên ảnh → null
    total_valid: bool | None = None        # nếu domain có phép cộng tổng: tổng in trên ảnh có đúng không
    layout_hint: str = "form"              # "form" | "receipt" | "contract": gợi ý cho renderer
    meta: dict = field(default_factory=dict)

    def all_fields(self):
        for it in self.items:
            if isinstance(it, Field):
                yield it
            elif isinstance(it, Group):
                yield from it.fields

    def visible_strings(self) -> list[str]:
        """Mọi chuỗi (không None) sẽ xuất hiện trên ảnh: dùng cho chốt QC 'value-in-HTML'."""
        out = []
        if self.title:
            out.append(self.title)
        out += self.header_lines
        for it in self.items:
            if isinstance(it, Field):
                out += [it.label] + ([it.value] if it.value is not None else [])
            elif isinstance(it, Group):
                out.append(it.label)
                for f in it.fields:
                    out += [f.label] + ([f.value] if f.value is not None else [])
            else:
                out.append(it.title)
                out += [c.label for c in it.columns]
                out += [c for r in it.rows for c in r if c is not None]
        if self.footer_note:
            out.append(self.footer_note)
        return out
