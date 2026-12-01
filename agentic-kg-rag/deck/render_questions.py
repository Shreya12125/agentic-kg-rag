"""Fill likely_questions.template.md with values from the thesis macros -> likely_questions.md."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
vals = {}
for line in (HERE.parent / "thesis" / "generated" / "macro_keys.txt").read_text().splitlines():
    k, v = line.split("\t")
    vals[k] = float(v)


def fmt(m):
    kind, key = m.group(1), m.group(2)
    if kind == "d":
        return f"{vals[key]:.3f}"
    if kind == "d2":
        return f"{vals[key]:.2f}"
    if kind == "i":
        return f"{vals[key]:,.0f}"
    if kind in ("p", "p0"):
        return f"{100 * vals[key]:.{1 if kind == 'p' else 0}f}%"
    if kind == "dci":
        return f"{vals[key + '.d']:+.3f} [{vals[key + '.lo']:.3f}, {vals[key + '.hi']:.3f}]"
    if kind == "mag":
        return f"{-vals[key + '.d']:.3f} [{-vals[key + '.hi']:.3f}, {-vals[key + '.lo']:.3f}]"
    raise KeyError(kind)


text = re.sub(r"\{\{(\w+):([^}]+)\}\}", fmt, (HERE / "likely_questions.template.md").read_text())
text = text.replace("\\$", "$")
(HERE / "likely_questions.md").write_text(text)
print("likely_questions.md written")
