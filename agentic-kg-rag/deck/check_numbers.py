"""
List every numeral typed directly on a slide (outside result macros), so each
can be traced or justified. Result macros (\\R, \\Rd, \\Rs, \\Ri, \\Rp, \\Rdci,
\\Rpci, \\Rmagci and their keys) are removed first, as are notes, comments,
labels, citations, file names and lengths.

    python deck/check_numbers.py
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
files = [HERE / "main.tex"] + sorted((HERE / "sections").glob("*.tex"))
strip = [r"%.*", r"\\R[a-z]*(\[\d\])?\{[^}]*\}", r"\\note\{.*?\}\s*\\end\{frame\}", r"\\(acite|cite\w*|nocite|label|ref|includegraphics(\[[^]]*\])?|input|InputIfFileExists|bibliography\w*)\{[^}]*\}",
         r"\[[^]]*(mm|pt|cm|em|ex|textwidth|linewidth|textheight|paperwidth)[^]]*\]", r"-?\d*\.?\d+\s*(mm|pt|cm|em|ex)\b",
         r"\{-?\d*\.?\d+\\(textwidth|linewidth|textheight|paperwidth)\}", r"\\definecolor\{\w+\}\{HTML\}\{\w+\}",
         r"\((-?\d*\.?\d+),\s*(-?\d*\.?\d+)\)", r"(scale|aspect|length|inner sep|minimum \w+|xshift|yshift|text width|aspectratio|height|width)=[^,\]]*",
         r"\\[a-zA-Z]+\d*"]
out = []
for f in files:
    t = f.read_text()
    t = re.sub(r"\\note\{(?:[^{}]|\{[^{}]*\})*\}", "", t)
    for i, line in enumerate(t.splitlines(), 1):
        l = line
        for p in strip:
            l = re.sub(p, " ", l)
        nums = re.findall(r"(?<![A-Za-z])\d[\d,.]*", l)
        if nums:
            out.append(f"{f.name}:{i}: {', '.join(nums)}  | {line.strip()[:90]}")
print("\n".join(out))
print(f"{len(out)} lines with typed numerals", file=sys.stderr)
