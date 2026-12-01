"""
Chapter gate for the thesis: voice, numbers, citations and claims.

    python -m scripts.style_check thesis/chapters/ch05_method.tex [...]

Checks, per chapter file:
  (a) voice: sentence-length mean/s.d., short and long sentence shares,
      sentences per paragraph and hedging rate against the fingerprint in
      thesis/style_guide.md; never-write phrases; first/second person;
  (b) numbers: every numeral in running prose outside math, macros, labels,
      references and citations is listed, so it can be justified (e.g. a year,
      a section number, a hyperparameter stated as a design choice);
  (c) citations: every \\cite key exists in thesis/references.bib;
  (d) claims: phrases that review/REVIEW.md marks as unsupported.
Prints a report; exit code 1 if a hard rule is broken.
"""

from __future__ import annotations

import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIB = ROOT / "thesis" / "references.bib"
NEVER = ["in today's", "rapidly evolving", "landscape", "delve", "tapestry", "realm", "pivotal", "paramount", "seamless",
         "cutting-edge", "groundbreaking", "it is worth noting", "it is important to note", "moreover", "furthermore",
         "firstly", "secondly", "lastly", "in conclusion", "upto", " ie;", "leverage", "state-of-the-art", "novel", "the first to",
         "dramatically", "far superior"]
FORBIDDEN_CLAIMS = ["cost-efficient", "cost efficient", "open-domain", "open domain", "clean gap", "0.41--0.51", "80.5",
                    "47 of the 50", "47/50", "a quarter of b", "beats iterative retrieval", "is more accurate than iterative"]
PERSON = re.compile(r"\b(we|our|us|i|my|you|your)\b", re.I)
HEDGE = re.compile(r"\b(may|might|could|seems?|appears?|likely|perhaps|possibly|tends? to|consistent with|suggests?)\b", re.I)


def prose(tex: str) -> str:
    t = re.sub(r"(?<!\\)%.*", "", tex)
    t = re.sub(r"\\item(\[[^\]]*\])?", "\n\n", t)
    t = re.sub(r"\\(begin|end)\{(itemize|enumerate|description)\}", "\n\n", t)
    for env in ("table", "figure", "equation", "align", "algorithm", "tabular", "tikzpicture", "itemize*"):
        t = re.sub(rf"\\begin\{{{env}\*?\}}.*?\\end\{{{env}\*?\}}", " ", t, flags=re.S)
    t = t.replace("\\$", " USD ")
    t = re.sub(r"\$[^$]*\$", " X ", t)
    t = re.sub(r"\\(R|Rd|Rs|Ri|Rp|Rci|Rdci|Rpci)(\[[^\]]*\])?\{[^}]*\}", " N ", t)
    t = re.sub(r"\\(cite|ref|label|eqref|input|includegraphics|url|texttt|chapter|section|subsection|subsubsection|caption)\*?(\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\\[A-Za-z]+\*?", " ", t)
    t = re.sub(r"[{}]", "", t)
    return t


def check(path: Path) -> bool:
    raw = path.read_text()
    p = prose(raw)
    paras = [x.strip() for x in re.split(r"\n\s*\n", p) if len(x.split()) >= 12]
    sents, per_para = [], []
    for para in paras:
        ss = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", re.sub(r"\s+", " ", para)) if len(s.split()) >= 3]
        sents += ss
        per_para.append(len(ss))
    ok = True
    print(f"== {path.name}")
    if sents:
        L = [len(s.split()) for s in sents]
        m, sd = st.mean(L), st.pstdev(L)
        short, long_ = sum(x <= 10 for x in L) / len(L), sum(x >= 40 for x in L) / len(L)
        hedge = sum(bool(HEDGE.search(s)) for s in sents) / len(sents)
        ppm = st.mean(per_para)
        flags = []
        if not 17 <= m <= 24: flags.append(f"mean sentence {m:.1f} outside 17-24")
        if not 7 <= sd <= 13: flags.append(f"s.d. {sd:.1f} outside 7-13")
        if not 0.10 <= short <= 0.30: flags.append(f"short share {short:.2f} outside 0.10-0.30")
        if long_ > 0.06: flags.append(f"long share {long_:.2f} > 0.06")
        if not 3 <= ppm <= 6: flags.append(f"sentences/paragraph {ppm:.1f} outside 3-6")
        if not 0.02 <= hedge <= 0.10: flags.append(f"hedging {hedge:.2f} outside 0.02-0.10")
        print(f"  voice: {len(sents)} sentences, mean {m:.1f}, sd {sd:.1f}, short {short:.2f}, long {long_:.2f}, "
              f"sent/para {ppm:.1f}, hedging {hedge:.2f}" + ("" if not flags else "  DRIFT: " + "; ".join(flags)))
        for s in sents:
            if len(s.split()) >= 45:
                print(f"    long sentence ({len(s.split())} words): {s[:110]}...")
    low = p.lower()
    for w in NEVER:
        if w in low:
            print(f"  NEVER-WRITE: '{w}'")
            ok = False
    for w in FORBIDDEN_CLAIMS:
        if w in low:
            print(f"  FORBIDDEN CLAIM: '{w}'")
            ok = False
    for mt in PERSON.finditer(p):
        ctx = p[max(0, mt.start() - 40):mt.end() + 40].replace("\n", " ")
        print(f"  PERSON: '{mt.group(0)}' in ...{ctx}...")
        ok = False
    nums = [(mt.group(0), p[max(0, mt.start() - 50):mt.end() + 30].replace("\n", " ")) for mt in re.finditer(r"(?<![A-Za-z_])\d[\d,.]*(?![A-Za-z])", p)]
    for n, ctx in nums:
        print(f"  NUMERAL '{n}': ...{ctx}...")
    keys = set(re.findall(r"@\w+\{([^,]+),", BIB.read_text())) if BIB.exists() else set()
    for m_ in re.finditer(r"\\cite[pt]?\{([^}]+)\}", raw):
        for k in m_.group(1).split(","):
            if k.strip() not in keys:
                print(f"  UNKNOWN CITATION: {k.strip()}")
                ok = False
    return ok


if __name__ == "__main__":
    results = [check(Path(a)) for a in sys.argv[1:]]
    sys.exit(0 if all(results) else 1)
