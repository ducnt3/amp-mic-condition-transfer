#!/usr/bin/env python3
"""Build the portal-conversion DOCX from paper/main.tex with generated macros/tables expanded."""
from __future__ import annotations
import re, subprocess, sys, tempfile
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
PAPER = PROJ / "paper"
OUT = PROJ / "publication" / "molecular-informatics" / "manuscript-candidate.docx"


def expand(text: str, base: Path) -> str:
    def repl(m):
        f = base / m.group(1)
        if not f.exists():
            f = base / (m.group(1) + ".tex")
        return expand(f.read_text(), base) if f.exists() else m.group(0)
    return re.sub(r"\\input\{([^}]+)\}", repl, text)


def main() -> int:
    s = expand((PAPER / "main.tex").read_text(), PAPER)
    num = (PAPER / "tables" / "numbers.tex").read_text()
    defs = {m.group(1): m.group(2) for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", num)}
    s = re.sub(r"^\\newcommand.*$", "", s, flags=re.M)
    for name in sorted(defs, key=len, reverse=True):
        s = re.sub(r"\\" + name + r"(?![A-Za-z])\{\}", lambda m, v=defs[name]: v, s)
        s = re.sub(r"\\" + name + r"(?![A-Za-z])", lambda m, v=defs[name]: v, s)
    with tempfile.TemporaryDirectory() as td:
        flat = Path(td) / "main.tex"
        flat.write_text(s)
        subprocess.run([
            "pandoc", str(flat), "--from", "latex", "--to", "docx", "--citeproc",
            "--bibliography", str(PAPER / "references.bib"),
            "--resource-path", str(PAPER), "-o", str(OUT),
        ], check=True)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
