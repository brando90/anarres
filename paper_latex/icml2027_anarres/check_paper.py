"""Check the anonymous ICML PDFs and typeset data against Experiment 08."""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parents[1] / "experiments/08_math_selector_feasibility_start_30Dec2026"
sys.path.insert(0, str(STUDY))


def output(*args):
    return subprocess.check_output(args, text=True, cwd=ROOT)


def require(ok, what):
    if not ok:
        raise ValueError(what)


def check(pdf, stem, extended):
    log = (ROOT / "target" / f"{stem}.log").read_text()
    bad = re.findall(
        r"^.*(?:Overfull|undefined (?:references|citations)"
        r"|Warning:.*(?:undefined|multiply defined)|missing character|^!).*$",
        log,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    require(not bad, bad)
    text = output("pdftotext", "-raw", pdf, "-")
    pages = text.rstrip("\n\f").split("\f")
    info = output("pdfinfo", pdf)
    require("Anonymous Authors" in pages[0] and "Anonymous Authors" in info, "author field")
    visible = text.replace("anon.email@domain.com", "") + info + output("pdfinfo", "-url", pdf)
    leaks = re.findall(
        r"anarres|brando|miranda|stanford|vals\.ai|/Users/|github\.com|[\w.-]+@[\w.-]+\.\w+|\?\?",
        visible,
        re.IGNORECASE,
    )
    require(not leaks, leaks)
    require("Type 3" not in output("pdffonts", pdf), "Type 3 font")
    refs = next(i for i, p in enumerate(pages, 1) if "\nReferences\n" in p)
    require(refs <= 8, "main text exceeds eight pages")
    require("AI Disclosure Statement" in text and "Impact Statement" in text, "disclosures")
    require("12,288" in text and "0.125" in text and "0.2355" in text, "missing evidence")
    if extended:
        require("all choices on the new cohorts" in text, "missing supplementary table")
    else:
        require(len(pages) <= 8, "submission including bibliography exceeds eight pages")
    print(f"{pdf}: {len(pages)} pages, references start on page {refs}, PDF checks passed.")


def main():
    from paper_table import disagreements, supplement, table

    data = json.loads((STUDY / "summary.json").read_text())
    for name, func in [
        ("feasibility", table),
        ("choices", supplement),
        ("disagreements", disagreements),
    ]:
        require((ROOT / f"generated/{name}.tex").read_text() == func(data), name)
    check("anarres_icml2027_draft.pdf", "main", False)
    check("00_main_arxiv.pdf", "00_main_arxiv", True)


if __name__ == "__main__":
    main()
