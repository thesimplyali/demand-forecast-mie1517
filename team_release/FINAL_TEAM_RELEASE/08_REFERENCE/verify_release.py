"""Check an extracted team release using only the Python standard library."""
import argparse
import base64
from collections import Counter
import csv
from hashlib import file_digest, sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def markdown_links(doc):
    for m in re.finditer(r"!?\[[^]\n]+\]\(([^)\n]+)\)|^\s*\[[^]\n]+\]:\s*(\S+)|<(https?://[^>]+)>",
                         doc, re.MULTILINE):
        value=next(v for v in m.groups() if v is not None)
        if value.startswith("<") and value.endswith(">"):
            value=value[1:-1]
        yield value


class ReportLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.external_or_file_links=[]
        self.embedded_pngs=[]

    def handle_starttag(self, tag, attrs):
        for key,value in attrs:
            if key not in ("href","src") or not value:
                continue
            if key=="src" and value.startswith("data:image/png;base64,"):
                self.embedded_pngs.append(png_digest(value.partition(",")[2]))
            elif not value.startswith("#"):
                self.external_or_file_links.append(value)


def check_link(root, source, link):
    parsed=urlsplit(link)
    if parsed.scheme or parsed.netloc or parsed.path.startswith("/"):
        raise ValueError(f"Nonportable link in {source.relative_to(root)}: {link}")
    if parsed.path:
        target=(source.parent/unquote(parsed.path)).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise ValueError(f"Missing or out-of-release link in {source.relative_to(root)}: {link}")


def png_digest(contents):
    return sha256(base64.b64decode(contents)).hexdigest()


def text(value):
    return "".join(value) if isinstance(value,list) else value


def inspect(root):
    found=0
    docs=list(root.rglob("*.md"))
    for filename in docs:
        for link in markdown_links(filename.read_text(encoding="utf-8")):
            check_link(root,filename,link)
            found+=1
    notebook=root/"08_REFERENCE/nyc_final.ipynb"
    nb=json.loads(notebook.read_text(encoding="utf-8"))
    assert nb["nbformat"]==4
    code=[c for c in nb["cells"] if c["cell_type"]=="code"]
    if [c["execution_count"] for c in code]!=list(range(1,33)):
        raise ValueError("Missing or unordered saved notebook executions")
    notebook_links=0
    notebook_pngs=[]
    for cell in nb["cells"]:
        evidence=[text(cell["source"])] if cell["cell_type"]=="markdown" else []
        for output in cell.get("outputs", []):
            if output["output_type"]=="error":
                raise ValueError("Saved notebook has a cell error")
            data=output.get("data",{})
            if "text/markdown" in data:
                evidence.append(text(data["text/markdown"]))
            if "image/png" in data:
                notebook_pngs.append(png_digest(text(data["image/png"])))
        for item in evidence:
            for link in markdown_links(item):
                check_link(root,notebook,link)
                notebook_links+=1
    report=root/"08_REFERENCE/COURSE_REPORT.html"
    scan=ReportLinks()
    scan.feed(report.read_text(encoding="utf-8"))
    for link in scan.external_or_file_links:
        check_link(root,report,link)
    if len(notebook_pngs)!=38 or Counter(scan.embedded_pngs)!=Counter(notebook_pngs):
        raise ValueError("Notebook and HTML should contain the same 38 figure payloads")
    absent={".pt",".pth",".joblib",".npz",".parquet",".pkl",".zip",".pyc"}
    if any(p.suffix.lower() in absent or p.is_symlink() for p in root.rglob("*")):
        raise ValueError("Unexpected external dependency or duplicate payload")
    if list(root.rglob("*.ipynb"))!=[notebook]:
        raise ValueError("Exactly one editable notebook is expected")
    return {"markdown_documents":len(docs), "markdown_links_verified":found,
            "notebook_markdown_links_verified":notebook_links, "notebook_saved_code_cells":len(code),
            "notebook_embedded_pngs":len(notebook_pngs),
            "course_html_links_verified":len(scan.external_or_file_links),
            "course_html_embedded_pngs":len(scan.embedded_pngs)}


def verify(root):
    root=root.resolve()
    expected={}
    for line in (root/"MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        sha,name=line.split("  ",1)
        filename=(root/name).resolve()
        if name in expected or not filename.is_relative_to(root) or digest(filename)!=sha:
            raise ValueError(f"Manifest entry failed: {name}")
        expected[name]=sha
    names={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if names != set(expected)|{"MANIFEST.sha256"}:
        raise ValueError(f"Unexpected or unlisted paths: {names.symmetric_difference(set(expected)|{'MANIFEST.sha256'})}")
    details=inspect(root)
    for relative,sha in json.loads((root/"RELEASE_VERIFICATION.json").read_text(encoding="utf-8"))[
            "notebook_verification"]["report_sha256"].items():
        if expected[relative]!=sha:
            raise ValueError(f"Report checksum does not match verification record: {relative}")
    with (root/"03_RESULTS/ALL_MODEL_RESULTS.csv").open(newline="", encoding="utf-8") as stream:
        scores=list(csv.DictReader(stream))
    with (root/"03_RESULTS/EVENT_ABLATION_RESULTS.csv").open(newline="", encoding="utf-8") as stream:
        ablation=list(csv.DictReader(stream))
    record=json.loads((root/"RELEASE_VERIFICATION.json").read_text(encoding="utf-8"))
    if len(scores)!=record["saved_scores_verified"] or len(ablation)!=record["saved_c_ablation_rows_verified"]:
        raise ValueError("Result-table count does not match the release verification record")
    if any(record["portable_content_checks"][k]!=v for k,v in details.items()):
        raise ValueError("Content totals do not match the release verification record")
    return {"status":"pass","files":len(names),"payload_hashes_verified":len(expected),**details}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",nargs="?",type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    print(json.dumps(verify(args.directory),indent=2))
