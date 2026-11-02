"""Read official notebook sources as data; never execute notebook cells."""
from pathlib import Path
import hashlib
import json
import re
import sys
import urllib.request
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(r"D:\KAGGLE\CarbonGlobe2026")
OUT = ROOT / "outputs/official_tutorial_review_20261102"
SOURCE = Path(r"C:\Users\86133\Downloads\01_data_tutorial.ipynb")
OUT.mkdir(parents=True, exist_ok=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def npy_header(member):
    version = np.lib.format.read_magic(member)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(member)
    else:
        raise ValueError(version)
    return {"shape": list(shape), "fortran": bool(fortran), "dtype": str(dtype),
            "header_bytes": member.tell()}


blob = SOURCE.read_bytes()
notebook = json.loads(blob)
cells = []
for index, cell in enumerate(notebook["cells"]):
    source = cell.get("source", [])
    source = source if isinstance(source, str) else "".join(source)
    cells.append({"index": index, "type": cell["cell_type"], "source": source})
(OUT / "notebook_cells.json").write_text(json.dumps(cells, ensure_ascii=False, indent=2), encoding="utf-8")
(OUT / "notebook_source.txt").write_text(
    "\n\n".join(f"CELL {c['index']} [{c['type']}]\n{c['source']}" for c in cells), encoding="utf-8")

report = {"source_path": str(SOURCE), "source_sha256": digest(blob),
          "source_bytes": len(blob), "nbformat": notebook["nbformat"],
          "cells": [{"index": c["index"], "type": c["type"], "source_lines": len(c["source"].splitlines())} for c in cells],
          "notebook_cells_executed": False}

folder_html = (OUT / "folder_page.html").read_text(encoding="utf-8")
names = sorted(set(re.findall(r'<strong[^>]*>([A-Za-z0-9_\-]+\.ipynb)</strong>', folder_html)))
report["public_folder_visible_notebooks"] = names
report["official_file_id"] = "1jaiamnb4ByaWIVm-T3Tt4-iG-X4RhBJ6"
request = urllib.request.Request(
    "https://drive.google.com/uc?export=download&id=" + report["official_file_id"],
    headers={"User-Agent": "Mozilla/5.0"})
try:
    with urllib.request.urlopen(request, timeout=20) as response:
        official = response.read(5 * 1024 * 1024 + 1)
        if len(official) > 5 * 1024 * 1024:
            raise ValueError("Official notebook exceeds bounded download size")
        official_nb = json.loads(official)
        if official_nb.get("nbformat") != 4:
            raise ValueError("Unexpected official notebook format")
        report["official_download"] = {"status": response.status, "bytes": len(official),
                                       "sha256": digest(official), "byte_identical_to_attachment": official == blob}
        (OUT / "official_01_data_tutorial.ipynb").write_bytes(official)
except Exception as exc:
    report["official_download"] = {"error": f"{type(exc).__name__}: {exc}"}

stats_path = PROJECT / "data/carbonglobe/data_stats/data_stats.npz"
with np.load(stats_path, allow_pickle=False) as stats:
    report["original_stats"] = {name: {"shape": list(stats[name].shape), "dtype": str(stats[name].dtype),
                                      **({"values": stats[name].tolist()} if stats[name].size <= 15 else {})}
                                for name in stats.files}
legacy = PROJECT / "data/carbonglobe/data_global/res_train4_test8.npz"
with zipfile.ZipFile(legacy) as archive:
    report["legacy_npz"] = {"path": str(legacy), "bytes": legacy.stat().st_size, "members": []}
    for info in archive.infolist():
        if not info.filename.endswith(".npy"):
            continue
        with archive.open(info) as member:
            header = npy_header(member)
        report["legacy_npz"]["members"].append({"name": info.filename, "zip_compression": info.compress_type,
                                                "stored_bytes": info.compress_size, **header})

cache = PROJECT / "artifacts/cache/cg_expanded_31ca48c962b56939"
report["cache_id_files"] = [p.name for p in cache.glob("*ids*")]
report["attachment_unchanged"] = digest(SOURCE.read_bytes()) == report["source_sha256"]
(OUT / "source_verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
