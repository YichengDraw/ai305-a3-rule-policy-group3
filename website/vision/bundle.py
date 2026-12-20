"""Assemble the Python-only vision worker inputs from the frozen Studio tree."""

import ast
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

here = Path(__file__).resolve().parent
root = here.parents[1]


def pack(dest):
    seen = set()
    pending = ["demo.source_spacing", "demo.demo_policy", "demo", "native_nn"]
    with ZipFile(dest, "w", compression=ZIP_DEFLATED) as z:

        def add(source, name):
            # Avoid embedding checkout timestamps, paths or platform-specific permissions.
            item = ZipInfo(Path(name).as_posix())
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(item, source.read_bytes(), compress_type=ZIP_DEFLATED)

        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            path = Path(*name.split("."))
            path = path / "__init__.py" if (root / path).is_dir() else path.with_suffix(".py")
            if not (root / path).is_file():
                continue
            add(root / path, path)
            for node in ast.walk(ast.parse((root / path).read_text(encoding="utf8"))):
                if isinstance(node, ast.ImportFrom):
                    module = (name.rsplit(".", 1)[0] + "." if node.level else "") + (node.module or "")
                    fields = [module + a.name for a in node.names] if module.endswith(".") else [module]
                elif isinstance(node, ast.Import):
                    fields = [a.name for a in node.names]
                else:
                    continue
                pending.extend(x for x in fields if x.startswith(("native_nn.", "demo.")))
        for asset in ("slots", "source_stripes", "scan_profile", "wrist_slots"):
            add(root / "demo" / (asset + ".npz"), "demo/" + asset + ".npz")
        for path in sorted((here / "torch").rglob("*.py")):
            add(path, path.relative_to(here))
        add(here / "parity.py", "parity.py")
        add(here / "runner.py", "runner.py")


if __name__ == "__main__":
    import sys

    pack(Path(sys.argv[1]))


def build_vision(out, cache):
    """Pin runtime and wheel bytes. All network I/O happens at build time."""
    import hashlib
    import os
    import shutil
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    dest = out / "vision"
    dest.mkdir(exist_ok=True)
    cache = Path(cache) / "pyodide-0.29.3"
    cache.mkdir(parents=True, exist_ok=True)

    def fetch(line):
        digest, name = line.split()
        local = cache / name
        if not local.exists() or hashlib.sha256(local.read_bytes()).hexdigest() != digest:
            subprocess.run(
                [
                    "curl.exe" if os.name == "nt" else "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--max-time",
                    "150",
                    "https://cdn.jsdelivr.net/pyodide/v0.29.3/full/" + name,
                    "-o",
                    str(local),
                ],
                check=True,
            )
        if hashlib.sha256(local.read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected Pyodide package: " + name)
        shutil.copyfile(local, dest / name)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, (here / "deps.sha256").read_text().splitlines()))
    pack(dest / "mac390-port.zip")
    shutil.copytree(here / "notices", dest / "notices", dirs_exist_ok=True)
    for name in ("bridge.js", "scene.js"):
        shutil.copyfile(here / name, dest / name)
    with (dest / "bridge.js").open("a", encoding="utf8") as worker:
        for extra in (root / "demo/static/layout_constraints.js", here / "fit.js"):
            worker.write("\n;\n" + extra.read_text(encoding="utf8"))
    shutil.copytree(here / "scenes", dest / "scenes", dirs_exist_ok=True)
