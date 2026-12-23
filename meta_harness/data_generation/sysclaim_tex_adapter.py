"""Local pdfLaTeX adapter for the extractor's Tectonic-shaped command interface.

Uses a local pdflatex executable, disables shell escape, and runs twice to resolve
references. No relay, model endpoint, or external compilation service is used.
"""
from __future__ import annotations
import argparse
import shutil
import subprocess
from pathlib import Path


def create_local_tex_adapter(directory: str | Path) -> str:
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "sysclaim-local-tex"
    source = Path(__file__).read_text(encoding="utf-8")
    target.write_text("#!/usr/bin/env python3\n" + source, encoding="utf-8")
    target.chmod(0o755)
    return str(target)


def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-X",dest="command",choices=["compile"])
    parser.add_argument("--keep-logs",action="store_true")
    parser.add_argument("--keep-intermediates",action="store_true")
    parser.add_argument("--outdir",required=True)
    parser.add_argument("input")
    args=parser.parse_args(argv)
    engine=shutil.which("pdflatex")
    if engine is None:
        parser.error("pdflatex is unavailable; install a local TeX distribution or explicitly select Tectonic")
    output=Path(args.outdir).resolve();output.mkdir(parents=True,exist_ok=True)
    command=[engine,"-no-shell-escape","-interaction=nonstopmode","-halt-on-error",
             "-file-line-error","-output-directory="+str(output),str(Path(args.input).resolve())]
    for _ in range(2):
        code=subprocess.run(command,check=False).returncode
        if code:return code
    return 0


if __name__=="__main__":
    raise SystemExit(main())
