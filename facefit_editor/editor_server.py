"""Independent FaceFit Editor MCP, scoped to one task workspace."""
from __future__ import annotations

import argparse
from pathlib import Path

from mcp.server.fastmcp import FastMCP


class Editor:
    """Task-workspace path sandbox and write-once file guard."""

    def __init__(self, workspace: Path):
        self.workspace = workspace.resolve(strict=True)
        if not self.workspace.is_dir():
            raise ValueError("workspace must be a directory")

    def path(self, value: str) -> Path:
        p = Path(value)
        if p.is_absolute():
            raise ValueError("use workspace-relative paths")
        t = (self.workspace / p).resolve()
        if not t.is_relative_to(self.workspace):
            raise ValueError("path outside task workspace")
        return t

    def write_new(self, file: str, content: str) -> dict:
        p = self.path(file)
        if p.exists():
            raise ValueError("use a fresh output file; never overwrite a review")
        if not p.parent.is_dir():
            raise ValueError("create output directory in assigned workspace first")
        with p.open("x", encoding="utf-8") as f:
            f.write(content)
        return {"file": file, "bytes": p.stat().st_size}


def make_server(workspace: Path, models=None, engine_python=None, gnm_source=None):
    import sys

    e = Editor(workspace)
    m = FastMCP("FaceFit Editor")
    from .workflow import register

    register(m, e, models, engine_python or sys.executable, gnm_source)
    from .production import register_production

    register_production(m, e)
    return m


def main():
    p = argparse.ArgumentParser(description="FaceFit Editor MCP — four-stage orthogonal review")
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--models", type=Path)
    p.add_argument("--engine-python", type=Path)
    p.add_argument("--gnm-source", type=Path)
    args = p.parse_args()
    make_server(args.workspace, args.models, args.engine_python, args.gnm_source).run()


if __name__ == "__main__":
    main()
