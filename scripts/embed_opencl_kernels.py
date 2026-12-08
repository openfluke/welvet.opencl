#!/usr/bin/env python3
"""Generate embedded_opencl.hpp with MSVC-safe string chunks."""
from __future__ import annotations

import sys
from pathlib import Path

CHUNK = 12_000
DELIM = "welvetcl"


def chunk_source(text: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    size = 0
    for line in text.splitlines(keepends=True):
        if size and size + len(line) > CHUNK:
            parts.append("".join(buf))
            buf = [line]
            size = len(line)
        else:
            buf.append(line)
            size += len(line)
    if buf:
        parts.append("".join(buf))
    return parts


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: embed_opencl_kernels.py <source.cl> <output.hpp>", file=sys.stderr)
        return 2
    source = Path(sys.argv[1]).read_text(encoding="utf-8")
    out = Path(sys.argv[2])
    parts = chunk_source(source)
    lines = [
        "#pragma once",
        "#include <string>",
        "",
        "inline const std::string& embedded_opencl_source() {",
        "  static const std::string source = []() {",
        "    std::string s;",
    ]
    for part in parts:
        lines.append(f'    s += R"{DELIM}({part}){DELIM}";')
    lines.extend(
        [
            "    return s;",
            "  }();",
            "  return source;",
            "}",
            "",
        ]
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())