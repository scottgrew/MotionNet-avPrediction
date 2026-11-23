"""Fails when a function or method header spans lines although its one-line
form fits in the line limit. Black wraps a header only when the joined form
is longer than the limit, so this accepts exactly black's wrapping and rejects
any other split. The Makefile's check target runs it over the whole tree.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

LINE_LIMIT = 80

Function = ast.FunctionDef | ast.AsyncFunctionDef


def header_lines(lines: list[str], function: Function) -> list[str]:
    """The code lines from the def line to the colon, comments dropped."""
    end = function.body[0].lineno - 1
    header = [lines[function.lineno - 1]]
    for line in lines[function.lineno : end]:
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            header.append(line)
    return header


def joined_length(header: list[str]) -> int:
    """Columns of the header as black would join it: lines stripped and
    joined, no space just inside brackets, the trailing comma dropped (the
    repo sets skip-magic-trailing-comma)."""
    indent = len(header[0]) - len(header[0].lstrip())
    joined = " ".join(line.strip() for line in header)
    joined = re.sub(r"([(\[]) ", r"\1", joined)
    joined = re.sub(r",? ([)\]])", r"\1", joined)
    return indent + len(joined)


def spans_lines(lines: list[str], function: Function) -> bool:
    """Whether the header is wrapped although its one-line form fits."""
    header = header_lines(lines, function)
    return len(header) > 1 and joined_length(header) <= LINE_LIMIT


def spanning_headers(path: Path) -> list[str]:
    """Each offending function in the file as 'path:line name'."""
    source = path.read_text()
    lines = source.splitlines()
    tree = ast.parse(source, filename=str(path))
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if spans_lines(lines, node):
            offenders.append(f"{path}:{node.lineno} {node.name}")
    return offenders


def main() -> None:
    offenders = []
    for argument in sys.argv[1:]:
        offenders.extend(spanning_headers(Path(argument)))
    for offender in offenders:
        print(offender)
    if offenders:
        raise SystemExit(f"{len(offenders)} function headers span lines")


if __name__ == "__main__":
    main()
