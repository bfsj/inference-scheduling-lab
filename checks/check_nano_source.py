"""Verify the executable Python syntax of the installed nano-vLLM against the pinned Git tree."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess


PIN = "bb823b3e06983d71485a8e1f23715ebd87d98ef8"


def check(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args])

    head = git("rev-parse", "HEAD").decode().strip()
    if head != PIN:
        raise ValueError(f"expected {PIN}, got {head}")
    tracked = {name for name in git("ls-tree", "-r", "--name-only", PIN, "nanovllm").decode().splitlines()
               if name.endswith(".py")}
    present = {p.relative_to(root).as_posix() for p in (root / "nanovllm").rglob("*.py")}
    if present != tracked:
        raise ValueError(f"Python files changed: {present ^ tracked}")
    result = dict(commit=head, python_files=len(tracked), source_sha256={}, different_bytes_same_ast=[])
    for name in sorted(tracked):
        original = git("show", f"{PIN}:{name}")
        used = (root / name).read_bytes()
        result["source_sha256"][name] = hashlib.sha256(used).hexdigest()
        if original != used:
            if ast.dump(ast.parse(used)) != ast.dump(ast.parse(original)):
                raise ValueError(f"executable syntax differs in {name}")
            result["different_bytes_same_ast"].append(name)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nano_root", type=Path)
    print(json.dumps(check(parser.parse_args().nano_root.resolve()), indent=2))
