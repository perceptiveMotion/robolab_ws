"""Inspect the structure and values of arbitrary trusted pickle objects.

Usage (paths are relative to the caller's working directory):

    python data/scripts/main_print_pkl_info.py /path/to/data.pkl
    python data/scripts/main_print_pkl_info.py /path/to/directory
    python data/scripts/main_print_pkl_info.py data.pkl --max-depth 6 --max-items 20
    python data/scripts/main_print_pkl_info.py data.pkl --preview 10

An explicit file may have any extension. Directories are scanned recursively for
.pkl and .pickle files in relative-path order. No dataset schema is assumed.
Containers and object attributes (including slots, but not computed properties)
are expanded within the depth/item limits. Repeated references are marked rather
than expanded again. NumPy arrays show shape, dtype, and sample values. A path is
required; there is no motion-specific default directory or field interpretation.
Nothing is written and no viewer is started.

This script itself uses only the standard library. Unpickling third-party objects
still requires their original packages and importable class definitions. Missing
classes are reported, not replaced with fake objects. NumPy 2 pickle namespaces
are mapped to the NumPy 1-compatible namespace, as in the motion dataset loader.
Only load trusted files: unpickling can execute arbitrary code.
"""

import argparse
from collections.abc import Mapping, Sequence, Set
from itertools import islice
from pathlib import Path
import pickle
import reprlib
import sys
from types import MemberDescriptorType


class _NumpyUnpickler(pickle.Unpickler):
    """Keep NumPy pickle compatibility without importing a dataset loader."""

    def find_class(self, module: str, name: str):
        if module == "numpy._core" or module.startswith("numpy._core."):
            module = "numpy.core" + module[len("numpy._core"):]
        return super().find_class(module, name)


def _type_name(value) -> str:
    cls = type(value)
    return cls.__qualname__ if cls.__module__ == "builtins" else f"{cls.__module__}.{cls.__qualname__}"


def _attributes(value) -> dict:
    """Read instance storage, including slots, without enumerating properties."""
    try:
        fields = dict(vars(value))
    except TypeError:
        fields = {}
    for cls in type(value).__mro__:
        for name, descriptor in vars(cls).items():
            if isinstance(descriptor, MemberDescriptorType) and name not in fields:
                try:
                    fields[name] = descriptor.__get__(value, type(value))
                except AttributeError:
                    pass  # An unset slot has no stored value.
    return fields


class ObjectPrinter:
    def __init__(self, max_depth: int, max_items: int, preview: int):
        self.max_depth = max_depth
        self.max_items = max_items
        self.preview = preview
        self.seen: dict[int, str] = {}
        self.repr = reprlib.Repr()
        self.repr.maxstring = 160
        self.repr.maxother = 160
        self.repr.maxlevel = 2

    def show(self, value, label: str = "root", depth: int = 0, path: str = "root") -> None:
        prefix = "  " * depth + label + ": "
        type_name = _type_name(value)
        numpy = sys.modules.get("numpy")
        is_array = numpy is not None and isinstance(value, numpy.ndarray)
        is_container = isinstance(value, (Mapping, Sequence, Set)) and not isinstance(
            value, (str, bytes, bytearray, memoryview)
        )
        fields = {} if is_array or is_container else _attributes(value)
        expandable = is_array or is_container or bool(fields)
        if expandable:
            previous = self.seen.get(id(value))
            if previous is not None:
                print(f"{prefix}{type_name}, reference -> {previous}")
                return
            self.seen[id(value)] = path

        if is_array:
            print(f"{prefix}{type_name}, shape={value.shape}, dtype={value.dtype}, size={value.size}")
            if not value.dtype.hasobject:
                if depth >= self.max_depth:
                    print("  " * (depth + 1) + "... (max depth reached)")
                    return
                sample = numpy.array2string(
                    value.flat[:self.preview], precision=6,
                    threshold=self.preview, max_line_width=100,
                )
                print("  " * (depth + 1) + f"sample={sample}")
                return
            # Object arrays can contain containers and even references to themselves.
            children = ((f"flat[{i}]", item) for i, item in enumerate(value.flat))
            count = value.size
        elif isinstance(value, Mapping):
            print(f"{prefix}{type_name}, len={len(value)}")
            children = ((f"[{self.repr.repr(key)}]", item) for key, item in value.items())
            count = len(value)
        elif is_container:
            print(f"{prefix}{type_name}, len={len(value)}")
            children = ((f"[{i}]", item) for i, item in enumerate(value))
            count = len(value)
        elif fields:
            print(f"{prefix}{type_name}, attributes={len(fields)}")
            children = ((f".{name}", item) for name, item in fields.items())
            count = len(fields)
        else:
            size = f", len={len(value)}" if isinstance(value, (str, bytes, bytearray, memoryview)) else ""
            print(f"{prefix}{type_name}{size}, value={self.repr.repr(value)}")
            return

        if count == 0:
            return
        if depth >= self.max_depth:
            print("  " * (depth + 1) + "... (max depth reached)")
            return
        for child_label, item in islice(children, self.max_items):
            self.show(item, child_label, depth + 1, path + child_label)
        if count > self.max_items:
            print("  " * (depth + 1) + f"... ({count - self.max_items} more items)")


def print_file_info(path: Path, *, max_depth: int, max_items: int, preview: int) -> None:
    print(f"\n=== {path} ===", flush=True)
    print(f"File size: {path.stat().st_size:,} bytes")
    with path.open("rb") as stream:
        data = _NumpyUnpickler(stream).load()
    ObjectPrinter(max_depth, max_items, preview).show(data)


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def _positive_int(value: str) -> int:
    number = _nonnegative_int(value)
    if number == 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect arbitrary pickle objects, nested containers, arrays, and instance attributes.",
        epilog=(
            "Only load trusted pickle files: unpickling can execute arbitrary code. "
            "Third-party objects require their original packages and class definitions."
        ),
    )
    parser.add_argument("path", type=Path, help="Pickle file or directory (recursive .pkl/.pickle scan)")
    parser.add_argument("--max-depth", type=_nonnegative_int, default=4,
                        help="Maximum child depth; 0 shows only the root summary (default: 4)")
    parser.add_argument("--max-items", type=_positive_int, default=10,
                        help="Maximum children shown per container/object (default: 10)")
    parser.add_argument("--preview", type=_positive_int, default=6,
                        help="Maximum sample elements shown per numeric array (default: 6)")
    args = parser.parse_args(argv)
    selected = args.path.expanduser().resolve()
    if selected.is_file():
        files = [selected]
    elif selected.is_dir():
        files = sorted(
            (path for path in selected.rglob("*") if path.is_file() and path.suffix.lower() in {".pkl", ".pickle"}),
            key=lambda path: path.relative_to(selected).as_posix(),
        )
        if not files:
            parser.error(f"{selected}: no .pkl or .pickle files found")
    else:
        parser.error(f"{selected}: file or directory does not exist")
    print("Warning: only load trusted pickle files; pickle can execute arbitrary code.", flush=True)
    failed = 0
    for path in files:
        try:
            print_file_info(path, max_depth=args.max_depth, max_items=args.max_items, preview=args.preview)
        except Exception as exc:
            print(f"Error reading {path}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            failed += 1
    print(f"\nFiles: {len(files)}, succeeded: {len(files) - failed}, failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
