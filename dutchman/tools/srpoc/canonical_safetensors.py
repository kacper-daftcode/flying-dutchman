"""Canonical safetensors headers — deterministic file identity for packs.

Charter §12.4 finding #1 (C1, 2026-08-08): a rebuilt K223 shard
reproduced every tensor bit-for-bit yet carried a different file
SHA-256, solely because the safetensors header serialized its JSON keys
in a nondeterministic order (the Rust `save_file` iterates a HashMap).
Parity gates therefore compare per tensor. This tool adds the missing
complement for the toolchain (charter layer 4): a CANONICAL header
form, so a file SHA can serve as a secondary artifact fingerprint for
NEW builds. Nothing rewrites existing artifacts implicitly —
canonicalization is an explicit, opt-in operation.

Canonical form (header only; the data section is never touched):

  1. every JSON object's keys sorted (code-point order, which equals
     bytewise UTF-8 order),
  2. minified separators ("," and ":"), ensure_ascii=False,
  3. trailing-space padding so the data section starts at a multiple
     of 8 (mirrors the reference implementations),
  4. tensor bytes and their data_offsets byte-identical to the input —
     only the header text is reordered.

Fail-closed schema: the tool refuses headers that do not parse into
exactly `__metadata__` (str -> str) plus tensor entries of exactly
{dtype: str, shape: [int...], data_offsets: [int, int]} inside the data
section, and refuses duplicate JSON keys — canonicalizing a header we
do not fully understand cannot guarantee a value-preserving round trip.

Usage:
  python3 canonical_safetensors.py verify FILE...
      exit 0 when every file is canonical, 1 listing each that is not
  python3 canonical_safetensors.py canonicalize --in-place FILE...
  python3 canonical_safetensors.py canonicalize FILE --output DST
      atomic rewrite (temp + rename/link + fsync), prints old/new
      file SHA-256; --output refuses to replace an existing DST
  python3 canonical_safetensors.py selftest
      tempdir proof: two key orders of one content canonicalize to
      identical bytes; idempotent; data preserved; malformed rejected
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile

U64 = struct.Struct("<Q")
HEADER_CAP = 256 << 20
CHUNK = 8 << 20


class Noncanonical(ValueError):
    pass


# ---------------------------------------------------------------------------
# strict parsing

def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise Noncanonical("duplicate JSON keys in the header")
    return dict(pairs)


def read_header(f) -> tuple[bytes, int]:
    """-> (raw header bytes, data section absolute offset)."""
    raw_len = f.read(8)
    if len(raw_len) != 8:
        raise Noncanonical("file shorter than the 8-byte header length")
    header_len = U64.unpack(raw_len)[0]
    if header_len == 0 or header_len > HEADER_CAP:
        raise Noncanonical(f"implausible header length {header_len}")
    header = f.read(header_len)
    if len(header) != header_len:
        raise Noncanonical("truncated header")
    return header, 8 + header_len


def parse_strict(header: bytes, data_bytes: int) -> dict:
    try:
        parsed = json.loads(header.decode("utf-8"),
                            object_pairs_hook=_no_duplicates)
    except Noncanonical:
        raise
    except Exception as error:
        raise Noncanonical(f"header is not valid JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise Noncanonical("header JSON is not an object")
    for key, value in parsed.items():
        if key == "__metadata__":
            if not isinstance(value, dict) or not all(
                    isinstance(k, str) and isinstance(v, str)
                    for k, v in value.items()):
                raise Noncanonical("__metadata__ is not a str->str map")
            continue
        if not isinstance(value, dict) or set(value) != {
                "dtype", "shape", "data_offsets"}:
            raise Noncanonical(
                f"tensor entry {key!r} is not exactly "
                "{dtype, shape, data_offsets}")
        if not isinstance(value["dtype"], str):
            raise Noncanonical(f"tensor {key!r} dtype is not a string")
        shape = value["shape"]
        if not isinstance(shape, list) or not all(
                isinstance(x, int) and not isinstance(x, bool) and x >= 0
                for x in shape):
            raise Noncanonical(f"tensor {key!r} shape is not [int...]")
        offsets = value["data_offsets"]
        if (not isinstance(offsets, list) or len(offsets) != 2
                or not all(isinstance(x, int) and not isinstance(x, bool)
                           for x in offsets)):
            raise Noncanonical(f"tensor {key!r} data_offsets malformed")
        begin, end = offsets
        if not (0 <= begin <= end <= data_bytes):
            raise Noncanonical(
                f"tensor {key!r} data_offsets {offsets} exceed the "
                f"{data_bytes}-byte data section")
    return parsed


def canonical_header(parsed: dict) -> bytes:
    text = json.dumps(parsed, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")
    padding = (-(8 + len(text))) % 8
    return text + b" " * padding


# ---------------------------------------------------------------------------
# operations

def load_for_rewrite(path: str):
    """-> (old header bytes, canonical header bytes, data offset, size)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        header, data_offset = read_header(f)
    parsed = parse_strict(header, size - data_offset)
    return header, canonical_header(parsed), data_offset, size


def is_canonical(path: str) -> bool:
    header, canonical, _, _ = load_for_rewrite(path)
    return header == canonical


def _fsync_directory(path: str) -> None:
    fd = os.open(os.path.dirname(os.path.abspath(path)) or ".",
                 os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def canonicalize(source: str, destination: str, in_place: bool):
    """-> (old sha256, new sha256, changed). Atomic, data bytes intact."""
    header, canonical, data_offset, size = load_for_rewrite(source)
    old_digest = hashlib.sha256()
    new_digest = hashlib.sha256()
    old_digest.update(U64.pack(len(header)) + header)
    new_digest.update(U64.pack(len(canonical)) + canonical)

    directory = os.path.dirname(os.path.abspath(destination)) or "."
    fd, temp_path = tempfile.mkstemp(prefix=".canonical-", dir=directory)
    try:
        with os.fdopen(fd, "wb") as out, open(source, "rb") as f:
            out.write(U64.pack(len(canonical)))
            out.write(canonical)
            f.seek(data_offset)
            remaining = size - data_offset
            while remaining:
                block = f.read(min(CHUNK, remaining))
                if not block:
                    raise Noncanonical("data section shrank mid-copy")
                old_digest.update(block)
                new_digest.update(block)
                out.write(block)
                remaining -= len(block)
            out.flush()
            os.fsync(out.fileno())
        if in_place:
            os.replace(temp_path, destination)
        else:
            os.link(temp_path, destination)  # no-clobber, atomic
            os.unlink(temp_path)
        temp_path = None
        _fsync_directory(destination)
    finally:
        if temp_path is not None and os.path.exists(temp_path):
            os.unlink(temp_path)
    return (old_digest.hexdigest(), new_digest.hexdigest(),
            header != canonical)


# ---------------------------------------------------------------------------
# selftest

def _write_safetensors(path: str, header_obj_json: str, data: bytes):
    body = header_obj_json.encode("utf-8")
    with open(path, "wb") as f:
        f.write(U64.pack(len(body)) + body + data)


def _expect_reject(operation, label: str):
    try:
        operation()
    except Noncanonical:
        print(f"  reject {label}: OK")
        return
    raise AssertionError(f"{label}: was not rejected")


def selftest() -> int:
    data = bytes(range(16))
    header_a = ('{"__metadata__":{"z":"1","a":"2"},'
                '"b.weight":{"dtype":"F32","shape":[2],'
                '"data_offsets":[8,16]},'
                '"a.weight":{"dtype":"F16","shape":[4],'
                '"data_offsets":[0,8]}}')
    header_b = ('{"a.weight":{"dtype":"F16","shape":[4],'
                '"data_offsets":[0,8]},'
                '"__metadata__":{"a":"2","z":"1"},'
                '"b.weight":{"dtype":"F32","shape":[2],'
                '"data_offsets":[8,16]}}')
    with tempfile.TemporaryDirectory(prefix="canonical-st-") as root:
        one = os.path.join(root, "one.safetensors")
        two = os.path.join(root, "two.safetensors")
        _write_safetensors(one, header_a, data)
        _write_safetensors(two, header_b, data)
        assert not is_canonical(one) and not is_canonical(two)

        out_one = os.path.join(root, "one.canonical")
        out_two = os.path.join(root, "two.canonical")
        _, sha_one, changed_one = canonicalize(one, out_one, in_place=False)
        _, sha_two, changed_two = canonicalize(two, out_two, in_place=False)
        assert changed_one and changed_two
        assert sha_one == sha_two, "two key orders must converge"
        assert is_canonical(out_one) and is_canonical(out_two)
        with open(out_one, "rb") as f:
            blob_one = f.read()
        with open(out_two, "rb") as f:
            assert blob_one == f.read(), "canonical bytes must be identical"
        print(f"  converged sha256: {sha_one}")

        old_sha, again_sha, changed = canonicalize(
            out_one, os.path.join(root, "one.idem"), in_place=False)
        assert not changed and old_sha == again_sha == sha_one
        print("  idempotent: OK")

        with open(out_one, "rb") as f:
            header, data_offset = read_header(f)
            parsed = parse_strict(header, 16)
            f.seek(data_offset)
            preserved = f.read()
        assert preserved == data
        assert parsed["__metadata__"] == {"a": "2", "z": "1"}
        assert (8 + len(header)) % 8 == 0, "data section must be 8-aligned"
        print("  data + metadata preserved, alignment: OK")

        in_place = os.path.join(root, "inplace.safetensors")
        _write_safetensors(in_place, header_a, data)
        _, sha_inplace, changed = canonicalize(in_place, in_place,
                                               in_place=True)
        assert changed and sha_inplace == sha_one and is_canonical(in_place)
        print("  in-place rewrite: OK")

        try:
            canonicalize(one, out_one, in_place=False)
            raise AssertionError("--output overwrote an existing file")
        except FileExistsError:
            print("  no-clobber --output: OK")

        bad = os.path.join(root, "bad.safetensors")
        _write_safetensors(bad, '{"t":{"dtype":"F32","shape":[2],'
                                '"data_offsets":[0,8],"extra":1}}',
                           data[:8])
        _expect_reject(lambda: is_canonical(bad), "extra tensor key")
        _write_safetensors(bad, '{"t":{"dtype":"F32","shape":[2],'
                                '"data_offsets":[0,999]}}', data[:8])
        _expect_reject(lambda: is_canonical(bad), "offsets out of range")
        _write_safetensors(bad, '{"t":{"dtype":"F32","shape":[2],'
                                '"data_offsets":[0,8]},"t":{"dtype":"F32",'
                                '"shape":[2],"data_offsets":[0,8]}}',
                           data[:8])
        _expect_reject(lambda: is_canonical(bad), "duplicate keys")
        _write_safetensors(bad, '{"t":not-json}', data[:8])
        _expect_reject(lambda: is_canonical(bad), "invalid JSON")
        with open(bad, "wb") as f:
            f.write(b"\x01\x02\x03")
        _expect_reject(lambda: is_canonical(bad), "truncated file")
    print("selftest: PASS")
    return 0


# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="canonical safetensors headers (charter layer 4)")
    sub = parser.add_subparsers(dest="command", required=True)
    p_verify = sub.add_parser("verify")
    p_verify.add_argument("files", nargs="+")
    p_canon = sub.add_parser("canonicalize")
    p_canon.add_argument("files", nargs="+")
    p_canon.add_argument("--in-place", action="store_true")
    p_canon.add_argument("--output", default=None)
    sub.add_parser("selftest")
    args = parser.parse_args()

    if args.command == "selftest":
        return selftest()

    if args.command == "verify":
        bad = 0
        for path in args.files:
            try:
                ok = is_canonical(path)
            except Noncanonical as error:
                print(f"{path}: MALFORMED — {error}")
                bad += 1
                continue
            print(f"{path}: {'canonical' if ok else 'NOT canonical'}")
            bad += 0 if ok else 1
        return 1 if bad else 0

    if args.output is not None:
        if args.in_place or len(args.files) != 1:
            parser.error("--output takes exactly one input, no --in-place")
    elif not args.in_place:
        parser.error("canonicalize needs --in-place or --output DST")
    for path in args.files:
        destination = args.output if args.output else path
        old_sha, new_sha, changed = canonicalize(
            path, destination, in_place=args.in_place)
        status = "rewritten" if changed else "already canonical"
        print(f"{path}: {status}\n  old sha256 {old_sha}\n"
              f"  new sha256 {new_sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
