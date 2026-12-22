import hashlib
import re
import urllib.request
from pathlib import Path

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def validate_sha256(value: str) -> str:
    digest = value.lower()
    if not _SHA256_PATTERN.fullmatch(digest):
        raise ValueError("Expected a 64-character hexadecimal SHA-256 digest")
    return digest


def sha256_file(path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_verified(
    url: str,
    destination,
    expected_sha256: str,
    expected_size: int | None = None,
) -> Path:
    expected_sha256 = validate_sha256(expected_sha256)
    destination = Path(destination)
    if destination.exists():
        if sha256_file(destination) == expected_sha256:
            return destination
        raise ValueError(f"Existing file failed SHA-256 verification: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    digest = hashlib.sha256()
    size = 0
    try:
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as handle:
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        if expected_size is not None and size != expected_size:
            raise ValueError(
                f"Downloaded size {size} does not match expected size {expected_size}"
            )
        if digest.hexdigest() != expected_sha256:
            raise ValueError(f"Downloaded file failed SHA-256 verification: {url}")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    return destination


def parse_manifest(text: str) -> list[tuple[str, str]]:
    entries = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        digest, separator, name = line.partition("  ")
        if not separator or not name:
            raise ValueError(f"Invalid manifest line {line_number}")
        digest = validate_sha256(digest)
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Manifest paths must be relative and stay inside the root: {name}")
        entries.append((digest, path.as_posix()))
    if not entries:
        raise ValueError("Checksum manifest is empty")
    return entries


def verify_manifest(manifest_path, root=".") -> dict[str, str]:
    manifest_path = Path(manifest_path)
    root = Path(root)
    entries = parse_manifest(manifest_path.read_text(encoding="utf-8"))
    verified = {}
    mismatches = []
    for expected, name in entries:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected:
            mismatches.append(name)
        else:
            verified[name] = actual
    if mismatches:
        raise ValueError(f"SHA-256 mismatch for: {', '.join(mismatches)}")
    return verified


def write_manifest(paths, output_path, root=".") -> Path:
    root = Path(root).resolve()
    output_path = Path(output_path)
    lines = []
    for value in paths:
        path = Path(value).resolve()
        relative = path.relative_to(root).as_posix()
        lines.append(f"{sha256_file(path)}  {relative}")
    if not lines:
        raise ValueError("At least one file is required")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
