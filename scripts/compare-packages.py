"""Compare package payloads and modes across release stages."""
import argparse
import hashlib
import json
import tarfile


def inventory(archive):
    entries = {}
    with tarfile.open(archive, "r:gz") as package:
        for entry in package:
            if not (entry.isfile() or entry.isdir()) or entry.name in entries:
                raise ValueError(f"Unexpected or duplicate archive entry {entry.name}")
            digest = None
            if entry.isfile():
                with package.extractfile(entry) as stream:
                    digest = hashlib.file_digest(stream, "sha256").digest()
            entries[entry.name] = (entry.mode, digest, entry.size)
    if entries.get("package/package.json", (0, None))[1] is None:
        raise ValueError("Missing package manifest")
    return entries


def compare(expected, actual):
    for path in sorted(expected.keys() | actual.keys()):
        old_mode, before, old_size = expected.get(path, (None,) * 3)
        new_mode, after, new_size = actual.get(path, (None,) * 3)
        info = dict(path=path, old_mode=old_mode, new_mode=new_mode,
                    old_size=old_size, new_size=new_size,
                    old_sha256=before.hex() if before else None,
                    new_sha256=after.hex() if after else None)
        if old_mode is None:
            yield dict(info, kind="added", message=f"Added {path}")
        elif new_mode is None:
            yield dict(info, kind="removed", message=f"Removed {path}")
        else:
            if (before is None) != (after is None):
                yield dict(info, kind="type", message=f"Changed entry type {path}")
            elif before != after:
                delta = new_size - old_size
                yield dict(info, kind="content", delta=delta,
                           message=f"Changed content {path} ({delta:+d} bytes)")
            if old_mode != new_mode:
                yield dict(info, kind="mode", message=f"Changed mode {old_mode:04o} -> {new_mode:04o} {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staged")
    parser.add_argument("candidate")
    parser.add_argument("--json", action="store_true", help="write machine-readable differences")
    args = parser.parse_args()
    data = []
    for role in ("staged", "candidate"):
        archive = getattr(args, role)
        try:
            data.append(inventory(archive))
        except (ValueError, OSError, EOFError, tarfile.TarError) as exc:
            message = f"Cannot compare {role} archive {archive} ({exc})"
            if args.json:
                print(json.dumps(dict(error=message, role=role)))
                return 2
            parser.error(message)
    changes = list(compare(*data))
    if args.json:
        print(json.dumps(dict(entries=len(data[0]), changes=changes)))
    elif changes:
        raise SystemExit("Package changed since smoke tests\n" + "\n".join(c["message"] for c in changes))
    else:
        print(f"Verified {len(data[0])} package entries")
    return int(bool(changes))


if __name__ == "__main__":
    raise SystemExit(main())
