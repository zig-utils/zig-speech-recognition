"""Regenerate the embedded Unicode evaluation tables using Python's UCD."""
from pathlib import Path
from struct import pack
import unicodedata as u

if u.unidata_version != "17.0.0":
    raise SystemExit("Use a Python build with Unicode 17.0.0")

# A sorted scalar index, its variable-length NFD casefold pool, then
# composition pairs. Hangul uses the algorithmic mapping in Zig.
rows = bytearray()
pool = bytearray()
pairs = []
for cp in range(0x110000):
    if 0xAC00 <= cp <= 0xD7A3:
        continue
    ch = chr(cp)
    fold = u.normalize("NFD", u.normalize("NFD", ch).casefold())
    ccc = u.combining(ch)
    if ch != fold or ccc:
        rows.extend(pack("<IHBB", cp, len(pool) // 4, len(fold), ccc))
        for part in fold:
            pool.extend(pack("<I", ord(part)))
    decomp = u.decomposition(ch).split()
    if len(decomp) == 2 and not decomp[0].startswith("<"):
        left, right = [int(x, 16) for x in decomp]
        if u.normalize("NFC", chr(left) + chr(right)) == ch:
            pairs.append((left, right, cp))
data = pack("<II", len(rows), len(pool)) + rows + pool
data += b"".join(pack("<III", *pair) for pair in sorted(pairs))
(Path(__file__).resolve().parents[1] / "src" / "unicode.dat").write_bytes(data)

# The caption renderer looks up each run of equal display widths.
widths = bytearray()
last = None
for cp in range(0x110000):
    ch = chr(cp)
    category = u.category(ch)
    if category in ("Mn", "Me", "Mc", "Cf", "Cc") or 0x1F3FB <= cp <= 0x1F3FF:
        width = 0
    elif category != "Cn" and u.east_asian_width(ch) in ("W", "F"):
        width = 2
    else:
        width = 1
    if width != last:
        widths.extend(pack("<IB", cp, width))
        last = width
(Path(__file__).resolve().parents[1] / "src" / "display.dat").write_bytes(widths)
