from pathlib import Path
p=Path('README.md')
s=p.read_text()
a=s.index("otherwise `/tmp` on POSIX")
b=s.index("between reads and packets.",a)
p.write_text(s[:a]+"""otherwise `/tmp` on POSIX or `TEMP` on Windows. Linux uses anonymous
files where supported. Windows uses delete-on-close. Other POSIX systems
and filesystems use a private file unlinked before any media is written.
Cooperative cancellation is blocked during creation and unlink. A hard
kill between those calls or repeated unlink failure can leave an empty file.

The decoder closes the handle on success, errors and cancellation. Zig callers
can set `temp_dir` and a byte budget (`storage_limit`) on a pipe or borrowed
reader source. Cancellation flags are checked
"""+s[b:])
