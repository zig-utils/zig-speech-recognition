set -eu
d="$PWD/review/fix3"
function check_local_step() {
 local name=$1
 shift
 for attempt in {1..10}; do
   date -u
   echo "Checking $name ($attempt)"
   if "$@" >"$d/$name.log" 2>&1; then
      grep -E 'Build Summary|^test success' "$d/$name.log" || :
      return 0
   fi
   if ! grep -q 'signal KILL' "$d/$name.log"; then
      head -16 "$d/$name.log" |cut -c1-150
      return 1
   fi
   sleep 75
 done
 return 1
}
check_local_step currentdefault zig build test -j1 --summary all
check_local_step currentmetal zig build test -j1 -Dmetal=true -Daccelerate=true -Dtest-filter="Apple backend parity" --summary all
check_local_step currentsafe zig build test -j1 -Doptimize=safe --summary all
check_local_step currentfuzz zig build fuzz -j1 -Dfuzz-iterations=20000 --summary all
