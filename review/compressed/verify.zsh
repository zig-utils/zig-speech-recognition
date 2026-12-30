set -eu
function verify_step() {
 local log="$1"
 shift
 local n=1
 while true; do
    if "$@" >"$log" 2>&1; then
        echo "$* OK"
        tail -5 "$log" |cut -c1-160
        return 0
    fi
    if (( n >= 4 )) || ! grep -q 'signal KILL' "$log"; then
        echo "$* failed"
        head -24 "$log" |cut -c1-180
        return 1
    fi
    echo "Retrying $* after the local OS killed a compiler process"
    n=$((n+1))
    sleep 4
 done
}
