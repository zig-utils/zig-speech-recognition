set -eu
d=review/fix3
sed 's/zig build-exe -j1/zig build-exe -j1 -fstrip/' $d/run.zsh >$d/comparereader.zsh
OPT=debug zsh $d/comparereader.zsh ingress >$d/ingressfinal.log 2>&1
python3 $d/losslessfinal.py >$d/losslessfinal.log
python3 $d/formatsfinal.py >$d/formatsfinal.log
cat $d/losslessfinal.log $d/formatsfinal.log
