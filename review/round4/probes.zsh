d=review/round4
for name in "$@"; do
 for try in 1 2 3; do
  zsh $d/run.zsh $name >$d/$name.log 2>&1 && break
  if [[ -s $d/$name.log ]]; then head -5 $d/$name.log |cut -c1-120; break; fi
 done
 echo $name
 tail -2 $d/$name.log|cut -c1-135
done
