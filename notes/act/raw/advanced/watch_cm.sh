#!/bin/bash
# watch.sh N2 N1X N3: exit at the next milestone or fault after these line numbers of the three chain logs
cd /home/eric/VSCode/Physical-AI/Final_Project/physical-ai26-course-project
C=(chain_cm_v2 chain_cm_v1x chain_cm_v3); N=("$@")
PAT='exit=|^.{19} end |finished|stop$|stop |failed|try [2-9]|Traceback|Error'
out() { echo "EVENT $(date '+%F %T'): $1"; sleep 5; next=; for i in 0 1 2; do f=/c/pai/adv/${C[i]}.log; echo "-- ${C[i]}"; tail -n +$((N[i]+1)) $f; next="$next $(wc -l < $f)"; done; echo "next: watch.sh$next"; exit 0; }
bad=0
while true; do
  dead=
  for i in 0 1 2; do
    f=/c/pai/adv/${C[i]}.log
    tail -n +$((N[i]+1)) $f | grep -qaE "$PAT" && out "${C[i]} log"
    grep -q "${C[i]} finished" $f || pgrep -f "^/bin/bash /c/pai/adv/${C[i]}.sh" >/dev/null || dead="$dead ${C[i]}"
  done
  if [ -n "$dead" ]; then bad=$((bad+1)); [ $bad -ge 2 ] && out "chain process gone:$dead"; else bad=0; fi
  age=$(( $(date +%s) - $(stat -c %Y outputs/train_act_cm_*.log /c/pai/adv/*.log 2>/dev/null | sort -n | tail -1) ))
  [ $age -gt 900 ] && out "no log written for ${age}s"
  sleep 20
done
