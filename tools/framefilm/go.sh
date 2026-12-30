# go.sh <script.py>: run in qrenderdoc minimised, wait for FIN in <script>.log
cd /mnt/e/claude-scratch/frameanim3; b=${1%.py}; rm -f $b.log
powershell.exe -c "Start-Process -WindowStyle Minimized 'C:\Program Files\RenderDoc\qrenderdoc.exe' -ArgumentList '--python','E:\claude-scratch\frameanim3\\$1'"
timeout ${2:-112} bash -c "until grep -q FIN $b.log 2>/dev/null; do sleep 0.5; done"; cat $b.log
