# go.sh <script.py> [seconds]: replay in qrenderdoc under cdb (a crash leaves a stack in <script>.cdb, no window), until FIN in <script>.log
cd /mnt/e/claude-scratch/frameanim4; b=${1%.py}; rm -f $b.log $b.cdb
timeout ${2:-112} "/mnt/c/Program Files (x86)/Windows Kits/10/Debuggers/x64/cdb.exe" -hd -g -G -c "sxd *; q" 'C:\Program Files\RenderDoc\qrenderdoc.exe' --python "E:\\claude-scratch\\frameanim4\\$1" > $b.cdb 2>&1 < /dev/null
grep -q FIN $b.log && tail -40 $b.log || { cat $b.log; echo NOFIN; tail -5 $b.cdb; }
