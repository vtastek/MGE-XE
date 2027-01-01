# pose.sh <tag> <save> <poses.lua> [powershell env] : stand at poses round the save's own spot and take a picture of each, minimised.
# poses.lua returns { freeze=false, {name, fwd, side, up, yaw(deg), pitch(deg), hold(s), mw=true, dump=true}, ... }  (offsets from the save, along its view)
# An act (a function in a pose) runs first; a position it returns is the new spot, e.g. after tes3.positionCell.
# Pictures: hdrdump\pose_<tag>_<name>.png, and with mw=true also ..._mw.png (Morrowind's own frame). SETTLE = seconds after the load.
G=/mnt/c/mgem/morrowind64; W='C:\mgem\morrowind64'; D="$G/Data Files/MWSE/mods/zz_pose"
[ "$(tasklist.exe | grep -ci 'morrowind.exe\|mge[a-z]*host64.exe\|qrenderdoc')" = 0 ] || { echo game running; exit 3; }
rm -f $G/hdrdump/pose_$1_*.png; mkdir -p "$D"; cp "$3" "$D/plan.lua"; cat > "$D/main.lua" <<L
local mine, plan = true, include("zz_pose.plan")
event.register("uiActivated", function() if not mine then return end; mine = false; timer.delayOneFrame(function() tes3.loadGame("$2") end, timer.real) end, { filter = "MenuOptions" })
local home, face, pitch, cur
local function wait(s, f) timer.start({ type = timer.real, duration = s, callback = f }) end
event.register("simulate", function()
  if not cur then return end
  local yaw = face + math.rad(cur[5] or 0)
  local fwd = tes3vector3.new(math.sin(face), math.cos(face), 0); local side = tes3vector3.new(math.cos(face), -math.sin(face), 0)
  tes3.player.position = home + fwd * (cur[2] or 0) + side * (cur[3] or 0) + tes3vector3.new(0, 0, cur[4] or 0)
  tes3.player.orientation = tes3vector3.new(0, 0, yaw)
  local r = tes3matrix33.new(); r:toRotationX(math.rad(cur[6] or 0)); tes3.mobilePlayer.animationController.verticalRotation = pitch * r
  tes3.mobilePlayer.velocity = tes3vector3.new(0, 0, 0)
end)
local function shot(n) local p = "hdrdump\\\\pose_$1_" .. n .. ".png"; os.remove(p); local ok, e = pcall(mge.saveScreenshot, { path = p, captureWithUI = false }); mwse.log("[pose] shot %s %s %s pos=%s", n, tostring(ok), tostring(e or ""), tostring(tes3.player.position)) end
local function seam() local t = io.open("mge_seam_toggle", "w"); t:write("1"); t:close() end
local function step(i)
  local p = plan[i]; if not p then mwse.log("[pose] DONE"); return end
  if p.act then home = p.act() or home end; cur = p
  wait(p[7] or 1.5, function()
    shot(p[1])
    wait(0.5, function()
      if not p.mw then return step(i + 1) end
      seam(); wait(3, function() shot(p[1] .. "_mw"); wait(0.7, function() seam(); wait(4, function() step(i + 1) end) end) end)
    end)
  end)
end
event.register("loaded", function()
  wait(${SETTLE:-8}, function()
    home, face = tes3.player.position:copy(), tes3.player.orientation.z; pitch = tes3.mobilePlayer.animationController.verticalRotation:copy()
    local wc = tes3.worldController; mwse.log("[pose] home %s face %.3f cell %s hour %.2f weather %s", tostring(home), face, tes3.player.cell.id, wc.hour.value, tostring(wc.weatherController.currentWeather and wc.weatherController.currentWeather.index))
    wc.timescale.value = 0; if plan.freeze then wc.simulationTimeScalar = 1e-5 end
    if plan.start then plan.start() end; step(1)
  end)
end, { doOnce = true })
L
: > $G/MWSE.log
id=$(powershell.exe -Command "${KN:+\$env:MGE_HOST_KNOBS='$KN';} \$env:MGE_AUTODISMISS='1'; \$env:MGE_NOAI='1'; $4 (Start-Process -PassThru -WindowStyle Minimized -FilePath '$W\\Morrowind.exe' -WorkingDirectory '$W').Id" | tr -d '\r'); t=$(date +%s)
while [ $(( $(date +%s) - t )) -lt ${CAP:-100} ]; do sleep 0.7; grep -aq 'pose\] DONE\|has crashed\|Lua error' $G/MWSE.log && break; done; sleep 1
powershell.exe -Command "\$h=(Get-CimInstance Win32_Process -Filter 'ParentProcessId=$id').ProcessId; Stop-Process -Id (@($id)+@(\$h | Where-Object {\$_})) -Force -ErrorAction SilentlyContinue"
rm -f "$D/main.lua" "$D/plan.lua"; rmdir "$D"; cp $G/mgexes/mgexesHost64.log /tmp/mge-sweep/pose_$1_host.log; cp $G/mgexes/mgexes.log /tmp/mge-sweep/pose_$1_client.log
grep -a 'pose\]\|has crashed\|Lua error\|zz_pose' $G/MWSE.log | cut -c1-330; echo took $(( $(date +%s) - t )); echo FIN
