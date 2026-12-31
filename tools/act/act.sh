# act.sh <tag> <save> <plan.lua> [env] : 1st person with scripted keys. plan.lua returns { {name, pitch, seconds, keys={..}, act=function, shot=true}, ... }
G=/mnt/c/mgem/morrowind64; W='C:\mgem\morrowind64'; D="$G/Data Files/MWSE/mods/zz_act"
[ "$(tasklist.exe | grep -ci 'morrowind.exe\|mge[a-z]*host64.exe')" = 0 ] || { echo game running; exit 3; }
mkdir -p "$D"; cp "$3" "$D/plan.lua"; cat > "$D/main.lua" <<L
local mine, t0, n, since, home, down = true, nil, 1, nil, nil, {}
local plan = include("zz_act.plan")
event.register("uiActivated", function() if not mine then return end; mine = false; timer.delayOneFrame(function() tes3.loadGame("$2") end, timer.real) end, { filter = "MenuOptions" })
event.register("loaded", function() t0 = os.clock(); home = nil end)
-- MWSE does not read keys while the window is not in front, so MW's own key table keeps what is written here.
local function keys(want)
  local ic = tes3.worldController.inputController
  for k in pairs(want) do down[k] = true end
  for k in pairs(down) do
    local b = tes3.getInputBinding(tes3.keybind[k]); local c = b.code
    if b.device == 0 then
      ic.previousKeyboardState[c + 1] = ic.keyboardState[c + 1]; ic.keyboardState[c + 1] = want[k] and 0x80 or 0
      if not keys_said then keys_said = true; mwse.log("[act] key %s code %d -> %s", k, c, tostring(ic.keyboardState[c + 1])) end
    else mwse.log("[act] %s is not on the keyboard (%d)", k, b.device) end
    if not want[k] and ic.previousKeyboardState[c + 1] == 0 then down[k] = nil end
  end
end
local function gs(a) return string.format("%s/%s/%s", tostring(a.currentAnimGroups[1]), tostring(a.currentAnimGroups[2]), tostring(a.currentAnimGroups[3])) end
local function state(tag)
  local m, pl = tes3.mobilePlayer, tes3.player; local body = pl.sceneNode
  local cam = tes3.worldController.worldCamera.cameraData.camera.worldTransform.translation
  local bw = body.worldTransform
  local function rel(name) local x = body:getObjectByName(name); if not x then return "nil" end; local v = bw.rotation:transpose() * (x.worldTransform.translation - cam); return string.format("(%.0f %.0f %.0f)", v.x, v.y, v.z) end
  local a, b = tes3.player1stPerson.attachments.animation, pl.attachments.animation
  mwse.log("[act] %-10s pelvis %s head %s Rfoot %s | arms %s t=%.2f body %s t=%.2f/%.2f/%.2f | root (%.0f %.0f) idle=%s/%s z-water=%.0f | feet-from-player %s | swim=%s fwd=%s sneak=%s jump=%s run=%s 3rd=%s animMove=%s", tag, rel("Bip01 Pelvis"), rel("Bip01 Head"), rel("Bip01 R Foot"),
    gs(a), a.timings[1], gs(b), b.timings[1], b.timings[2], b.timings[3], body:getObjectByName("Bip01").translation.x, body:getObjectByName("Bip01").translation.y, tostring(m.animationController.animGroupIdle), tostring(m.animationController.animGroupIdle2), pl.position.z - (pl.cell.waterLevel or 0), (function() local f = body:getObjectByName("Bip01 R Foot").worldTransform.translation - pl.position; local v = bw.rotation:transpose() * f; return string.format("(%.1f %.1f)", v.x, v.y) end)(), tostring(m.isSwimming), tostring(m.isMovingForward), tostring(m.isSneaking), tostring(m.isJumping), tostring(m.isRunning), tostring(tes3.is3rdPerson()), tostring(m.animationController.animGroupMovement))
end
local mid, lastT
event.register("simulate", function()
  if not t0 then return end
  if not home then home = tes3.player.orientation.z
    if not tes3.mobilePlayer.isGodModeActive then tes3.runLegacyScript({ command = "ToggleGodMode" }) end
    if not tes3.player.cell.isInterior then tes3.findGlobal("GameHour").value = 13; tes3.worldController.weatherController:switchImmediate(tes3.weather.clear); tes3.worldController.weatherController:updateVisuals() end
    if plan.third then tes3.force3rdPerson() elseif tes3.is3rdPerson() then tes3.force1stPerson() end
    if plan.start then plan.start() end end
  local p = plan[n]; if not p then return end
  if not p.free then tes3.player.orientation = tes3vector3.new(0, 0, home) end
  local r = tes3matrix33.new(); r:toRotationX(math.rad(p[2])); tes3.mobilePlayer.animationController.verticalRotation = r
  if os.clock() - t0 < 4 or tes3.menuMode() then return end
  if not since then since = os.clock(); mid = false; lastT = 0; if p.act then p.act() end end
  keys(p.keys or {})
  local t = os.clock() - since
  if t - lastT > (plan.every or 0.35) then lastT = t; state(p[1]) end
  if t > p[3] then
    state(p[1] .. "*")
    if p.shot ~= false then os.remove("hdrdump\\\\act_$1_" .. p[1] .. ".png"); pcall(mge.saveScreenshot, { path = "hdrdump\\\\act_$1_" .. p[1] .. ".png", captureWithUI = false }) end
    n = n + 1; since = nil
    if n > #plan then keys({}); timer.start({ type = timer.real, duration = 1.5, callback = function() mwse.log("[act] DONE") end }) end
  end
end)
L
: > $G/MWSE.log
id=$(powershell.exe -Command "\$env:MGE_AUTODISMISS='1'; \$env:MGE_NOAI='1'; $4 (Start-Process -PassThru -WindowStyle Minimized -FilePath '$W\\Morrowind.exe' -WorkingDirectory '$W').Id" | tr -d '\r'); t=$(date +%s)
while [ $(( $(date +%s) - t )) -lt ${CAP:-70} ]; do sleep 0.7; grep -aq 'act\] DONE\|has crashed' $G/MWSE.log && break; done
powershell.exe -Command "\$h=(Get-CimInstance Win32_Process -Filter 'ParentProcessId=$id').ProcessId; Stop-Process -Id (@($id)+@(\$h | Where-Object {\$_})) -Force -ErrorAction SilentlyContinue"
rm -f "$D/main.lua" "$D/plan.lua"; rmdir "$D"; grep -a 'act\]\|has crashed\|zz_act\|FPBodyPose.*:' $G/MWSE.log | cut -c1-330; echo took $(( $(date +%s) - t ))
