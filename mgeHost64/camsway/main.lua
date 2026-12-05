-- MGE XE — CAMERA SWAY fixture (test fixture, NOT a gameplay mod).
--
-- WHY THIS EXISTS. The effects save's orb: the user measured ~20 fps with the camera still and
-- ~11 fps while moving/rotating the camera at it (2026-12-04). Something the camera's motion feeds
-- costs per frame. The minimized harness cannot move the camera, so this does: a smooth yaw sway of
-- +-8 degrees around the loaded view (the orb stays on screen), period 2 s, updated every frame.
-- A still run vs a swaying run, every heartbeat counter compared, names the spam.
--
-- ⚠⚠ INERT UNLESS THE MARKER FILE EXISTS (same contract as velchurn). Without `ACTIVE` beside this
-- file it registers nothing. The harness script creates the marker and deletes it on exit.
local markerPath = "Data Files/MWSE/mods/mgexe/camsway/ACTIVE"
local marker = io.open(markerPath, "r")
if not marker then return end
marker:close()

mwse.log("[camsway] ARMED — marker present; the camera WILL sway")

local baseYaw = nil
local t = 0.0

local function onSimulate(e)
    if tes3.menuMode() then return end
    local player = tes3.player
    if not player then return end
    if not baseYaw then
        baseYaw = player.orientation.z
        t = 0.0
        mwse.log("[camsway] sway starts around yaw %.3f rad", baseYaw)
    end
    t = t + (e.delta or 0.0)   -- game-frame seconds
    local o = player.orientation
    local yaw = baseYaw + math.rad(8) * math.sin(t * math.pi)   -- period 2 s
    player.orientation = tes3vector3.new(o.x, o.y, yaw)
end

event.register("loaded", function()
    baseYaw = nil
    event.register("simulate", onSimulate)
end)
