-- MGE XE - APPROACH (test fixture, NOT a gameplay mod). Flies the player toward whatever the save faces, in a straight
-- level line, and takes a screenshot at each step: how a distant object's look changes as it comes close (12-16: "big
-- rocks in DL change quality as I approach them"). First person, camera level, no collision, flying, AI should be off
-- (harness clientEnv MGE_NOAI=1).
--
-- ⚠⚠ INERT UNLESS `ACTIVE` SITS BESIDE THIS FILE. Arm before the run, delete the marker after - even if the run crashed.
-- Shots: hdrdump\approach_NN.png. Each step logs `[approach] step N at (x, y, z) -> shot`.

local kDir = "Data Files\\MWSE\\mods\\mgexe\\approach\\"
local f = io.open(kDir .. "ACTIVE", "r")
if not f then return end
f:close()

mwse.log("[approach] ARMED - this session WILL be driven")

local kWarm    = 15      -- s after load before moving (GI / exposure / streaming settle)
local kSteps   = 14
local kStepU   = 640     -- units per step (~9 m)
local kSettle  = 3.0     -- s between arriving and the shot (streaming, temporal filters)
local kHeight  = 250     -- eye height above the start (over the water)

local start, dir, step = nil, nil, 0
local target = nil

local t0, stepping = nil, false
local begin
local function onSimulate()
    -- The FIRST simulated frame (the loaded event is not reliable here: another mod's loaded handler throws and the chain
    -- can stop before this one): god mode, and the player held still above the water at the saved spot and heading (the
    -- rocks save drowned / was killed within seconds of loading). The approach starts kWarm s later.
    if not start then
        tes3.runLegacyScript({ command = "ToggleGodMode" })
        pcall(tes3.force1stPerson)
        local p = tes3.player.position
        local yaw = tes3.player.orientation.z
        start = { x = p.x, y = p.y, z = p.z + kHeight, yaw = yaw }
        dir = { x = math.sin(yaw), y = math.cos(yaw) }
        target = tes3vector3.new(start.x, start.y, start.z)
        t0 = os.time()
        mwse.log("[approach] holding at (%.0f, %.0f, %.0f) yaw %.3f; %d steps of %d u after %d s",
                 start.x, start.y, start.z, yaw, kSteps, kStepU, kWarm)
    end
    if not stepping and os.time() - t0 >= kWarm and not tes3.menuMode() then stepping = true; begin() end
    if not target then return end
    local mp = tes3.mobilePlayer
    if not mp then return end
    mp.movementCollision = false
    mp.isFlying = true
    tes3.player.position = target
    tes3.player.orientation = tes3vector3.new(0, 0, start.yaw)
end

local function shot()
    local path = string.format("hdrdump\\approach_%02d.png", step)
    os.remove(path)
    local ok, err = pcall(mge.saveScreenshot, { path = path, captureWithUI = false })
    local p = tes3.player.position
    mwse.log("[approach] step %d at (%.0f, %.0f, %.0f) -> %s ok=%s %s", step, p.x, p.y, p.z, path, tostring(ok), tostring(err or ""))
end

local function nextStep()
    if step >= kSteps then
        mwse.log("[approach] done")
        return
    end
    step = step + 1
    local d = step * kStepU
    target = tes3vector3.new(start.x + dir.x * d, start.y + dir.y * d, start.z)
    timer.start({ type = timer.real, duration = kSettle, callback = function()
        shot()
        timer.start({ type = timer.real, duration = 0.5, callback = nextStep })
    end })
end

begin = function()
    shot()
    timer.start({ type = timer.real, duration = 0.5, callback = nextStep })
end

event.register("simulate", onSimulate)
