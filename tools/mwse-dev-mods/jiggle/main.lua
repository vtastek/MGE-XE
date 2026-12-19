-- MGE XE - JIGGLE (test fixture, NOT a gameplay mod). The churn save (2026-12-19): "a little bit moving around and same
-- spot, it is disco like with shadows popping in and out". Holds the save's view, then glides the player between the
-- save's spot A and a spot B kSide units to the right, at walking pace, and screenshots each stop after it settles:
-- A0 B0 A1 B1 A2 ... Two shots of the SAME spot must match; a shadow that differs between them is the pop.
--
-- ⚠⚠ INERT UNLESS `ACTIVE` SITS BESIDE THIS FILE. Arm before the run, delete the marker right after (it holds the camera).
-- Shots: hdrdump\jiggle_NN.png (even = A, odd = B). Each logs `[jiggle] shot N ...`.

local kDir = "Data Files\\MWSE\\mods\\mgexe\\jiggle\\"
local f = io.open(kDir .. "ACTIVE", "r")
if not f then return end
f:close()

mwse.log("[jiggle] ARMED - this session holds the camera")

local kWarm  = 20      -- s before the first move (GI / exposure / streaming settle)
local kSide  = 48      -- u between A and B
local kSpeed = 120     -- u/s glide (a walk)
local kHold  = 1.5     -- s parked at each stop before its shot
local kShots = 8

local hold, t0, n = nil, nil, 0
local cur, target, parkedAt = 0.0, 0.0, nil   -- offset along the right vector (0 = A, kSide = B)
local last = nil

event.register(tes3.event.simulate, function()
    local now = os.clock()
    if not hold then
        tes3.runLegacyScript({ command = "ToggleGodMode" })
        hold = { pos = tes3.player.position:copy(), ori = tes3.player.orientation:copy() }
        t0 = os.time()
        local mp = tes3.mobilePlayer
        if mp then mp.movementCollision = false; mp.isFlying = true end
        mwse.log("[jiggle] holding at (%.0f, %.0f, %.0f) yaw %.3f", hold.pos.x, hold.pos.y, hold.pos.z, hold.ori.z)
    end
    local dt = last and math.min(now - last, 0.1) or 0.0
    last = now
    local started = os.time() - t0 >= kWarm and not tes3.menuMode()
    if started and n < kShots then
        if cur ~= target then
            local step = kSpeed * dt
            if math.abs(target - cur) <= step then cur = target; parkedAt = now else cur = cur + (target > cur and step or -step) end
        elseif parkedAt and now - parkedAt >= kHold then
            local path = string.format("hdrdump\\jiggle_%02d.png", n)
            os.remove(path)
            local ok, err = pcall(mge.saveScreenshot, { path = path, captureWithUI = false })
            mwse.log("[jiggle] shot %d (%s) -> %s ok=%s %s", n, (n % 2 == 0) and "A" or "B", path, tostring(ok), tostring(err or ""))
            n = n + 1
            target = (n % 2 == 1) and kSide or 0.0
            parkedAt = nil
        elseif not parkedAt then
            parkedAt = now
        end
    end
    local yaw = hold.ori.z
    local p = hold.pos:copy()
    p.x = p.x + math.cos(yaw) * cur      -- MW yaw: forward = (sin, cos); right = (cos, -sin)
    p.y = p.y - math.sin(yaw) * cur
    tes3.player.position = p
    tes3.player.orientation = hold.ori:copy()
end)
