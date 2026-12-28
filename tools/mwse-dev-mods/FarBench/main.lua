-- TEMPORARY (2026-12-28): the same far views in MGE XE and in Numidium; frames counted, one picture each
local f = io.open("Data Files\\MWSE\\config\\farbench.go", "r")
local save = f and f:read("*l")
local only = f and f:read("*l")
if f then f:close() end
if not save then return end
-- name, looked-at point, from which side (deg), distance, height above the point
local V = { { "caldera", { -11241, 19083, 2600 }, 0, 9200, 1400 }, { "balmora_high", { -22000, -14000, 1000 }, 200, 34000, 11000 },
            { "oldebonheart", { 59500, -145000, 600 }, 0, 22000, 6000 } }
if only and only ~= "" then V = { V[tonumber(only)] } end
local pos, pitch, n, count, t0 = nil, 0, 0, nil, 0
local function look()
    local c = tes3.mobilePlayer.animationController
    local cs, sn = math.cos(pitch), math.sin(pitch)
    if c and c.verticalRotation then c.verticalRotation = tes3matrix33.new(1, 0, 0, 0, cs, sn, 0, -sn, cs) end
end
event.register("simulate", function()
    if not pos then return end
    tes3.mobilePlayer.isFlying = true; tes3.player.position = pos
    if count then count = count + 1 end
end)
local function wait(s, fn) timer.start({ type = timer.real, duration = s, callback = fn }) end
local function step()
    n = n + 1
    local v = V[n]
    if not v then mwse.log("[farbench] ALL DONE"); if only and only ~= "" then os.exit() end return end
    local c, a = v[2], math.rad(v[3])
    pos = tes3vector3.new(c[1] + math.sin(a) * v[4], c[2] + math.cos(a) * v[4], c[3] + v[5]); pitch = math.atan2(v[5], v[4])
    tes3.positionCell({ reference = tes3.player, position = pos, orientation = tes3vector3.new(0, 0, math.atan2(c[1] - pos.x, c[2] - pos.y)), teleportCompanions = false })
    tes3.mobilePlayer.movementCollision = false; tes3.mobilePlayer.isFlying = true; tes3.mobilePlayer.weaponReady = false
    look()
    tes3.worldController.hour.value = 12; tes3.changeWeather({ id = tes3.weather.clear, immediate = true })
    wait(9, function()
        look(); count = 0; t0 = os.clock()
        mwse.log("[farbench] measuring %s", v[1])
        wait(7, function()
            local fps = count / (os.clock() - t0); count = nil
            mwse.log("[farbench] DONE %s fps %.1f", v[1], fps)
            pcall(mge.saveScreenshot, { path = "farbench_" .. v[1] .. ".png" })
            wait(1.5, step)
        end)
    end)
end
local mine = true
event.register("uiActivated", function()
    if not mine then return end
    mine = false
    timer.delayOneFrame(function() tes3.loadGame(save) end, timer.real)
end, { filter = "MenuOptions" })
event.register("loaded", function() wait(6, step) end, { doOnce = true })
mwse.log("[farbench] ready for %s", save)
