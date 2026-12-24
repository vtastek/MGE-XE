-- Shows Numidium's distant smoke (user 2026-12-25: "find this, use their mwse and drive me to it"). For the Numidium copy only.
-- K: over Caldera from far (their puffs) / close (Morrowind's own chimney smoke) / far ...   L: their smoke normal / stronger / off.
-- Data Files\MWSE\config\smoketour.go, if there: the next start loads that save and goes there by itself (used once).
-- "test <save>" in it: takes pictures instead, from four sides, with and without the smoke.
local go = "Data Files\\MWSE\\config\\smoketour.go"
local centre = { -11241, 19083, 2600 }          -- the 11 chimneys of Caldera in lights.data
local side, up, far, near = 0, 1400, 9200, 3200
local pos, held, level, close, testing = nil, false, 1, true, false
local LEVELS = { { "normal", 0.35 }, { "stronger", 1.0 }, { "off", 0.0 } }   -- lights.smoke.strength: their own, the most, none

local function say(...) tes3.messageBox({ message = string.format(...), duration = 8 }) mwse.log("[smoketour] " .. string.format(...)) end

local function look(pitch)
    local c = tes3.mobilePlayer.animationController
    local cs, sn = math.cos(pitch), math.sin(pitch)
    if c and c.verticalRotation then c.verticalRotation = tes3matrix33.new(1, 0, 0, 0, cs, sn, 0, -sn, cs) end
end

local function place(deg, dist, height)
    local a = math.rad(deg)
    pos = tes3vector3.new(centre[1] + math.sin(a) * dist, centre[2] + math.cos(a) * dist, centre[3] + height)
    local dir = math.atan2(centre[1] - pos.x, centre[2] - pos.y)
    tes3.positionCell({ reference = tes3.player, position = pos, orientation = tes3vector3.new(0, 0, dir), teleportCompanions = false })
    tes3.mobilePlayer.movementCollision = false
    tes3.mobilePlayer.isFlying = true
    look(math.atan2(height, dist))
    tes3.mobilePlayer.weaponReady = false
    held = true
end

local function daylight()
    tes3.worldController.hour.value = 10
    tes3.changeWeather({ id = tes3.weather.clear, immediate = true })
end

local function smoke(n)
    level = n
    local ok, err = pcall(function() include("nirender").tune("set lights.smoke.strength " .. LEVELS[n][2]) end)
    mwse.log("[smoketour] smoke %s: %s %s", LEVELS[n][1], tostring(ok), tostring(err or ""))
end

local function goThere()
    close = not close
    place(side, close and near or far, close and 900 or up)
    daylight()
    say(close and "Close: this is Morrowind's own chimney smoke. K: back out" or "Far: the grey puffs over Caldera are Numidium's. L: stronger/off. K: go close")
end

event.register("simulate", function()   -- hangs in the air until a movement key: then the player flies on from here
    local m = tes3.mobilePlayer
    if not held or not m then return end
    m.isFlying = true
    if m.isMovingForward or m.isMovingBack or m.isMovingLeft or m.isMovingRight or m.isJumping then
        if not testing then pos = nil end
    end
    if pos then tes3.player.position = pos end
end)
event.register("keyDown", function(e)
    if tes3.menuMode() or not tes3.player or testing then return end
    if e.keyCode == tes3.scanCode.k then goThere()
    elseif e.keyCode == tes3.scanCode.l then smoke(level % 3 + 1); say("Numidium's smoke: %s. L: next", LEVELS[level][1]) end
end)

local function test()
    testing = true
    local shots, i = {}, 0
    for _, d in ipairs({ 0, 45 }) do for n = 1, 3 do shots[#shots + 1] = { d, far, up, n } end end
    for n = 1, 3, 2 do shots[#shots + 1] = { 0, near, 900, n } end
    local function nextShot()
        i = i + 1
        local s = shots[i]
        if not s then testing = false; mwse.log("[smoketour] TEST DONE"); return end
        place(s[1], s[2], s[3]); daylight(); smoke(s[4])
        timer.start({ type = timer.real, duration = 4, callback = function()
            mge.saveScreenshot({ path = string.format("smoketour_%d_%d_%s.png", s[1], s[2], LEVELS[s[4]][1]) })
            timer.start({ type = timer.real, duration = 1, callback = nextShot })
        end })
    end
    nextShot()
end

local f = io.open(go, "r")
local want = f and f:read("*l")
if f then f:close() end
if want then
    os.remove(go)
    local t = want:match("^test%s+(.+)$")
    local save, mine = t or want, true
    event.register("uiActivated", function()
        if not mine then return end
        mine = false
        timer.delayOneFrame(function() mwse.log("[smoketour] loading %s", save); tes3.loadGame(save) end, timer.real)
    end, { filter = "MenuOptions" })
    event.register("loaded", function() timer.start({ type = timer.real, duration = 1.5, callback = t and test or goThere }) end, { doOnce = true })
end
mwse.log("[smoketour] ready%s", want and (" for " .. want) or "")
