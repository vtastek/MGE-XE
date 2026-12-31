-- MGE XE - VISTA SHOTS (dev tool, NOT a gameplay mod): saves views for the main menu (tasks/forge-menu-vistas.md).
--   Ctrl+Shift+V in play  = save the current camera, hour and weather as a vista.
--   `ACTIVE` beside this file = visit every line of views.txt and save each one.
-- MGE does the saving: this mod only writes the name into mgexes\vistas\capture.txt, which MGE takes and deletes.
local dir = "Data Files/MWSE/mods/mgexe/vistashot/"
local function exists(p) local f = io.open(p, "r"); if f then f:close() end; return f ~= nil end
local function save(name)
    local f = io.open("mgexes/vistas/capture.txt", "w")
    if not f then return false end
    f:write(name, "\n"); f:close()
    return true
end

event.register("keyDown", function(e)
    if e.isControlDown and e.isShiftDown and not tes3.menuMode() then
        local name = os.date("mine_%m%d_%H%M%S")
        if save(name) then tes3.messageBox("Vista saved: %s", name) end
    end
end, { filter = tes3.scanCode.v })

-- `MENULOAD` beside this file holds "<seconds> <save name>": loads that save from the main menu after that time (once).
if exists(dir .. "MENULOAD") then
    local wait, name = io.lines(dir .. "MENULOAD")():match("(%S+)%s+(%S+)")
    local t0
    event.register("enterFrame", function()
        if not name or tes3.player then return end
        t0 = t0 or os.clock()
        if os.clock() - t0 < tonumber(wait) then return end
        local file = name; name = nil
        mwse.log("[vistashot] loading %s from the menu", file)
        if file == "NEWGAME" then
            local menu = tes3ui.findMenu("MenuOptions")
            local button = menu and menu:findChild("MenuOptions_New_container")
            mwse.log("[vistashot] New: %s", button and "pressed" or "no button")
            if button then button:triggerEvent(tes3.uiEvent.mouseClick) end
        else tes3.loadGame(file) end
    end)
    event.register("loaded", function() mwse.log("[vistashot] loaded") end)
end

-- `SLOWLOAD` beside this file holds "<seconds>": the first load takes that much longer, 0 = off (does the fly-by wait, then give up?).
if exists(dir .. "SLOWLOAD") then
    local more = tonumber(io.lines(dir .. "SLOWLOAD")()) or 0
    event.register("loaded", function()
        if more <= 0 then return end
        mwse.log("[vistashot] a slow load: %s s more", more)
        local t0 = os.clock()
        while os.clock() - t0 < more do end
    end, { doOnce = true })
end

-- `MENUSHOT` beside this file holds "<seconds>" or "<seconds> play": the screenshot key's own function at the main menu, or in play, once.
if exists(dir .. "MENUSHOT") then
    local wait, play = io.lines(dir .. "MENUSHOT")():match("(%S+)%s*(%S*)")
    local t0
    wait = tonumber(wait)
    event.register("enterFrame", function()
        if not wait or (tes3.player ~= nil) ~= (play == "play") then return end
        t0 = t0 or os.clock()
        if os.clock() - t0 < wait then return end
        wait = nil
        mwse.log("[vistashot] screenshot")
        mge.macros.takeScreenshot()
    end)
end

if not exists(dir .. "ACTIVE") then return end

-- name  eyeX eyeY eyeZ  targetX targetY targetZ  hour  weather
local views = {}
for line in io.lines(dir .. "views.txt") do
    local w = {}
    for x in line:gmatch("%S+") do w[#w + 1] = tonumber(x) or x end
    if #w == 9 then views[#views + 1] = w end
end
mwse.log("[vistashot] ARMED: %d views", #views)

local at, hold
local function visit()
    at = (at or 0) + 1
    local v = views[at]
    if not v then hold = nil; mwse.log("[vistashot] ALL DONE"); return end
    local dx, dy, dz = v[5] - v[2], v[6] - v[3], v[7] - v[4]
    hold = { pos = tes3vector3.new(v[2], v[3], v[4]),
             ori = tes3vector3.new(-math.atan2(dz, math.sqrt(dx * dx + dy * dy)), 0, math.atan2(dx, dy)), hour = v[8] }
    tes3.positionCell({ reference = tes3.player, position = hold.pos, orientation = hold.ori, teleportCompanions = false })
    timer.start({ type = timer.real, duration = 1, callback = function()
        tes3.worldController.weatherController:switchImmediate(v[9])
        tes3.worldController.weatherController:updateVisuals()
    end })
    timer.start({ type = timer.real, duration = 5, callback = function()
        save(string.format("%s %.1f %.1f %.1f %.1f %.1f %.1f", v[1], v[2], v[3], v[4], v[5], v[6], v[7]))
        mwse.log("[vistashot] %s at (%.0f, %.0f, %.0f) hour %.2f", v[1], v[2], v[3], v[4], tes3.worldController.hour.value)
        timer.start({ type = timer.real, duration = 1.5, callback = visit })
    end })
end

event.register("simulate", function()
    if not hold then return end
    tes3.player.position = hold.pos:copy()
    tes3.player.orientation = hold.ori:copy()
    tes3.worldController.hour.value = hold.hour
end)
event.register("loaded", function()
    tes3.runLegacyScript({ command = "ToggleGodMode" })
    tes3.mobilePlayer.movementCollision = false
    tes3.mobilePlayer.isFlying = true
    timer.start({ type = timer.real, duration = 3, callback = visit })
end, { doOnce = true })
