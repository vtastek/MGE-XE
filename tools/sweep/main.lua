-- TEMPORARY test driver (sw.sh): load the save, hold a view, clear weather, a fixed hour; the host sweeps its knobs
local f = io.open("Data Files\\MWSE\\config\\farbench.go", "r")
local save = f and f:read("*l")
local only = f and f:read("*l")
local hour = tonumber(f and f:read("*l") or "") or 12
local weather = tonumber(f and f:read("*l") or "") or 0
if f then f:close() end
if not save then return end
local move = false
do local g = io.open("Data Files\\MWSE\\config\\farbench.go.move", "r"); if g then move = true; g:close() end end
local started, quiet = false, false
event.register("simulate", function()
    if not started or tes3.player.cell.isInterior then return end
    local wc = tes3.worldController.weatherController
    wc.hoursRemaining = 100
    if wc.nextWeather or (wc.currentWeather and wc.currentWeather.index ~= weather) then tes3.changeWeather({ id = weather, immediate = true }) end
end)
-- move: from the save's own spot, strafe and walk slowly for 5 s, then swing the view fast
local mt, mp, mf = nil, nil, nil
event.register("simulate", function(e)
    if not move or not started then return end
    local r = tes3.player
    if not mt then mt, mp, mf = 0, r.position:copy(), r.facing end
    mt = mt + e.delta
    local t = mt % 10
    local side = tes3vector3.new(math.cos(mf), -math.sin(mf), 0)
    local fwd = tes3vector3.new(math.sin(mf), math.cos(mf), 0)
    local k = math.min(t, 5) / 5
    r.position = mp + side * (90 * math.sin(k * 2 * math.pi)) + fwd * (260 * math.sin(k * math.pi))
    r.facing = mf + ((t > 5) and math.sin((t - 5) / 5 * 4 * math.pi) * 1.2 or 0)
end)
local function wait(s, fn) timer.start({ type = timer.real, duration = s, callback = fn }) end
local function step()
    started = true
    if not tes3.player.cell.isInterior then
        tes3.worldController.timescale.value = 0; tes3.worldController.hour.value = hour
        tes3.changeWeather({ id = weather, immediate = true })
    end
    wait(7, function()
        os.rename("knobsweep.arms", "knobsweep.txt")
        mwse.log("[farbench] measuring")
        local poll
        poll = timer.start({ type = timer.real, duration = 1, iterations = -1, callback = function()
            local h = io.open("knobsweep.txt", "r")
            if h then h:close() return end
            poll:cancel()
            mwse.log("[farbench] ALL DONE")
        end })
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
