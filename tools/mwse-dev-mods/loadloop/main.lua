-- MGE XE - LOAD LOOP (test fixture, NOT a gameplay mod): loads saves one after the other, for the loading screen's
-- crash / memory / timing checks. INERT unless `ACTIVE` sits beside this file:
--   first line = seconds between loads, second = how many, then one save name (without .ess) per line, taken in turn.
local f = io.open("Data Files/MWSE/mods/mgexe/loadloop/ACTIVE", "r")
if not f then return end
local wait, count = tonumber(f:read("*l")) or 6, tonumber(f:read("*l")) or 20
local saves = {}
for line in f:lines() do if #line > 0 then saves[#saves + 1] = line end end
f:close()
mwse.log("[loadloop] ARMED: %d loads, %d saves", count, #saves)

local n, t0 = 0, 0
-- A `WARN` file beside this one: Morrowind raises its own warning box (a mesh with a missing texture) inside the first load.
local warn = io.open("Data Files/MWSE/mods/mgexe/loadloop/WARN", "r")
if warn then
    warn:close()
    event.register("cellActivated", function()
        if not warn then return end
        warn = nil
        mwse.log("[loadloop] warning box: loading the mesh")
        local ok, err = pcall(tes3.loadMesh, "b\\B_V_Khajiit_F_Head_01.nif")
        mwse.log("[loadloop] warning box: back (%s)", ok and "ok" or tostring(err))
    end)
end
event.register("loaded", function()
    if n > 0 then mwse.log("[loadloop] load %d done, %.0f ms", n, (os.clock() - t0) * 1000) end
    if n >= count then
        timer.start({ type = timer.real, duration = wait, callback = function() mwse.log("[loadloop] ALL DONE") end })
        return
    end
    timer.start({ type = timer.real, duration = wait, callback = function()
        n = n + 1
        local s = saves[(n - 1) % #saves + 1]
        mwse.log("[loadloop] load %d: %s", n, s)
        t0 = os.clock()
        tes3.loadGame(s)
    end })
end)
