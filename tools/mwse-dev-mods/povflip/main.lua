-- MGE XE - POV FLIP (test fixture, not a gameplay mod): 1st <-> 3rd person every second, 8 times, from 5 s after the load.
-- INERT unless `ACTIVE` sits beside this file (same contract as doorhop).
local marker = io.open("Data Files/MWSE/mods/mgexe/povflip/ACTIVE", "r")
if not marker then return end
marker:close()
local n = 0
event.register(tes3.event.loaded, function()
    n = 0
    timer.start({ type = timer.real, duration = 5, callback = function()
        timer.start({ type = timer.real, duration = 1, iterations = 8, callback = function()
            n = n + 1
            local f = (n % 2 == 1) and tes3.force3rdPerson or tes3.force1stPerson
            mwse.log("[povflip] #%d -> %s (%s)", n, (n % 2 == 1) and "3rd" or "1st", tostring(pcall(f)))
        end })
    end })
end)
