-- MGE XE: CROSS CLOCK (test fixture, NOT a gameplay mod). Stamps MWSE's own cell events with os.clock(), the same clock as
-- mgeXE.log's [mwline] lines, so a crossing's stop can be split into MW's phases. tasks/forge-mw-loader.md.
-- INERT unless `ACTIVE` sits beside this file.
local marker = io.open("Data Files/MWSE/mods/mgexe/crossclock/ACTIVE", "r")
if not marker then return end
marker:close()

local out, refs = {}, { on = 0, off = 0 }
local function note(s) out[#out + 1] = string.format("%.0f %s", os.clock() * 1000, s) end
local function flushRefs()
    if refs.on + refs.off > 0 then
        note(string.format("refs +%d -%d", refs.on, refs.off))
        refs.on, refs.off = 0, 0
    end
end
event.register("cellDeactivated", function(e) flushRefs() note("cell- " .. e.cell.editorName) end)
event.register("cellActivated", function(e) flushRefs() note("cell+ " .. e.cell.editorName) end)
event.register("cellChanged", function(e) flushRefs() note("cellChanged " .. e.cell.editorName) end)
event.register("referenceActivated", function() refs.on = refs.on + 1 end)
event.register("referenceDeactivated", function() refs.off = refs.off + 1 end)
event.register("simulate", function()
    flushRefs()
    if #out > 0 then note("simulate") mwse.log("[crossclock] %s", table.concat(out, " | ")) out = {} end
end)
mwse.log("[crossclock] ARMED")
