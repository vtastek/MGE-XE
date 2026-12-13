-- WaterShot (dev aid, harness only): interior water seen from OUTSIDE the room's walls.
--
-- WHY (user 2026-12-14): "this small shack has interior water ... I went out of bounds and saw water is lit with sky and DL
-- objects reflections." The save stands outside the shack's door; this takes the door, then puts the camera beyond the
-- walls above the water plane and takes shots, so the frame can be read without anyone driving.
--
-- WHAT: inert unless an `ACTIVE` file sits beside this one. Armed: kEnter s after a load, positionCell through the first
-- door of the current cell that leads to an INTERIOR; kSettle s later, shot 1 at the door marker (inside), then the camera
-- goes kOut units past the statics' bounding box on +X at water + kAbove, collision off, held every frame: shot 2 facing
-- the shack (west, pitched down), shot 3 facing away (east, the open water). Logs the cell's water / sky flags.
-- DISARM after the run.

local kDir    = "Data Files\\MWSE\\mods\\mgexe\\watershot\\"
local kEnter  = 6
local kSettle = 12
local kOut    = 900
local kAbove  = 160

local f = io.open(kDir .. "ACTIVE", "r")
if not f then return end
f:close()
mwse.log("[watershot] ARMED")

local hold = nil   -- { pos, ori }

local function shot(name)
    local path = "hdrdump\\watershot_" .. name .. ".png"
    os.remove(path)
    local ok, err = pcall(mge.saveScreenshot, { path = path, captureWithUI = false })
    mwse.log("[watershot] shot %s ok=%s %s", path, tostring(ok), tostring(err or ""))
end

event.register(tes3.event.simulate, function()
    if not hold then return end
    tes3.player.position = hold.pos:copy()
    tes3.player.orientation = hold.ori:copy()
end)

local function outside()
    local cell = tes3.getPlayerCell()
    local minX, maxX, minY, maxY, n = 1e9, -1e9, 1e9, -1e9, 0
    for ref in cell:iterateReferences(tes3.objectType.static) do
        local p = ref.position
        minX = math.min(minX, p.x); maxX = math.max(maxX, p.x)
        minY = math.min(minY, p.y); maxY = math.max(maxY, p.y)
        n = n + 1
    end
    local wl = cell.waterLevel or 0
    mwse.log("[watershot] cell '%s' interior=%s hasWater=%s waterLevel=%s behavesAsExterior=%s statics=%d bounds x %.0f..%.0f y %.0f..%.0f",
        cell.editorName, tostring(cell.isInterior), tostring(cell.hasWater), tostring(cell.waterLevel),
        tostring(cell.behavesAsExterior), n, minX, maxX, minY, maxY)
    tes3.runLegacyScript({ command = "ToggleCollision" })
    local cy = (minY + maxY) * 0.5
    local pos = tes3vector3.new(maxX + kOut, cy, wl + kAbove)
    hold = { pos = pos, ori = tes3vector3.new(0.30, 0, -math.pi * 0.5) }   -- face west (the shack), 17 deg down
    timer.start({ duration = 6, callback = function()
        shot("2_facing_shack")
        hold.ori = tes3vector3.new(0.30, 0, math.pi * 0.5)                  -- face east (open water)
        timer.start({ duration = 4, callback = function()
            shot("3_facing_away")
            -- MW's own frame from the same two spots (seam composite only: the takeover has no MW present). The client
            -- consumes mge_seam_toggle as it does F11.
            local t = io.open("mge_seam_toggle", "w"); if t then t:write("1"); t:close() end
            timer.start({ type = timer.real, duration = 4, callback = function()
                shot("3_facing_away_MW")
                hold.ori = tes3vector3.new(0.30, 0, -math.pi * 0.5)
                timer.start({ type = timer.real, duration = 3, callback = function()
                    shot("2_facing_shack_MW")
                    local t2 = io.open("mge_seam_toggle", "w"); if t2 then t2:write("1"); t2:close() end
                    mwse.log("[watershot] done")
                end })
            end })
        end })
    end })
end

event.register(tes3.event.loaded, function()
    timer.start({ duration = kEnter, callback = function()
        local cell = tes3.getPlayerCell()
        local door
        for ref in cell:iterateReferences(tes3.objectType.door) do
            local d = ref.destination
            if d and d.cell and d.cell.isInterior then door = ref; break end
        end
        if not door then mwse.log("[watershot] no door to an interior in %s", cell.editorName); return end
        local d = door.destination
        tes3.positionCell({ reference = tes3.player, cell = d.cell, position = d.marker.position, orientation = d.marker.orientation })
        mwse.log("[watershot] entered %s", d.cell.editorName)
        timer.start({ duration = kSettle, callback = function()
            shot("1_inside")
            outside()
        end })
    end })
end)
