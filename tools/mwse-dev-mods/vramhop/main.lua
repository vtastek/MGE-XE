-- MGE XE - VRAM HOP (test fixture, NOT a gameplay mod). A long soak across MANY cells, interior and
-- exterior, so the host's VRAM ledger ([forge-hb] vram / mem other / mem ledger) can show whether
-- anything accumulates per crossing. cellchurn only walks doors, so it never leaves one town; this
-- one also jumps between towns across the island every few steps, so exterior streaming (DL, terrain,
-- near textures of NEW regions) is exercised as well as interiors.
--
-- Step pattern (kPeriod apart): every kJumpEvery-th step = exterior jump to the next town in the list
-- (cell centre, then dropped onto whatever a downward ray hits); the other steps = a load door from the
-- current cell, preferring a destination not seen yet. ToggleCollision + ToggleGodMode once at arm,
-- so a jump that lands mid-air or in rock never kills or wedges the player.
--
-- ⚠⚠ INERT UNLESS `ACTIVE` SITS BESIDE THIS FILE. Arm before the run, delete the marker after - even
-- if the run crashed.
local markerPath = "Data Files/MWSE/mods/mgexe/vramhop/ACTIVE"
local marker = io.open(markerPath, "r")
if not marker then return end
marker:close()

mwse.log("[vramhop] ARMED - marker present; this session WILL be driven through cells")

local kPeriod    = 4.0
local kSettle    = 20
local kJumpEvery = 5

-- Exterior grid coordinates of towns (roughly; the ray drop handles height, and a door search from
-- there finds whatever is nearby).
local towns = {
    { "Seyda Neen", -2, -9 }, { "Balmora", -3, -2 }, { "Ald'ruhn", -2, 6 }, { "Caldera", -2, 2 },
    { "Pelagiad", 0, -7 }, { "Vivec", 3, -10 }, { "Ebonheart", 1, -13 }, { "Suran", 6, -7 },
    { "Sadrith Mora", 17, 4 }, { "Gnisis", -11, 11 }, { "Maar Gan", -3, 12 }, { "Khuul", -9, 17 },
    { "Dagon Fel", 7, 22 }, { "Tel Mora", 13, 14 }, { "Molag Mar", 12, -8 }, { "Hla Oad", -6, -5 },
    { "Gnaar Mok", -8, 3 }, { "Ald Velothi", -11, 15 }, { "Vos", 11, 14 }, { "Tel Branora", 14, -13 },
}

local visited, distinct, steps, townIx = {}, 0, 0, 0

local function cellName(cell)
    if not cell then return "?" end
    return cell.editorName or cell.id or "?"
end

local function note(name, kind)
    steps = steps + 1
    local isNew = not visited[name]
    if isNew then visited[name] = true; distinct = distinct + 1 end
    mwse.log("[vramhop] step %d: %s -> %s (%s) | distinct=%d", steps, kind, name,
             isNew and "NEW" or "revisit", distinct)
end

local function pickDoor()
    local cell = tes3.getPlayerCell()
    if not cell then return nil end
    local fresh, seen = {}, {}
    for ref in cell:iterateReferences(tes3.objectType.door) do
        local d = ref.destination
        if d and d.cell and d.marker then
            if visited[cellName(d.cell)] then seen[#seen + 1] = ref else fresh[#fresh + 1] = ref end
        end
    end
    if #fresh > 0 then return fresh[math.random(#fresh)] end
    if #seen > 0 then return seen[math.random(#seen)] end
    return nil
end

local function jump()
    townIx = townIx % #towns + 1
    local t = towns[townIx]
    local x, y = (t[2] + 0.5) * 8192, (t[3] + 0.5) * 8192
    local ok = pcall(tes3.positionCell, { reference = tes3.player, position = { x, y, 3000 },
                                          orientation = { 0, 0, math.random() * 6.283 } })
    if not ok then mwse.log("[vramhop] jump FAILED -> %s", t[1]); return end
    note(t[1] .. " " .. t[2] .. "," .. t[3], "jump")
    -- Drop onto the ground once the cell's statics are in.
    timer.start({ duration = 1.0, type = timer.real, callback = function()
        local hit = tes3.rayTest({ position = { x, y, 20000 }, direction = { 0, 0, -1 } })
        if hit and hit.intersection then
            tes3.player.position = { x, y, hit.intersection.z + 150 }
        end
    end })
end

local function drive()
    if tes3.menuMode() then return end
    if not tes3.player or not tes3.mobilePlayer then return end
    local cell = tes3.getPlayerCell()
    local door = (steps % kJumpEvery ~= 0) and pickDoor() or nil
    if not door then
        -- An exterior jump only from outside: positionCell from an interior to an exterior works too,
        -- but a door-less interior is the only way to reach here from inside, so jump either way.
        jump()
        return
    end
    local d = door.destination
    local ok = pcall(tes3.positionCell, { reference = tes3.player, cell = d.cell,
                                          position = d.marker.position, orientation = d.marker.orientation })
    if not ok then mwse.log("[vramhop] door FAILED -> %s", cellName(d.cell)); return end
    note(cellName(d.cell), (cell and cell.isInterior) and "door(out)" or "door(in)")
end

local function onLoaded()
    math.randomseed(os.time())
    tes3.runLegacyScript({ command = "ToggleCollision" })
    tes3.runLegacyScript({ command = "ToggleGodMode" })
    mwse.log("[vramhop] loaded - settling %d s, then a step every %.1f s (jump every %d)", kSettle, kPeriod, kJumpEvery)
    timer.start({ duration = kSettle, type = timer.real, iterations = 1, callback = function()
        timer.start({ duration = kPeriod, type = timer.real, iterations = -1, callback = drive })
    end })
end

event.register("loaded", onLoaded)
