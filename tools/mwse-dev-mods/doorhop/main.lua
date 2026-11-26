-- MGE XE — DOOR HOP (test fixture, NOT a gameplay mod). Sunny 16 P3's exposure servo is judged at
-- door crossings, which a pinned save cannot produce. From an interior save: wait, go out through the
-- cell's load door, wait, come back in through the exterior door that leads to the start cell, and
-- repeat. The host's [exp-door] trace records every servo step around each switch.
--
-- ⚠⚠ INERT UNLESS `ACTIVE` SITS BESIDE THIS FILE (same contract as velchurn): no marker, no event,
-- no timer. Arm before the run, delete the marker after — even if the run crashed.
local markerPath = "Data Files/MWSE/mods/mgexe/doorhop/ACTIVE"
local marker = io.open(markerPath, "r")
if not marker then return end
marker:close()

mwse.log("[doorhop] ARMED — marker present; this session WILL be driven")

local homeCell = nil
local hops, maxHops = 0, 6        -- out, in, out, in, out, in
-- A `POSITION` marker beside this file = the old teleport (tes3.positionCell); default = activate the door like the player.
local posMarker = io.open("Data Files/MWSE/mods/mgexe/doorhop/POSITION", "r")
local usePosition = posMarker ~= nil
if posMarker then posMarker:close() end
local wait = 8.0                  -- seconds on each side (the servo settles in ~2)

local function doorTo(filter)
    local cell = tes3.getPlayerCell()
    if not cell then return nil end
    for ref in cell:iterateReferences(tes3.objectType.door) do
        local d = ref.destination
        if d and d.cell and filter(d.cell) then return ref end
    end
    return nil
end

-- READ-ONLY loader probe (2026-11-26): the vanilla "every door ~1 s, never cached after an in-game reload" bug. Logs what
-- MWSE exposes: the loader thread flag, the cell buffer sizes, and per cell whether its scene graph is still built
-- (staticObjectsRoot/pickObjectsRoot, refs holding a sceneNode) -- fresh session vs after a reload, to see what goes stale.
local function cellInfo(c)
    if not c then return "nil" end
    local refs, nodes = 0, 0
    for r in c:iterateReferences() do
        refs = refs + 1
        if r.sceneNode then nodes = nodes + 1 end
    end
    local pg = c.pathGrid
    return string.format("%s{flags 0x%X statRoot %s pickRoot %s refs %d withNode %d pathGrid %s}", c.editorName,
        c.cellFlags or -1, tostring(c.staticObjectsRoot ~= nil), tostring(c.pickObjectsRoot ~= nil), refs, nodes,
        pg and tostring(pg.isLoaded) or "none")
end
local function probeRaw(tag, a, b)
    local dh = tes3.dataHandler
    local ib, eb = dh:getCellBufferSizes()
    local ext = {}
    local ec = dh.exteriorCells
    if ec then
        for i = 1, 9 do
            local d = ec[i]
            ext[#ext + 1] = d and (tostring(d.state) .. (d.cell and "" or "-")) or "x"
        end
    end
    mwse.log("[doorhop] PROBE %s: bgThread %s sleep %s fader %s buffers int %s ext %s curInt %s extGrid [%s] dontThread %s suppress %s",
        tag, tostring(dh.backgroundThreadRunning), tostring(dh.threadSleepTime), tostring(dh.useCellTransitionFader),
        tostring(ib), tostring(eb), dh.currentInteriorCell and dh.currentInteriorCell.editorName or "nil",
        table.concat(ext, " "), tostring(tes3.dataHandler.dontThreadLoad), tostring(tes3.dataHandler.suppressThreadLoad))
    if a then mwse.log("[doorhop]   %s", cellInfo(a)) end
    if b then mwse.log("[doorhop]   %s", cellInfo(b)) end
end

local function probe(...)
    local ok, err = pcall(probeRaw, ...)
    if not ok then mwse.log("[doorhop] PROBE failed: %s", tostring(err)) end
end

local function hop()
    if tes3.menuMode() then return end
    if hops >= maxHops then return end
    local here = tes3.getPlayerCell()
    local door
    if here == homeCell then
        door = doorTo(function(c) return c ~= homeCell end)
    else
        -- the exterior can hold many doors; take the one back to where we started
        door = doorTo(function(c) return c == homeCell end)
    end
    if not door then
        mwse.log("[doorhop] hop %d: no suitable door in %s", hops, here and here.editorName or "?")
        return
    end
    local d = door.destination
    probe("before hop " .. (hops + 1), here, d.cell)
    hops = hops + 1
    if usePosition then
        -- The load runs INSIDE positionCell (MW's loading bar presents from within it): time the call itself.
        local t0 = os.clock()
        local ok = pcall(tes3.positionCell, {
            reference = tes3.player, cell = d.cell,
            position = d.marker.position, orientation = d.marker.orientation,
        })
        mwse.log("[doorhop] hop %d: %s -> %s (%s), positionCell %.0f ms", hops, here.editorName, d.cell.editorName,
                 ok and "ok" or "FAILED", (os.clock() - t0) * 1000)
    else
        -- THE PLAYER'S WAY (default): activate the door, as pressing Use on it does; MW's own door path then runs
        -- (its fade, its loading menu, its cell cache). Timed to cellChanged below.
        local t0 = os.clock()
        local ok = pcall(function() tes3.player:activate(door) end)
        mwse.log("[doorhop] hop %d: %s -> %s, activated the door (%s), %.0f ms inside the activation", hops, here.editorName,
                 d.cell.editorName, ok and "ok" or "FAILED", (os.clock() - t0) * 1000)
    end
    probe("after hop " .. hops, here, d.cell)
    frameLog, lastClock, hopClock = 40, os.clock(), os.clock()
end

-- From the activation to the new cell: the transition MW shows the loading bar over.
event.register("cellChanged", function(e)
    if hopClock <= 0 then return end
    mwse.log("[doorhop]   cellChanged +%.0f ms -> %s (menuMode %s)", (os.clock() - hopClock) * 1000,
             e.cell and e.cell.editorName or "?", tostring(tes3.menuMode()))
end)

-- Real frame times for the frames after each hop: a transition's hitch is what decides whether MW
-- puts up its black fade, and it is a handful of frames no heartbeat resolves.
frameLog, lastClock, hopClock = 0, 0, 0
event.register("enterFrame", function()
    if frameLog <= 0 then return end
    local now = os.clock()
    mwse.log("[doorhop]   frame +%.0f ms (dt %.1f ms)%s", (now - hopClock) * 1000, (now - lastClock) * 1000,
             tes3.menuMode() and " MENU" or "")
    lastClock = now
    frameLog = frameLog - 1
end)

-- A `RELOAD` marker: load the save a second time before hopping (the user's mid-session load, 2026-11-25).
local relMarker = io.open("Data Files/MWSE/mods/mgexe/doorhop/RELOAD", "r")
local reloadFirst = relMarker ~= nil
if relMarker then relMarker:close() end
local loads = 0
local function onLoaded(e)
    loads = loads + 1
    probe("loaded #" .. loads, tes3.getPlayerCell())
    -- A `SETUP` marker (one-off, a clean install without the test save): coc into the vanilla small interior pair and
    -- save it as smalltosmall_clean.ess; no hops.
    -- The file may hold two lines: the cell to coc into and the save name (default the Telvanni pair).
    local su = io.open("Data Files/MWSE/mods/mgexe/doorhop/SETUP", "r")
    if su then
        local cellName = su:read("*l"); local saveName = su:read("*l")
        su:close()
        if not cellName or cellName == "" then cellName = "Vivec, Telvanni Sorcerer" end
        if not saveName or saveName == "" then saveName = "smalltosmall_clean" end
        if loads == 1 then
            tes3.runLegacyScript({ command = 'coc "' .. cellName .. '"' })
            timer.start({ duration = 4.0, type = timer.real, callback = function()
                local ok = tes3.saveGame({ file = saveName, name = saveName })
                mwse.log("[doorhop] SETUP: in %s, saved %s (%s)", tes3.getPlayerCell().editorName, saveName, tostring(ok))
            end })
        end
        return
    end
    if reloadFirst and loads == 1 and e and e.filename then
        local name = e and e.filename or nil
        mwse.log("[doorhop] RELOAD: loading %s a second time in 3 s", tostring(name))
        timer.start({ duration = 3.0, type = timer.real, callback = function() tes3.loadGame(name .. ".ess") end })
        return
    end
    -- A `SEAMOFF` marker: flip MGE's composite (F11) off before hopping, via its one-shot `mge_seam_toggle` file (the
    -- MW-vs-Forge A/B: does the transition cost the same with MW rendering vanilla?).
    local so = io.open("Data Files/MWSE/mods/mgexe/doorhop/SEAMOFF", "r")
    if so then
        so:close()
        local f = io.open("mge_seam_toggle", "w")
        if f then f:write("1"); f:close() end
        mwse.log("[doorhop] SEAMOFF: asked MGE to toggle the composite (expect '[seam] composite OFF' in mgeXE.log)")
    end
    -- A `FADER` marker holding 0 or 1: force tes3.dataHandler.useCellTransitionFader before hopping (2026-11-26 A/B: the
    -- flag reads false in a fresh session and true after an in-game reload, the ~1 s door-load state).
    local fm = io.open("Data Files/MWSE/mods/mgexe/doorhop/FADER", "r")
    if fm then
        local v = fm:read("*l"); fm:close()
        tes3.dataHandler.useCellTransitionFader = (v == "1")
        mwse.log("[doorhop] FADER: forced useCellTransitionFader = %s", tostring(tes3.dataHandler.useCellTransitionFader))
    end
    homeCell = tes3.getPlayerCell()
    mwse.log("[doorhop] loaded in %s — hopping every %.0f s, %d hops", homeCell and homeCell.editorName or "?",
             wait, maxHops)
    timer.start({ duration = wait, callback = hop, type = timer.real, iterations = maxHops })
end

event.register("loaded", onLoaded)
