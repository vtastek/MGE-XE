-- OrbShot (dev aid, harness only): MW-vs-Forge screenshot pairs of whatever the save looks at.
--
-- WHY: the look of blended VFX (the mages-guild orb: "MW has a brighter core, Forge is faint") has to be judged
-- against MW's own frame, and the orb moves on every load, so the two frames must come from ONE session.
--
-- WHAT: inert unless an `ACTIVE` file sits beside this one. Armed, kWarm seconds after a load it takes kPairs
-- pairs: hdrdump\orbshot_forge_N.png (seam on), then toggles the seam (the client consumes mge_seam_toggle, as F11),
-- hdrdump\orbshot_mw_N.png (MW's own DX9 frame), then toggles back. No UI in the shots. DISARM after the run.

local kDir   = "Data Files\\MWSE\\mods\\mgexe\\orbshot\\"
local kWarm  = 25     -- s after load before the first shot (GI / exposure settle)
local kPairs = 3
local kSeamWait = 3   -- s for the client to see the toggle file (polled twice a second) and render a frame
local kBackWait = 6   -- s after toggling back on (F11 re-warms the host)

local f = io.open(kDir .. "ACTIVE", "r")
if not f then return end
f:close()

local function shot(name)
    local path = "hdrdump\\orbshot_" .. name .. ".png"
    os.remove(path)   -- saveScreenshot refuses to overwrite
    -- A `UI` file beside this one captures WITH the UI: in menu mode the frame is cached and the pre-UI capture never
    -- runs (fog save: a menu opened on load, only the first shot landed); the with-UI capture still does.
    local ui = io.open(kDir .. "UI", "r")
    if ui then ui:close() end
    local ok, err = pcall(mge.saveScreenshot, { path = path, captureWithUI = ui ~= nil })
    mwse.log("[orbshot] shot %s ok=%s %s t=%.3f", path, tostring(ok), tostring(err or ""), os.clock())
end

local function seam()
    local t = io.open("mge_seam_toggle", "w")
    if t then t:write("1") t:close() end
    mwse.log("[orbshot] seam toggle requested")
end

-- FREEZE: a `FREEZE` file beside this one stops simulation time for the shots, so the orbiting orb, its shells' UV
-- scroll and the particles hold still and MW and Forge frame the same state. Restored after the last pair.
local frozen = false
local function freeze(on)
    if on == frozen then return end
    frozen = on
    tes3.worldController.simulationTimeScalar = on and 0.00001 or 1.0
    mwse.log("[orbshot] simulation %s", on and "FROZEN" or "resumed")
end

-- NOMW: a `NOMW` file beside this one shoots Forge only — no seam flip, no MW frame (features MW never draws,
-- e.g. the distant-light glow; each flip also costs a re-warm).
local kNoMw = (function() local f = io.open(kDir .. "NOMW", "r") if f then f:close() return true end return false end)()

local function run(i)
    if i > kPairs then
        freeze(false)
        mwse.log("[orbshot] DONE")
        return
    end
    if i == 1 then
        local ff = io.open(kDir .. "FREEZE", "r")
        if ff then ff:close() freeze(true) end
    end
    shot("forge_" .. i)
    if kNoMw then
        timer.start({ type = timer.real, duration = 1, callback = function() run(i + 1) end })
        return
    end
    timer.start({ type = timer.real, duration = 1, callback = function()
        seam()
        timer.start({ type = timer.real, duration = kSeamWait, callback = function()
            shot("mw_" .. i)
            timer.start({ type = timer.real, duration = 1, callback = function()
                seam()
                timer.start({ type = timer.real, duration = kBackWait, callback = function() run(i + 1) end })
            end })
        end })
    end })
end

-- DUMP: what the camera looks at, as MW holds it — every shape's properties (texturing maps + apply mode, material,
-- alpha flags, vertex colour mode, z-buffer, specular) and every dynamic effect (NiTextureEffect env maps) on the way
-- down. A `DUMP` file beside this one adds it, 20 s after load, before the shots.
local function try(fn) local ok, v = pcall(fn) if ok then return v end return nil end
local function col(c) return c and string.format("(%.2f %.2f %.2f)", c.r, c.g, c.b) or "-" end
-- niDynamicEffectLinkedList: a {data, next} chain
local function effects(list)
    local out, n = {}, list
    while n and #out < 64 do
        local e = try(function() return n.data end)
        if e then table.insert(out, e) end
        n = try(function() return n.next end)
    end
    return out
end
local kMapNames = { "base", "dark", "detail", "gloss", "glow", "bump", "decal0", "decal1", "decal2", "decal3" }

local function dumpNode(o, depth)
    if not o or depth > 24 then return end
    local ind = string.rep("  ", depth)
    local cull = try(function() return o.appCulled end) and " CULLED" or ""
    mwse.log("[orbshot] %s%s '%s' flags=0x%X%s", ind, o.RTTI and o.RTTI.name or "?", o.name or "", o.flags or 0, cull)
    local eff = try(function() return o.effectList end)
    if eff then
        for _, e in ipairs(effects(eff)) do
            mwse.log("[orbshot] %s  EFFECT type=%s on=%s tex=%s", ind, tostring(try(function() return e.type end)),
                     tostring(try(function() return e.enabled end)),
                     tostring(try(function() return e.sourceTexture.fileName end)))
        end
    end
    local tp = try(function() return o.texturingProperty end)
    if tp and try(function() return o.properties end) then
        mwse.log("[orbshot] %s  TEX apply=%s", ind, tostring(try(function() return tp.applyMode end)))
        local maps = try(function() return tp.maps end) or {}
        for i = 1, 10 do
            local m = try(function() return maps[i] end)
            if m then
                mwse.log("[orbshot] %s    %s: %s uv%d clamp=%s", ind, kMapNames[i] or tostring(i),
                         tostring(try(function() return m.texture.fileName end)), try(function() return m.texCoordSet end) or -1,
                         tostring(try(function() return m.clampMode end)))
            end
        end
    end
    local mp = try(function() return o.materialProperty end)
    if mp then
        mwse.log("[orbshot] %s  MAT amb%s dif%s spe%s emi%s a=%.2f shine=%.1f", ind, col(mp.ambient), col(mp.diffuse),
                 col(mp.specular), col(mp.emissive), mp.alpha or -1, mp.shininess or -1)
    end
    local ap = try(function() return o.alphaProperty end)
    if ap then mwse.log("[orbshot] %s  ALPHA flags=0x%X ref=%d", ind, ap.propertyFlags or ap.flags or 0, ap.alphaTestRef or -1) end
    local vp = try(function() return o.vertexColorProperty end)
    if vp then mwse.log("[orbshot] %s  VCOL source=%s lighting=%s", ind, tostring(vp.source), tostring(vp.lighting)) end
    local zp = try(function() return o.zBufferProperty end)
    if zp then mwse.log("[orbshot] %s  ZBUF flags=0x%X", ind, zp.propertyFlags or zp.flags or 0) end
    local sp = try(function() return o:getProperty(ni.propertyType.specular) end)
    if sp then mwse.log("[orbshot] %s  SPEC flags=0x%X", ind, sp.propertyFlags or sp.flags or 0) end
    local d = try(function() return o.data end)
    if d then
        mwse.log("[orbshot] %s  DATA verts=%d uvsets=%d colors=%d skinned=%s", ind, try(function() return d.vertexCount end) or -1,
                 try(function() return d.textureSets end) or -1, try(function() return #d.colors end) or 0,
                 tostring(try(function() return o.skinInstance ~= nil end)))
        -- the LIVE UVs (what MW's controller wrote this frame), first 4 verts: which layout a layer really draws with
        local uvs = try(function() return d.texCoords end)
        if uvs then
            local s = ""
            for i = 1, 4 do
                local t = try(function() return uvs[i] end)
                if t then s = s .. string.format(" (%.3f,%.3f)", t.x, t.y) end
            end
            mwse.log("[orbshot] %s  UV%s", ind, s)
        end
        local uc = try(function() return o.controller end)
        if uc then
            mwse.log("[orbshot] %s  CTRL %s phase=%.2f freq=%.3f", ind, tostring(try(function() return uc.RTTI.name end)),
                     try(function() return uc.phase end) or -1, try(function() return uc.frequency end) or -1)
        end
    end
    local kids = try(function() return o.children end)
    if kids then for _, k in pairs(kids) do dumpNode(k, depth + 1) end end
end

local function dump()
    local eye = tes3.getPlayerEyePosition()
    local dir = tes3.getCameraVector()
    local seen = {}
    for _, off in ipairs({ 0, -0.08, 0.08, 0.04, 0.12, 0.16, 0.24 }) do   -- screen centre and a little above/below (the chest sits high)
        local d = tes3vector3.new(dir.x, dir.y, dir.z + off):normalized()
        local hit = tes3.rayTest({ position = eye, direction = d, ignore = { tes3.player } })
        local ref = hit and hit.reference
        mwse.log("[orbshot] RAY dz=%+.2f ref=%s dist=%.0f node=%s at=(%.0f,%.0f,%.0f)", off, ref and ref.id or "-",
                 hit and hit.distance or -1, tostring(hit and hit.object and hit.object.name),
                 hit and hit.intersection.x or 0, hit and hit.intersection.y or 0, hit and hit.intersection.z or 0)
        if ref and not seen[ref] then
            seen[ref] = true
            mwse.log("[orbshot] DUMP ref=%s obj=%s mesh=%s dist=%.0f hitNode=%s", ref.id, ref.object.id,
                     tostring(ref.object.mesh), hit.distance or -1, tostring(hit.object and hit.object.name))
            dumpNode(ref.sceneNode, 0)
            -- effects attached above the reference (cell / world roots) also reach it
            local p = ref.sceneNode and ref.sceneNode.parent
            while p do
                local eff = try(function() return p.effectList end)
                if eff then
                    for _, e in ipairs(effects(eff)) do
                        mwse.log("[orbshot] ABOVE '%s' EFFECT type=%s tex=%s", p.name or "", tostring(try(function() return e.type end)),
                                 tostring(try(function() return e.sourceTexture.fileName end)))
                    end
                end
                p = p.parent
            end
        end
    end
    -- DUMP_MATCH: a `DUMP` file whose first line is a word also dumps every ref within 600 units whose mesh path
    -- contains it (a small prop the centre ray misses, e.g. "candle").
    local df = io.open(kDir .. "DUMP", "r")
    local match = df and df:read("*l")
    if df then df:close() end
    -- DUMP word "anim": every ref in the cell (any distance) whose scene graph carries a controller, with the object type
    -- and the controller classes — the parts that move without being an activator/actor (spikes save's reactor).
    if match and match:lower() == "anim" then
        local function ctrlNames(n, acc)
            if not n then return end
            local c = try(function() return n.controller end)
            while c do
                local nm = try(function() return c.runTimeTypeInformation.name end) or "?"
                acc[nm] = (acc[nm] or 0) + 1
                c = try(function() return c.nextController end)
            end
            local kids = try(function() return n.children end)
            if kids then for _, k in ipairs(kids) do ctrlNames(k, acc) end end
        end
        for ref in tes3.player.cell:iterateReferences() do
            local acc = {}
            ctrlNames(ref.sceneNode, acc)
            if next(acc) then
                local s = ""
                for k, v in pairs(acc) do s = s .. k .. "x" .. v .. " " end
                mwse.log("[orbshot] ANIM ref=%s type=%s mesh=%s dist=%.0f ctrls=%s", ref.id,
                         tostring(ref.object.objectType), tostring(try(function() return ref.object.mesh end)),
                         ref.position:distance(eye), s)
            end
        end
        match = nil
    end
    -- DUMP word "list:<substr>": every ref in the ACTIVE cells whose mesh contains <substr>, any distance, one line
    -- each (position, rotation, distance, view-depth) — the layout around the eye without a full tree per ref.
    if match and match:lower():sub(1, 5) == "list:" then
        local sub = match:lower():sub(6)
        mwse.log("[orbshot] LIST eye=(%.0f,%.0f,%.0f) dir=(%.3f,%.3f,%.3f)", eye.x, eye.y, eye.z, dir.x, dir.y, dir.z)
        for _, cell in ipairs(tes3.getActiveCells()) do
            for ref in cell:iterateReferences() do
                local mesh = try(function() return ref.object.mesh end)
                if mesh and mesh:lower():find(sub, 1, true) then
                    local p = ref.position
                    local v = p - eye
                    mwse.log("[orbshot] LIST ref=%s mesh=%s pos=(%.0f,%.0f,%.0f) rotZ=%.3f scale=%.2f dist=%.0f depth=%.0f",
                             ref.id, mesh, p.x, p.y, p.z, ref.orientation.z, ref.scale, v:length(), v:dot(dir))
                end
            end
        end
        match = nil
    end
    if match and #match > 0 then
        match = match:lower()
        for ref in tes3.player.cell:iterateReferences() do
            local mesh = try(function() return ref.object.mesh end)
            if mesh and not seen[ref] and mesh:lower():find(match, 1, true)
               and ref.position:distance(eye) < 600 then
                seen[ref] = true
                mwse.log("[orbshot] DUMP ref=%s obj=%s mesh=%s dist=%.0f (match '%s')", ref.id, ref.object.id, mesh,
                         ref.position:distance(eye), match)
                dumpNode(ref.sceneNode, 0)
            end
        end
    end
    mwse.log("[orbshot] DUMP done")
end

-- DOOR: a `DOOR` file beside this one walks through the nearest door 8 s after load (tes3.positionCell to its
-- destination, the same cell change a door makes), then shoots in the NEW cell: a burst of forge-only shots
-- (hdrdump\orbshot_burst_N.png, catches a per-frame flicker) and the usual pairs. For bugs that a direct save
-- load does not show (orb flicker save, 2026-12-07: only after entering through the door).
-- BURST: a `BURST` file whose first line is "<count> <interval s>" (e.g. "40 0.1") overrides the burst's 12 x 0.15 s,
-- to film motion over a longer window (periodic shadow jump, 2026-12-07). The burst always starts 8 s after load.
local kBurstN, kBurstDt = 12, 0.15
do
    local bf = io.open(kDir .. "BURST", "r")
    if bf then
        local n, dt = (bf:read("*l") or ""):match("(%d+)%s+([%d%.]+)")
        bf:close()
        kBurstN, kBurstDt = tonumber(n) or kBurstN, tonumber(dt) or kBurstDt
    end
end
-- HEADLOG: a `HEADLOG` file beside this one logs, every frame of the burst, the 3rd-person body's head bone and the
-- camera (world units) plus the playing animation groups: tells an idle fidget of the body from a stale shadow pose.
local headLogOn = false
do
    local hf = io.open(kDir .. "HEADLOG", "r")
    if hf then
        hf:close()
        event.register(tes3.event.enterFrame, function()
            if not headLogOn then return end
            local node = tes3.player and tes3.player.sceneNode
            local head = node and node:getObjectByName("Bip01 Head")
            local cam = tes3.getCameraPosition()
            local g = { tes3.getAnimationGroups({ reference = tes3.player }) }
            if head then
                local h = head.worldTransform.translation
                mwse.log("[orbshot] head t=%.3f head=(%.1f,%.1f,%.1f) cam=(%.1f,%.1f,%.1f) d=(%.1f,%.1f,%.1f) grp=%s/%s/%s",
                    os.clock(), h.x, h.y, h.z, cam.x, cam.y, cam.z, h.x - cam.x, h.y - cam.y, h.z - cam.z,
                    tostring(g[1]), tostring(g[2]), tostring(g[3]))
            end
        end)
    end
end
local function burst(i, n)
    n = (n == 12) and kBurstN or n
    headLogOn = i <= n
    if i > n then return end
    shot("burst_" .. i)
    timer.start({ type = timer.real, duration = kBurstDt, callback = function() burst(i + 1, n) end })
end

local doorArmed = false
event.register(tes3.event.cellChanged, function(e)
    if not doorArmed then return end
    doorArmed = false
    mwse.log("[orbshot] DOOR arrived in %s", tostring(e.cell and e.cell.id))
    -- MWBURST: the burst is of MW's OWN frames (seam off from 4 s to the end of the burst), to see what MW shows
    -- at a moment a Forge burst caught. The animation phase is fixed by the load, so the two runs line up.
    local mb = io.open(kDir .. "MWBURST", "r")
    if mb then
        mb:close()
        timer.start({ type = timer.real, duration = 4, callback = seam })
        timer.start({ type = timer.real, duration = 8, callback = function() burst(1, 12) end })
        timer.start({ type = timer.real, duration = 14, callback = seam })
    else
        timer.start({ type = timer.real, duration = 8, callback = function() burst(1, 12) end })
    end
    timer.start({ type = timer.real, duration = kWarm, callback = function() run(1) end })
end)

local function walkDoor()
    local eye = tes3.getPlayerEyePosition()
    local best, bestD
    for ref in tes3.player.cell:iterateReferences(tes3.objectType.door) do
        local dest = try(function() return ref.destination end)
        if dest then
            local d = ref.position:distance(eye)
            if not bestD or d < bestD then best, bestD = ref, d end
        end
    end
    if not best then mwse.log("[orbshot] DOOR: no door with a destination in this cell") return end
    local dest = best.destination
    mwse.log("[orbshot] DOOR %s dist=%.0f -> %s", best.id, bestD, tostring(dest.cell and dest.cell.id))
    doorArmed = true
    tes3.positionCell({ cell = dest.cell, position = dest.marker.position, orientation = dest.marker.orientation })
end

-- OPENDOOR: an `OPENDOOR` file beside this one makes the player activate the nearest door WITHOUT a destination
-- (a swinging door) 8 s after load, again at 12 s (close) and at 16 s (open), logging the door's yaw every frame:
-- for a shadow that jitters only while a door opens (door save, 2026-12-07).
local openDoorRef, openDoorT0 = nil, 0
local function nearestSwingDoor()
    local eye = tes3.getPlayerEyePosition()
    local best, bestD
    for ref in tes3.player.cell:iterateReferences(tes3.objectType.door) do
        local dest = try(function() return ref.destination end)
        if not dest then
            local d = ref.position:distance(eye)
            if not bestD or d < bestD then best, bestD = ref, d end
        end
    end
    return best, bestD
end
local function activateDoor(tag)
    if not openDoorRef then
        local d
        openDoorRef, d = nearestSwingDoor()
        if not openDoorRef then mwse.log("[orbshot] OPENDOOR: no swinging door in this cell") return end
        mwse.log("[orbshot] OPENDOOR %s dist=%.0f pos=(%.0f,%.0f,%.0f)", openDoorRef.id, d,
            openDoorRef.position.x, openDoorRef.position.y, openDoorRef.position.z)
        openDoorT0 = os.clock()
        event.register(tes3.event.enterFrame, function()
            if os.clock() - openDoorT0 > 12 then return end
            local o = openDoorRef.orientation
            mwse.log("[orbshot] door t=%.3f yaw=%.4f", os.clock() - openDoorT0, o.z)
        end)
    end
    mwse.log("[orbshot] OPENDOOR %s at t=%.3f", tag, os.clock() - openDoorT0)
    tes3.player:activate(openDoorRef)
end

-- APPROACH: an `APPROACH` file whose first line is a mesh substring (e.g. "lightanimated") walks the camera toward
-- that ref's AttachLight node (the orb itself, which rides a path) in steps, facing it, with a forge/mw pair per
-- step: hdrdump\orbshot_{forge,mw}_d<dist>.png. Frozen per pair. For a look that changes
-- with distance (orb, 12-07: "brighter from a distance, getting closer it dims").
local kApproach = { 800, 500, 300, 180, 100 }
local function findOrb(match)
    -- The match NEAREST the eye: a common mesh (light_de_lantern, hundreds of refs) must pick the one the
    -- save frames, not the first one some loaded cell happens to list.
    local eye = tes3.getPlayerEyePosition()
    local bestRef, bestNode, bestD = nil, nil, math.huge
    for _, cell in ipairs(tes3.getActiveCells()) do   -- every loaded cell: the target may stand next door
        for ref in cell:iterateReferences() do
            local mesh = try(function() return ref.object.mesh end)
            if mesh and mesh:lower():find(match, 1, true) and ref.sceneNode then
                local d = ref.position:distance(eye)
                if d < bestD then
                    bestD = d
                    bestRef = ref
                    bestNode = try(function() return ref.sceneNode:getObjectByName("AttachLight") end) or ref.sceneNode
                end
            end
        end
    end
    return bestRef, bestNode
end
-- FLY-IN: APPROACH first line "@flyin" = no target mesh. The camera backs off from the save's eye along its own
-- HORIZONTAL view direction by each distance (line 2, e.g. "40000 20000 8000 0"), keeping the save's pitch, yaw and
-- height, and steps in, shooting forge_d<dist> at each. The last step (0) is the save's own view, reached from afar:
-- for state that only goes wrong after arriving (docks bottomlights 12-19: fresh load lit, flown-in dark).
local function flyin()
    local eye0 = tes3.getPlayerEyePosition():copy()
    local pos0 = tes3.player.position:copy()
    local ori0 = tes3.player.orientation:copy()
    local yaw = ori0.z
    local back = tes3vector3.new(-math.sin(yaw), -math.cos(yaw), 0)
    local function step(i)
        if i > #kApproach then freeze(false) mwse.log("[orbshot] DONE") return end
        local d = kApproach[i]
        tes3.player.position = pos0 + back * d
        tes3.player.orientation = ori0:copy()
        mwse.log("[orbshot] FLYIN d=%d eye=(%.0f,%.0f,%.0f)", d, eye0.x + back.x * d, eye0.y + back.y * d, eye0.z)
        timer.start({ type = timer.real, duration = 8, callback = function()
            tes3.player.orientation = ori0:copy()
            freeze(true)
            timer.start({ type = timer.real, duration = 0.5, callback = function()
                shot("forge_d" .. d)
                timer.start({ type = timer.real, duration = 1, callback = function()
                    freeze(false)
                    step(i + 1)
                end })
            end })
        end })
    end
    step(1)
end
local kApproachHold = false   -- APPROACH line 3 "hold": place at each distance and stay (timing runs: no shots, no seam)
local function approach(match)
    local ref, node = findOrb(match)
    if not ref then mwse.log("[orbshot] APPROACH: no ref matching '%s'", match) return end
    local eye0 = tes3.getPlayerEyePosition()
    -- A step beyond 2048 u aims at the position read HERE: that far out the player crosses cells and MW may unload
    -- the target's cell (its node gone). Short steps re-read the node, as the orb on its path needs.
    local orb0 = node.worldTransform.translation:copy()
    -- FREEZE file: hold the freeze for the WHOLE walk, so every distance frames the same instant (an animated
    -- model's layout compared across the handover: glowplanets, 12-17). Without it each pair freezes on its own.
    local holdFreeze = false
    do
        local ff = io.open(kDir .. "FREEZE", "r")
        if ff then ff:close() holdFreeze = true freeze(true) end
    end
    local function place(d)
        local orb = (d > 2048) and orb0:copy() or node.worldTransform.translation:copy()
        local dir = (orb - eye0)
        dir.z = 0
        dir = dir:normalized()
        local eyeH = tes3.getPlayerEyePosition().z - tes3.player.position.z
        local eye = orb - dir * d
        eye.z = eye0.z
        tes3.player.position = tes3vector3.new(eye.x, eye.y, eye.z - eyeH)
        local to = orb - eye
        local yaw = math.atan2(to.x, to.y)
        local pitch = -math.atan2(to.z, math.sqrt(to.x * to.x + to.y * to.y))
        tes3.player.orientation = tes3vector3.new(pitch, 0, yaw)
        mwse.log("[orbshot] APPROACH d=%d orb=(%.0f,%.0f,%.0f) eye=(%.0f,%.0f,%.0f)", d, orb.x, orb.y, orb.z, eye.x, eye.y, eye.z)
    end
    -- Placed, then 6 s of LIVE time for the exposure to settle on that view; then re-aimed at the orb (it rides a
    -- path) and frozen for the pair, so MW and Forge frame the same state. Unfrozen again before the next step.
    local function step(i)
        if i > #kApproach then freeze(false) mwse.log("[orbshot] DONE") return end
        local d = kApproach[i]
        place(d)
        if kApproachHold then
            -- Timing arm: no shots, no seam toggle (a seam toggle re-warms the host), no freeze. Re-aim after the
            -- settle, then the next distance after kHoldSeconds (the last one stays for the rest of the run).
            timer.start({ type = timer.real, duration = 6, callback = function()
                place(d)
                mwse.log("[orbshot] APPROACH HOLD d=%d", d)
                if i < #kApproach then
                    timer.start({ type = timer.real, duration = 30, callback = function() step(i + 1) end })
                end
            end })
            return
        end
        timer.start({ type = timer.real, duration = 6, callback = function()
          place(d)
          freeze(true)
          timer.start({ type = timer.real, duration = 0.5, callback = function()
            shot("forge_d" .. d)
            if kNoMw then
                timer.start({ type = timer.real, duration = 1, callback = function()
                    if not holdFreeze then freeze(false) end
                    step(i + 1)
                end })
                return
            end
            timer.start({ type = timer.real, duration = 1, callback = function()
                seam()
                timer.start({ type = timer.real, duration = kSeamWait, callback = function()
                    shot("mw_d" .. d)
                    timer.start({ type = timer.real, duration = 1, callback = function()
                        seam()
                        if not holdFreeze then freeze(false) end
                        timer.start({ type = timer.real, duration = kBackWait, callback = function() step(i + 1) end })
                    end })
                end })
            end })
          end })
        end })
    end
    step(1)
end

-- NPCLIGHT: an `NPCLIGHT` file beside this one logs, once a second, how many rendered frames (enterFrame) moved the
-- AttachLight node of the nearest NPC carrying a light, vs frames it held still (NPC torch shadow jitter, 2026-12-07:
-- MGE's light walk sees it move on only half the frames — is that MW's own update rate?).
do
    local nf = io.open(kDir .. "NPCLIGHT", "r")
    if nf then
        nf:close()
        local node, prev, frames, stalls, t0, simPrev, simStalls = nil, nil, 0, 0, 0, nil, 0
        event.register(tes3.event.enterFrame, function()
            if not tes3.player then return end
            if not node or not node.parent then
                node, prev = nil, nil
                local best
                for ref in tes3.player.cell:iterateReferences(tes3.objectType.npc) do
                    local al = ref.sceneNode and ref.sceneNode:getObjectByName("AttachLight")
                    if al and al.children and #al.children > 0 then
                        local d = ref.position:distance(tes3.player.position)
                        if not best or d < best then best, node = d, al end
                    end
                end
                if not node then return end
            end
            local p = node.worldTransform.translation:copy()
            if prev then
                frames = frames + 1
                if p == prev then stalls = stalls + 1 end
            end
            prev = p
            if os.clock() - t0 >= 1 then
                if frames > 0 then mwse.log("[orbshot] npclight 1s: frames=%d stalls=%d", frames, stalls) end
                t0, frames, stalls = os.clock(), 0, 0
            end
        end)
    end
end

-- HIDE: a `HIDE` file whose lines are "<mesh substr> <texture substr>" (e.g. "gg_fence fence_01") app-culls, on every
-- ref in the active cells whose mesh matches, each shape whose base texture matches — in MW's own scene graph, so
-- MW and Forge both show the other layers alone (one scrolling layer at a time, ghostfence 2026-12-17). Applied 3 s
-- after load and again every 2 s (cells that load later, and either NightDaySwitch child).
do
    local hf = io.open(kDir .. "HIDE", "r")
    if hf then
        local rules = {}
        for line in hf:lines() do
            local m, t = line:lower():match("^%s*(%S+)%s+(%S+)")
            if m then table.insert(rules, { m, t }) end
        end
        hf:close()
        local function hideIn(o, tex, n)
            if not o then return n end
            local tp = try(function() return o.texturingProperty end)
            local fn = tp and try(function() return tp.maps[1].texture.fileName end)
            if fn and fn:lower():find(tex, 1, true) and not o.appCulled then
                o.appCulled = true
                n = n + 1
            end
            local kids = try(function() return o.children end)
            if kids then for _, k in pairs(kids) do n = hideIn(k, tex, n) end end
            return n
        end
        local function apply()
            local n = 0
            for _, cell in ipairs(tes3.getActiveCells()) do
                for ref in cell:iterateReferences() do
                    local mesh = try(function() return ref.object.mesh end)
                    for _, r in ipairs(rules) do
                        if mesh and mesh:lower():find(r[1], 1, true) then n = hideIn(ref.sceneNode, r[2], n) end
                    end
                end
            end
            if n > 0 then mwse.log("[orbshot] HIDE culled %d shapes", n) end
        end
        event.register(tes3.event.loaded, function()
            timer.start({ type = timer.real, duration = 3, iterations = -1, callback = apply })
        end)
    end
end

-- DRIFT: a `DRIFT` file logs, every 0.5 s from 3 s to 23 s after load, MW's simulation time, the LIVE first UV of the
-- shape at the crosshair and its UV controller's phase/frequency, flipping the seam (F11) at 7, 13 and 19 s. MW's key
-- time follows from the live UV; the host's from simT*freq + phase — so a drift across a toggle shows as a jump in
-- their difference (F11 scroll drift, ghostfence 2026-12-17). Not frozen. Lines: [orbshot] DRIFT.
do
    local dfh = io.open(kDir .. "DRIFT", "r")
    if dfh then
        dfh:close()
        local shape
        local function simT()
            return try(function() return mwse.memory.readValue({ address = 0x7C6708, as = "float" }) end)
                or try(function() return tes3.getSimulationTimestamp() end) or -1
        end
        local function sample(i)
            if not shape then
                local hit = tes3.rayTest({ position = tes3.getPlayerEyePosition(), direction = tes3.getCameraVector(),
                                           ignore = { tes3.player } })
                shape = hit and hit.object
                mwse.log("[orbshot] DRIFT shape=%s ref=%s", tostring(shape and shape.name),
                         tostring(hit and hit.reference and hit.reference.id))
            end
            local uv = shape and try(function() return shape.data.texCoords[1] end)
            local c = shape and try(function() return shape.controller end)
            mwse.log("[orbshot] DRIFT i=%d clock=%.3f simT=%.4f uv0=(%.4f,%.4f) phase=%.3f freq=%.4f", i, os.clock(), simT(),
                     uv and uv.x or -9, uv and uv.y or -9, c and try(function() return c.phase end) or -9,
                     c and try(function() return c.frequency end) or -9)
            if i == 8 or i == 20 or i == 32 then seam() end
            if i < 40 then timer.start({ type = timer.real, duration = 0.5, callback = function() sample(i + 1) end }) end
        end
        event.register(tes3.event.loaded, function()
            timer.start({ type = timer.real, duration = 3, callback = function() sample(0) end })
        end)
    end
end

event.register(tes3.event.loaded, function()
    local ap = io.open(kDir .. "APPROACH", "r")
    if ap then
        local match = (ap:read("*l") or ""):lower()
        -- optional second line: the distances, e.g. "9000 6000" (far = distant land, then near)
        local dl = ap:read("*l")
        if dl and dl:find("%d") then
            kApproach = {}
            for n in dl:gmatch("%d+") do table.insert(kApproach, tonumber(n)) end
        end
        local hl = ap:read("*l")
        kApproachHold = (hl ~= nil and hl:lower():find("hold", 1, true) ~= nil)
        ap:close()
        mwse.log("[orbshot] ARMED (APPROACH '%s')", match)
        timer.start({ type = timer.real, duration = 15, callback = function()
            local ok, err = pcall((match == "@flyin") and flyin or approach, match)
            if not ok then mwse.log("[orbshot] APPROACH failed: %s", tostring(err)) end
        end })
        return
    end
    local od = io.open(kDir .. "OPENDOOR", "r")
    if od then
        od:close()
        mwse.log("[orbshot] ARMED (OPENDOOR): open at 8 s, close at 12 s, open at 16 s")
        for _, step in ipairs({ { 8, "open" }, { 12, "close" }, { 16, "open" } }) do
            timer.start({ type = timer.real, duration = step[1], callback = function()
                local ok, err = pcall(activateDoor, step[2])
                if not ok then mwse.log("[orbshot] OPENDOOR failed: %s", tostring(err)) end
            end })
        end
        return
    end
    local dr = io.open(kDir .. "DOOR", "r")
    if dr then
        dr:close()
        mwse.log("[orbshot] ARMED (DOOR): walking through the nearest door in 8 s")
        timer.start({ type = timer.real, duration = 8, callback = function()
            local ok, err = pcall(walkDoor)
            if not ok then mwse.log("[orbshot] DOOR failed: %s", tostring(err)) end
        end })
        return
    end
    mwse.log("[orbshot] ARMED: %d pairs in %d s", kPairs, kWarm)
    -- POV: a `POV` file beside this one switches to 3rd person at 3 s and back to 1st at 5 s, before the burst at 8 s
    -- (carried-candle shadow swing, 2026-12-07: only after a view switch or a door).
    local pv = io.open(kDir .. "POV", "r")
    if pv then
        local stay3 = (pv:read("*l") or ""):match("^3") ~= nil   -- "3" on the first line: stay in 3rd person
        pv:close()
        timer.start({ type = timer.real, duration = 3, callback = function()
            mwse.log("[orbshot] POV -> 3rd (%s)", tostring(pcall(tes3.force3rdPerson)))
        end })
        if not stay3 then
            timer.start({ type = timer.real, duration = 5, callback = function()
                mwse.log("[orbshot] POV -> 1st (%s)", tostring(pcall(tes3.force1stPerson)))
            end })
        end
    end
    -- MWBURST: the burst is of MW's OWN frames (seam off from 4 s to the end of the burst), to see what MW shows
    -- at a moment a Forge burst caught. The animation phase is fixed by the load, so the two runs line up.
    local mb = io.open(kDir .. "MWBURST", "r")
    if mb then
        mb:close()
        timer.start({ type = timer.real, duration = 4, callback = seam })
        timer.start({ type = timer.real, duration = 8, callback = function() burst(1, 12) end })
        timer.start({ type = timer.real, duration = 14, callback = seam })
    else
        timer.start({ type = timer.real, duration = 8, callback = function() burst(1, 12) end })
    end
    -- VISTA: a `VISTA` file whose first line is "<height> <hour>" (e.g. "4000 23") lifts the player that far above
    -- where the save stands, levels the pitch (keeps the yaw) and sets the game hour, 3 s after load, so the usual
    -- pairs shoot the night horizon from a height (distant-light glows, 12-17: they fade in only past 4 cells).
    local vf = io.open(kDir .. "VISTA", "r")
    if vf then
        local line = vf:read("*l") or ""
        vf:close()
        local h, hr = line:match("([%d%.]+)%s+([%d%.]+)")
        h, hr = tonumber(h) or 4000, tonumber(hr) or 23
        timer.start({ type = timer.real, duration = 3, callback = function()
            tes3.worldController.hour.value = hr
            local p = tes3.player.position
            local hold = tes3vector3.new(p.x, p.y, p.z + h)
            tes3.player.position = hold:copy()
            local o = tes3.player.orientation
            tes3.player.orientation = tes3vector3.new(0, o.y, o.z)
            event.register(tes3.event.simulate, function()   -- hold it there: no fall during the warm-up
                tes3.player.position = hold:copy()
                if tes3.mobilePlayer then tes3.mobilePlayer.velocity = tes3vector3.new(0, 0, 0) end
            end)
            mwse.log("[orbshot] VISTA +%d u, hour %.1f", h, hr)
        end })
    end
    local df = io.open(kDir .. "DUMP", "r")
    if df then
        df:close()
        timer.start({ type = timer.real, duration = 20, callback = function()
            local ok, err = pcall(dump)
            if not ok then mwse.log("[orbshot] DUMP failed: %s", tostring(err)) end
        end })
    end
    timer.start({ type = timer.real, duration = kWarm, callback = function() run(1) end })
end)
