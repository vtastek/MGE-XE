-- Auto Walk (dev aid: cell-border crossings for the texture prefetch / eviction work,
-- tasks/forge-pipeline-depth.md "Fast-turn fps drop")
--
-- WHY: a grid move is the one event the load-and-turn harness never produces. Crossing a border
-- slides MW's 3x3 active grid, loads a row of cells ahead and drops one behind, and every texture
-- system keyed on the grid reacts at once: the prefetch rescans and re-pins, the eviction releases
-- what only the dropped row used, the geometry cache evicts by cell. Nobody walks a minimized game,
-- so this does.
--
-- WHAT: on load, waits `delay` real seconds, then glides the player `distance` units along
-- `heading` at `speed` units/s, then holds still for `settle` seconds. The glide writes the
-- position every simulate frame and follows the landscape with a downward ray (never below sea
-- level), so it is not stopped by collision and does not fall. The camera faces the way it walks.
--
-- Ground truth, as in AutoTurn360: every cell MW actually entered is logged from the cellChanged
-- event, and a glide whose position MW did not take is reported (`writes-ignored`), so a run that
-- never crossed a border says so.
--
-- CONFIG (Data Files/MWSE/config/AutoWalk.json) — written by mgeHost64/forge-walk-run.sh, removed on
-- exit:
--   enabled   false = never registers a per-frame handler. DEFAULT OFF: it takes the controls away.
--   delay     real seconds after `loaded` before the walk starts (let the post-load work finish).
--   speed     units per simulated second. A cell is 8192 units; MW running is ~300-500.
--   distance  total units to glide. 24576 = three cells, i.e. at least two border crossings.
--   heading   degrees (0 = north, 90 = east, MW's facing convention); negative = the current facing.
--   settle    real seconds to hold still afterwards. Longer than 600 frames (the stale-texture
--             eviction age) so a release of anything still in the grid would show in the log.
--   fly       true = keep the save's camera (pitch included) and glide along its 3D view direction,
--             instead of following the ground and facing the walk; `heading` is ignored. Stops 1000
--             units above the ground. For a save that looks down on a town from above: the town
--             crosses MW's near reach the way it does when the player flies down to it.
--   z         fly only: start altitude instead of the save's (absent = the save's).
--   pitch     fly only: degrees below the horizon to look and glide along, with `heading`, instead
--             of the save's camera (absent = the save's camera).
--   route     [[x, y], ...] waypoints walked in turn, in place of `heading` and `distance`.
--   keepFacing true = the walk never turns the player: route legs strafe with the save's facing (probe GI camera tests);
--              in the interior timeline the 360 ends on the save's facing and `out` strafes along `heading`.
--   holdZ     true = keep the start altitude instead of following the ground (a high-altitude camera walked backwards).
--
-- INTERIOR TIMELINE (tasks/forge-gi.md, interior ramp): the same path every arm, so a convergence run
-- can be read while moving. From `loaded`: parked `delay` real seconds -> a 360 in place over `turnTime`
-- -> straight out along the facing at `speed`, following the floor (down ray on the object root; over
-- a pit it holds its height), stopping at a wall ray < 100 units or `distance` -> straight back, the facing kept, so the
-- run ends on the pose it began with -> parked `settle` seconds. Noclip + flying as pgiwalk, because a
-- bare position write does not hold.
--   interior   true = run this timeline. Refuses an exterior (no floor rule there).
--   levelView  true = pitch 0 from `loaded`, held every frame. For a save that looks at the floor.
--   levelPitch degrees held by levelView instead of 0 (harness level=N for N other than 0 / 1).
--   turnTime   seconds for the 360; 0 = no turn.
--   back       false = stay at the far end: parks the eye at a truth site `distance` along the walk.
--   activate   seconds; > 0 = every that many seconds after `delay`, activate the door the player faces, else the nearest
--              door within 400 units. LOAD doors (a destination) never: the run must stay in its cell. A swinging door
--              while parked (the DDGI voxel cache's carving, tasks/forge-gi.md).

local defaults = {
    enabled = false,
    delay = 12.0,
    speed = 600.0,
    distance = 24576.0,
    heading = -1.0,
    settle = 20.0,
    fly = false,
    interior = false,
    levelView = false,
    turnTime = 6.0,
    back = true,
    activate = 0.0,
}

local cfg = mwse.loadConfig("AutoWalk", defaults)
local kCell = 8192.0

local function log(fmt, ...)
    mwse.log("[autowalk] " .. fmt, ...)
end

local walking = false
local walked = 0.0        -- units covered
local simTime = 0.0
local startPos = nil
local dirX, dirY, dirZ, heading = 0.0, 0.0, 0.0, 0.0
local lastZ = 0.0
local nextMark = 0.0
local wroteBad = 0
local crossings = 0
local landV   -- cfg.land: the speed left
local legAt, legEnd, walkedBase = 1, 0.0, 0.0   -- cfg.route: next waypoint, where this leg ends, where it began

local function gridOf(x, y)
    return math.floor(x / kCell), math.floor(y / kCell)
end

local function groundZ(x, y)
    local hit = tes3.rayTest({
        position = tes3vector3.new(x, y, 40000),
        direction = tes3vector3.new(0, 0, -1),
        root = tes3.game.worldLandscapeRoot,
        maxDistance = 80000,
    })
    if hit and hit.intersection then
        lastZ = math.max(hit.intersection.z, 0.0)
    end
    return lastZ   -- no land under the ray (cell not loaded yet): hold the last height
end

local onSimulate
local spinT = nil
local handDll, handYaw = nil, 0.0

local function finish()
    if not walking then return end
    walking = false
    event.unregister("simulate", onSimulate)
    local p = tes3.player.position
    local gx, gy = gridOf(p.x, p.y)
    log("WALK DONE: %.0f units in %.2fs sim | now grid (%d,%d) | cell changes=%d | writes-ignored=%d",
        walked, simTime, gx, gy, crossings, wroteBad)
    if crossings == 0 then
        log("!! MW reported no cell change - this run did not cross a border")
    end
    if wroteBad > 0 then
        log("!! the engine did NOT take %d position writes", wroteBad)
    end
    timer.start({
        type = timer.real, duration = cfg.settle, iterations = 1,
        callback = function()
            log("SETTLED: %.1fs after the walk", cfg.settle)
        end,
    })
end

-- ROUTE: the next leg once this one is covered. The leg's own distance is cut from the walk's total.
-- A waypoint's optional third value is an absolute z (holdZ only): the leg climbs or sinks to it.
local function nextLeg(x, y, z)
    while legAt <= #cfg.route do
        local w = cfg.route[legAt]
        local dx, dy = w[1] - x, w[2] - y
        local dz = (cfg.holdZ and w[3]) and (w[3] - z) or 0.0
        local d = math.sqrt(dx * dx + dy * dy + dz * dz)
        legAt = legAt + 1
        if d > 1.0 then
            startPos.x, startPos.y, startPos.z = x, y, z
            walkedBase = walked
            dirX, dirY, dirZ = dx / d, dy / d, dz / d
            if dx * dx + dy * dy > 1.0 then heading = math.atan2(dx, dy) end
            legEnd = walked + d
            log("leg %d: to (%.0f, %.0f, %.0f), %.0f units", legAt - 2, w[1], w[2], z + dz, d)
            return
        end
    end
    cfg.distance = walked
end

onSimulate = function(e)
    if not walking then return end
    simTime = simTime + e.delta
    walked = math.min(walked + cfg.speed * e.delta, cfg.distance)
    if cfg.route and walked >= legEnd then
        walked = legEnd
        nextLeg(startPos.x + dirX * (legEnd - walkedBase), startPos.y + dirY * (legEnd - walkedBase),
                startPos.z + dirZ * (legEnd - walkedBase))
    end
    local x = startPos.x + dirX * (walked - walkedBase)
    local y = startPos.y + dirY * (walked - walkedBase)
    local z = groundZ(x, y)
    if cfg.land then   -- fly on from wherever the player IS (the high camera moves them), down to cfg.land above the ground, there stop at once, as MW does
        local p = landV and tes3.player.position or startPos   -- (lifted to its height first)
        landV = landV or cfg.speed
        if p.z - groundZ(p.x, p.y) < cfg.land then landV = math.max(0, landV - cfg.speed * e.delta / 0.02) end
        local d = landV * e.delta
        if cfg.eight and cfg.eight > 0 then   -- a level figure 8 first: a circle of this radius to the right, one to the left; then the dive
            local round = walked / (2 * math.pi * cfg.eight)
            local dive = round >= 2
            if not dive then heading = heading + (round < 1 and 1 or -1) * d / cfg.eight end
            local p1 = dive and math.rad(cfg.pitch) or 0.0
            dirX, dirY, dirZ = math.sin(heading) * math.cos(p1), math.cos(heading) * math.cos(p1), -math.sin(p1)
            tes3.player.orientation = tes3vector3.new(math.rad(cfg.pitch), 0, heading)
        end
        tes3.player.position = tes3vector3.new(p.x + dirX * d, p.y + dirY * d, p.z + dirZ * d)
        if walked >= cfg.distance then finish() end
        return
    end
    if cfg.fly then
        local fz = startPos.z + dirZ * walked
        if fz < z + 1000.0 then
            log("fly: 1000 units above the ground at %.0f units - stopping", walked)
            cfg.distance = walked
        end
        z = math.max(fz, z + 1000.0)
        if cfg.spin and cfg.spin < 0 then   -- the test hand of mgedinput.cpp (MGE_MOUSE_SYN=1), read as MW reads the mouse
            if not handDll then
                local ffi = require("ffi")
                ffi.cdef("int MGETestMouseRead();")
                handDll = ffi.load("mgecore.dll")
            end
            handYaw = handYaw + 0.0025 * handDll.MGETestMouseRead()
            tes3.player.orientation = tes3vector3.new(math.rad(cfg.pitch), 0, heading + handYaw)
        elseif cfg.pitch then
            spinT = spinT or os.clock()   -- real time: the mouse goes on while MW is stopped
            tes3.player.orientation = tes3vector3.new(math.rad(cfg.pitch), 0, heading + math.rad((cfg.spin or 0) * (os.clock() - spinT)))
        end
    end
    if cfg.holdZ then z = cfg.route and (startPos.z + dirZ * (walked - walkedBase)) or startPos.z end
    tes3.player.position = tes3vector3.new(x, y, z)
    if not cfg.fly and not cfg.keepFacing then
        tes3.player.orientation = tes3vector3.new(0, 0, heading)
    end

    local got = tes3.player.position
    if math.abs(got.x - x) > 1.0 or math.abs(got.y - y) > 1.0 then
        wroteBad = wroteBad + 1
    end
    if walked >= nextMark then
        local gx, gy = gridOf(x, y)
        log("at %6.0f units (sim %.1fs): pos (%.0f, %.0f, %.0f) grid (%d,%d)", walked, simTime, x, y, z, gx, gy)
        nextMark = nextMark + kCell / 4
    end
    if walked >= cfg.distance then finish() end
end

local function onCellChanged(e)
    if not walking then return end
    crossings = crossings + 1
    local c = e.cell
    log("CELL CHANGED #%d at %.0f units (sim %.1fs): -> %s (%s,%s)", crossings, walked, simTime,
        c and c.editorName or "?", c and tostring(c.gridX) or "?", c and tostring(c.gridY) or "?")
end

local function beginWalk()
    if tes3.player.cell.isInterior and not cfg.route then   -- a route walks anywhere (probe GI strafe tests)
        log("!! player is in an interior - nothing to walk across")
        return
    end
    startPos = tes3.player.position:copy()
    heading = cfg.heading >= 0 and math.rad(cfg.heading) or tes3.mobilePlayer.facing
    -- MW facing: 0 = +Y (north), increasing clockwise, so east (+X) is pi/2.
    dirX, dirY, dirZ = math.sin(heading), math.cos(heading), 0.0
    if cfg.fly and cfg.pitch then
        local p = math.rad(cfg.pitch)
        dirX, dirY, dirZ = math.sin(heading) * math.cos(p), math.cos(heading) * math.cos(p), -math.sin(p)
        if cfg.z then startPos.z = cfg.z end
        log("fly: heading %.1f pitch %.1f from z %.0f", math.deg(heading) % 360, cfg.pitch, startPos.z)
    elseif cfg.fly then
        local v = tes3.getCameraVector()
        dirX, dirY, dirZ = v.x, v.y, v.z
        heading = math.atan2(v.x, v.y)
        if cfg.z then startPos.z = cfg.z end
        log("fly: camera vector (%.3f, %.3f, %.3f)", v.x, v.y, v.z)
    end
    lastZ = startPos.z
    if cfg.fly or cfg.holdZ then
        -- A bare position write does not hold against the player's own update (gridwalk, 2026-09-19).
        tes3.mobilePlayer.movementCollision = false
        tes3.mobilePlayer.isFlying = true
    end
    walked, simTime, nextMark, wroteBad, crossings = 0.0, 0.0, 0.0, 0, 0
    if cfg.route then
        cfg.distance = 1.0e9
        legAt, walkedBase = 1, 0.0
        nextLeg(startPos.x, startPos.y, startPos.z)
    end
    local gx, gy = gridOf(startPos.x, startPos.y)
    log("WALK START: %.0f units at %.0f u/s, heading %.1f deg, from (%.0f, %.0f, %.0f) grid (%d,%d)%s",
        cfg.distance, cfg.speed, math.deg(heading) % 360, startPos.x, startPos.y, startPos.z, gx, gy,
        cfg.fly and " FLYING" or "")
    walking = true
    event.register("simulate", onSimulate)
end

-- INTERIOR TIMELINE. One simulate handler holds the pose every frame, from `loaded` to the end of the run.
local kEyeUp = 110.0       -- feet to eye, for the wall ray
local kFloorUp = 64.0      -- the floor ray starts here, so a stair riser is not missed
local kWallStop = 100.0
local kDropHold = 256.0    -- a floor this far below the eye's own is a pit, not a stair
local kTau = 2.0 * math.pi

local iv = nil             -- { phase, frame, phaseT, x0, y0, z, floorOfs, head, dist, far, nextTurn }

local function ivCam()
    local v = tes3.getCameraVector()
    return v and string.format("cam (%.3f, %.3f, %.3f)", v.x, v.y, v.z) or "cam ?"
end

local function ivEnter(name)
    iv.phase, iv.phaseT = name, 0.0
    local p = tes3.player.position
    log("PHASE %s: frame %d pos (%.0f, %.0f, %.0f) walked %.0f facing %.1f deg %s", name, iv.frame, p.x, p.y, p.z,
        iv.dist, math.deg(tes3.mobilePlayer.facing) % 360, ivCam())
end

local function ivFloor(x, y, z)
    local hit = tes3.rayTest({
        position = tes3vector3.new(x, y, z + kFloorUp),
        direction = tes3vector3.new(0, 0, -1),
        root = tes3.game.worldObjectRoot,
        ignore = { tes3.player },
    })
    return hit and hit.intersection and hit.intersection.z or nil
end

local function ivWallAhead(x, y, z)
    local hit = tes3.rayTest({
        position = tes3vector3.new(x, y, z + kEyeUp),
        direction = tes3vector3.new(dirX, dirY, 0),
        root = tes3.game.worldObjectRoot,
        ignore = { tes3.player },
        maxDistance = kWallStop * 2.0,
    })
    return hit and hit.distance and hit.distance < kWallStop
end

local function ivPlace(dt)
    local x, y = iv.x0 + dirX * iv.dist, iv.y0 + dirY * iv.dist
    local floor = ivFloor(x, y, iv.z)
    -- Over a pit or a bridge's edge the eye holds its height and flies on, staying in the room.
    if floor and iv.phase ~= "park" and floor + iv.floorOfs >= iv.z - kDropHold then
        -- Limited to the walk's own speed, so a table top under the ray is a glide and not a jump.
        local want, step = floor + iv.floorOfs, cfg.speed * dt
        iv.z = iv.z + math.max(-step, math.min(step, want - iv.z))
    end
    tes3.player.position = tes3vector3.new(x, y, iv.z)
end

-- Pitch is not on the reference: orientation.x is ignored, the player's vertical look is here.
local function ivLevel()
    local c = tes3.mobilePlayer and tes3.mobilePlayer.animationController
    if c and c.verticalRotation then
        -- levelPitch: degrees held instead of 0 (harness level=N, N != 1), a rotation about the camera's X axis
        local p = math.rad(cfg.levelPitch or 0)
        local cs, sn = math.cos(p), math.sin(p)
        c.verticalRotation = tes3matrix33.new(1, 0, 0, 0, cs, -sn, 0, sn, cs)
    end
end

local function ivFinish()
    ivEnter("park")
    log("WALK DONE: %.0f units out | writes-ignored=%d", iv.far, wroteBad)
    if wroteBad > 0 then log("!! the engine did NOT take %d writes", wroteBad) end
    timer.start({
        type = timer.real, duration = cfg.settle, iterations = 1,
        callback = function()
            log("SETTLED: %.1fs after the walk, frame %d", cfg.settle, iv.frame)
        end,
    })
end

local function ivSimulate(e)
    if not tes3.player or not tes3.mobilePlayer then return end
    iv.frame, iv.phaseT = iv.frame + 1, iv.phaseT + e.delta
    tes3.mobilePlayer.movementCollision = false
    tes3.mobilePlayer.isFlying = true
    if iv.phase == "turn" then
        local t = math.min(iv.phaseT / cfg.turnTime, 1.0)
        local want = (iv.head + kTau * t) % kTau
        tes3.player.orientation = tes3vector3.new(0, 0, want)
        local err = math.abs(((want - tes3.mobilePlayer.facing + math.pi) % kTau) - math.pi)
        if err > math.rad(5) then wroteBad = wroteBad + 1 end
        if t >= iv.nextTurn then
            log("turn %3.0f%%: frame %d wrote %.1f read %.1f deg", t * 100, iv.frame, math.deg(want),
                math.deg(tes3.mobilePlayer.facing) % 360)
            iv.nextTurn = iv.nextTurn + 0.25
        end
        if t >= 1.0 then
            tes3.player.orientation = tes3vector3.new(0, 0, iv.head)
            ivEnter("out")
        end
    elseif iv.phase == "out" then
        iv.dist = iv.dist + cfg.speed * e.delta
        local stop = nil
        if iv.dist >= cfg.distance then
            iv.dist = cfg.distance
            stop = "distance"
        elseif ivWallAhead(iv.x0 + dirX * iv.dist, iv.y0 + dirY * iv.dist, iv.z) then
            iv.dist = math.max(iv.dist - cfg.speed * e.delta, 0.0)
            stop = "wall"
        end
        if stop then
            iv.far = iv.dist
            log("out stops: %s at %.0f units", stop, iv.dist)
            if cfg.back then ivEnter("back") else ivFinish() end
        end
    elseif iv.phase == "back" then
        iv.dist = iv.dist - cfg.speed * e.delta
        if iv.dist <= 0.0 then
            iv.dist = 0.0
            ivFinish()
        end
    end
    ivPlace(e.delta)
    if iv.phase == "out" or iv.phase == "back" then
        local p = tes3.player.position
        if math.abs(p.x - (iv.x0 + dirX * iv.dist)) > 1.0 or math.abs(p.y - (iv.y0 + dirY * iv.dist)) > 1.0 then
            wroteBad = wroteBad + 1
        end
        if iv.dist >= nextMark and iv.phase == "out" then
            log("at %5.0f units: frame %d pos (%.0f, %.0f, %.0f)", iv.dist, iv.frame, p.x, p.y, p.z)
            nextMark = nextMark + 256.0
        end
    end
    if cfg.levelView then ivLevel() end
    if iv.frame == 30 then log("frame 30: %s", ivCam()) end
end

-- The door to swing: the player's target if it is a non-load door, else the nearest one within 400 units.
local function ivDoor()
    local t = tes3.getPlayerTarget()
    if t and t.object.objectType == tes3.objectType.door and not t.destination then return t end
    local best, bestD = nil, 400.0
    for ref in tes3.player.cell:iterateReferences(tes3.objectType.door) do
        if not ref.destination and not ref.disabled then
            local d = ref.position:distance(tes3.player.position)
            if d < bestD then best, bestD = ref, d end
        end
    end
    return best
end
local function ivActivate()
    local door = ivDoor()
    if not door then log("activate: no non-load door within 400 units") return end
    tes3.player:activate(door)
    local p = door.position
    log("activate: %s at (%.0f, %.0f, %.0f), frame %d", door.object.id, p.x, p.y, p.z, iv and iv.frame or -1)
end

local function beginInterior()
    if not tes3.player.cell.isInterior then
        log("!! interior timeline asked for in an exterior - nothing moved")
        return
    end
    local p = tes3.player.position
    local o = tes3.player.orientation
    iv = { phase = "still", frame = 0, phaseT = 0.0, x0 = p.x, y0 = p.y, z = p.z, floorOfs = 0.0,
           head = cfg.heading >= 0 and math.rad(cfg.heading) or o.z, dist = 0.0, far = 0.0, nextTurn = 0.25 }
    dirX, dirY = math.sin(iv.head), math.cos(iv.head)
    -- keepFacing: walk along `heading` but keep the save's facing (the 360 ends where it began) - a side STEP.
    if cfg.keepFacing then iv.head = o.z end
    wroteBad, nextMark = 0, 0.0
    local floor = ivFloor(p.x, p.y, p.z)
    iv.floorOfs = floor and math.max(p.z - floor, 0.0) or 0.0
    if cfg.levelView then ivLevel() end
    log("INTERIOR: start (%.0f, %.0f, %.0f) cell %s, floor %s, heading %.1f deg, level=%s, still=%.1fs turn=%.1fs "
        .. "speed=%.0f distance=%.0f back=%s settle=%.1fs", p.x, p.y, p.z, tes3.player.cell.editorName,
        floor and string.format("%.0f", floor) or "none", math.deg(iv.head) % 360, tostring(cfg.levelView),
        cfg.delay, cfg.turnTime, cfg.speed, cfg.distance, tostring(cfg.back), cfg.settle)
    event.register("simulate", ivSimulate)
    if cfg.activate and cfg.activate > 0.0 then
        timer.start({ type = timer.real, duration = math.max(cfg.delay, 0.001), iterations = 1, callback = function()
            ivActivate()
            timer.start({ type = timer.real, duration = cfg.activate, iterations = -1, callback = ivActivate })
        end })
    end
    timer.start({
        type = timer.real, duration = math.max(cfg.delay, 0.001), iterations = 1,
        callback = function()
            if cfg.turnTime > 0.0 then ivEnter("turn") else ivEnter("out") end
        end,
    })
end

local function onLoaded()
    if not cfg.enabled then
        log("disabled (enabled=false) - the player will not be moved")
        return
    end
    if cfg.interior then
        beginInterior()
        return
    end
    log("armed: delay=%.1fs speed=%.0f distance=%.0f heading=%.1f settle=%.1fs",
        cfg.delay, cfg.speed, cfg.distance, cfg.heading, cfg.settle)
    timer.start({ type = timer.real, duration = math.max(cfg.delay, 0.001), iterations = 1, callback = beginWalk })
end

event.register("loaded", onLoaded)
event.register("cellChanged", onCellChanged)
