-- RainTest (dev; deploy for a run, then remove): what Morrowind's own rain costs (tasks/forge-rain.md step 1).
-- After a load: the weather and hour in RUN ("thunder 13.0 name"), then its arms in turns: all = as it is; hidden = simulated, not drawn;
-- none = no drops at all. A picture of the first turn of each. RUN may go on: "arms,with,commas yawDeg pitchDeg x y z" (- = as saved);
-- "arms roof" = under the nearest roof (120 to 450 units over the ground), looking out into the open. The last line ends the harness (MGE_METRIC=fpsprobe).
local HERE = "Data Files\\MWSE\\mods\\mgexe\\raintest\\"
local ORDER = { "all", "none" }
local WARM, HOLD = 4, 5
local shots = {}
local sums, arm, phase, t = {}, nil, nil, 0
local began, simulated = 0, 0

local function run()
    local f = io.open(HERE .. "RUN", "r")
    if not f then return end
    local word = {}
    for s in f:read("*l"):gmatch("%S+") do word[#word + 1] = s end
    f:close()
    if word[4] and word[4] ~= "-" then ORDER = {}; for a in word[4]:gmatch("[^,]+") do ORDER[#ORDER + 1] = a end end
    return word[1], tonumber(word[2]), word[3], tonumber(word[5]), tonumber(word[6]), tonumber(word[7]), tonumber(word[8]), tonumber(word[9]), word[5] == "roof"
end
local function active(wc)
    local n = 0
    for _ in pairs(wc.particlesActive) do n = n + 1 end
    return n
end
local function up(p) return tes3.rayTest({ position = p, direction = { 0, 0, 1 }, ignore = { tes3.player }, maxDistance = 4000 }) end
local function findRoof()
    local o = tes3.player.position:copy()
    local best, bestD
    for i = -30, 30 do for j = -30, 30 do
        local top = tes3vector3.new(o.x + i * 100, o.y + j * 100, o.z + 90)
        local ground = tes3.rayTest({ position = top, direction = { 0, 0, -1 }, ignore = { tes3.player }, maxDistance = 500 })
        if ground then
            local foot = ground.intersection + tes3vector3.new(0, 0, 4)
            local head = foot + tes3vector3.new(0, 0, 110)
            local hit = up(foot)
            if hit and hit.distance > 160 and hit.distance < 450 then
                for a = 0, 7 do
                    local d = tes3vector3.new(math.sin(a * math.pi / 4), math.cos(a * math.pi / 4), 0)
                    local wall = tes3.rayTest({ position = head, direction = d, ignore = { tes3.player }, maxDistance = 900 })
                    local far = (i * i + j * j)
                    if not wall and not up(head + d * 260) and not up(head + d * 500) and up(head + d * 60) and (not best or far < bestD) then
                        best, bestD = { foot, a * 45, hit.distance }, far
                    end
                end
            end
        end
    end end
    return best
end
local flashes, was, dark = 0, 1, 1
local shot
event.register("simulated", function()   -- arm flash: what Morrowind's lightning does to its light, frame by frame; pictures of the first few
    if arm ~= "flash" or phase == "end" then return end
    local wc = tes3.worldController.weatherController
    local s = wc.currentFogColor.g
    dark = math.min(dark, s)
    if s > dark + 0.1 and s > was + 0.05 and flashes < 6 then
        flashes = flashes + 1
        local n = flashes
        timer.start({ duration = 0.13, type = timer.real, callback = function() shot("flash" .. n) end })
    end
    was = s
end)
function shot(name) pcall(mge.saveScreenshot, { path = "hdrdump\\rain_" .. name .. ".png", captureWithUI = false }) end

event.register("enterFrame", function(e)
    local now = os.clock()
    if arm and phase == "hold" and began > 0 then
        local s = sums[arm] or { n = 0, frame = 0, sim = 0 }
        s.n, s.frame, s.sim = s.n + 1, s.frame + (now - began), s.sim + math.max(0, simulated - began)
        sums[arm] = s
    end
    began = now
end, { priority = 10000 })
event.register("simulated", function() simulated = os.clock() end, { priority = -10000 })

event.register("loaded", function()
    local kind, hour, name, yaw, pitch, x, y, z, roof = run()
    if not kind or tes3.player.cell.isInterior then return end
    local wc = tes3.worldController.weatherController
    local weather = wc.weathers[tes3.weather[kind] + 1]
    local full, speed, threshold, radius = weather.maxParticles, weather.particleEntranceSpeed, weather.threshold, weather.particleRadius
    timer.start({ duration = 9, type = timer.real, callback = function()
        tes3.worldController.hour.value = hour
        tes3.findGlobal("TimeScale").value = 0
        if roof then
            local r = findRoof()
            if r then x, y, z, yaw, pitch = r[1].x, r[1].y, r[1].z, r[2], -12; mwse.log("[raintest] roof %.0f above", r[3]) else mwse.log("[raintest] no roof here") end
        end
        if x then tes3.positionCell({ reference = tes3.player, position = { x, y, z }, orientation = tes3.player.orientation, teleportCompanions = false }) end
        if yaw then tes3.player.orientation = tes3vector3.new(math.rad(pitch or 0), 0, math.rad(yaw)) end
        local at, o = tes3.player.position, tes3.player.orientation
        mwse.log("[raintest] at %.0f %.0f %.0f yaw %.0f pitch %.0f", at.x, at.y, at.z, math.deg(o.z), math.deg(o.x))
        tes3.mobilePlayer.controlsDisabled = false
        wc:switchImmediate(tes3.weather[kind])
        wc.hoursRemaining = 100
        mwse.log("[raintest] %s %s: %d drops at most, radius %s, height %s-%s, speed %s, fall %s, collision patch %s", name, kind, full, weather.particleRadius,
            weather.particleHeightMin, weather.particleHeightMax, weather.particleEntranceSpeed, wc.precipitationFallSpeed, tostring(tes3.hasCodePatchFeature(128)))
        local k = 0
        local function step()
            k = k + 1
            arm, phase = ORDER[k], "warm"
            if not arm then
                weather.maxParticles, wc.sceneRainRoot.appCulled = full, false
                for a, s in pairs(sums) do
                    mwse.log("[raintest] %s %s: frame %.2f ms, simulation %.2f ms (%d frames)", name, a, 1000 * s.frame / s.n, 1000 * s.sim / s.n, s.n)
                end
                mwse.log("[fpsprobe] n=1 raintest done")
                return
            end
            wc.sceneRainRoot.appCulled = arm == "hidden"
            weather.maxParticles = (arm == "none" or arm == "both") and 0 or arm == "minus" and -10000 or full
            if arm == "flash" then weather.thunderFrequency = 1.5 end
            weather.particleEntranceSpeed = arm == "noflow" and 0 or (arm == "slow" or arm == "both") and 1e9 or speed
            weather.threshold = arm == "nothresh" and 100 or threshold
            weather.particleRadius = arm == "radius0" and 0 or radius
            if arm ~= "all" then timer.start({ duration = 1, iterations = 9, type = timer.real, callback = function()
                local n, live, low, high, culled = 0, 0, 1e9, -1e9, 0
                for _, p in pairs(wc.particlesActive) do
                    n = n + 1
                    low, high = math.min(low, p.remainingLifetime), math.max(high, p.remainingLifetime)
                    if p.object and p.object.appCulled then culled = culled + 1 end
                end
                local idle = 0
                for _ in pairs(wc.particlesInactive) do idle = idle + 1 end
                mwse.log("[raintest] %s: %d active, %d idle, life %.2f..%.2f, culled %d", arm, n, idle, low, high, culled)
            end }) end
            timer.start({ duration = WARM, type = timer.real, callback = function()
                phase = "hold"
                local drops = active(wc)
                timer.start({ duration = HOLD, type = timer.real, callback = function()
                    phase = "end"
                    mwse.log("[raintest] %s: %d -> %d drops, rain sound %s, active %s", arm, drops, active(wc), tostring(tes3.getSoundPlaying({ sound = weather.rainLoopSound })), tostring(weather.rainActive))
                    if not shots[arm] then shots[arm] = true; shot(name .. "_" .. arm) end
                    timer.start({ duration = 1, type = timer.real, callback = step })
                end })
            end })
        end
        timer.start({ duration = 4, type = timer.real, callback = step })
    end })
end)
