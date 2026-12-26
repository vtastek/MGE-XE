-- MGE XE - VIEWSHOT (test fixture, NOT a gameplay mod). Holds the player exactly at the save's position and full
-- orientation (pitch included), god mode, and takes screenshots after a warm-up: what the user saw when they saved, read
-- without anyone at the keyboard. Pair with harness host knobs (e.g. debugForce=28) for debug views of the same frame.
--
-- ⚠⚠ INERT UNLESS `ACTIVE` SITS BESIDE THIS FILE. Arm before the run, delete the marker RIGHT AFTER (it holds the camera).
-- Shots: hdrdump\viewshot_NN.png. Each logs `[viewshot] shot N ...`.

local kDir = "Data Files\\MWSE\\mods\\mgexe\\viewshot\\"
local f = io.open(kDir .. "ACTIVE", "r")
if not f then return end
local kHour = tonumber((f:read("*a") or ""):match("hour=([%d%.]+)"))   -- `hour=13` in ACTIVE: that hour, clear sky, from the load on
f:close()

mwse.log("[viewshot] ARMED - this session holds the camera")

local kWarm  = 20     -- s after load before the first shot (GI / exposure / streaming settle)
local kShots = 3
local kGap   = 3      -- s between shots

local hold, t0, n = nil, nil, 0

event.register(tes3.event.simulate, function()
    if kHour and hold and not tes3.player.cell.isInterior then   -- the game rolls its own weather: held clear
        local wc = tes3.worldController.weatherController
        if wc.nextWeather or wc.currentWeather.index ~= tes3.weather.clear then wc:switchImmediate(tes3.weather.clear) end
    end
    if not hold then
        tes3.runLegacyScript({ command = "ToggleGodMode" })
        if kHour then
            tes3.findGlobal("GameHour").value = kHour
            local wc = tes3.worldController.weatherController
            if wc and not tes3.player.cell.isInterior then wc:switchImmediate(tes3.weather.clear); wc:updateVisuals() end
        end
        hold = { pos = tes3.player.position:copy(), ori = tes3.player.orientation:copy() }
        t0 = os.time()
        mwse.log("[viewshot] holding at (%.0f, %.0f, %.0f) ori (%.3f, %.3f, %.3f)", hold.pos.x, hold.pos.y, hold.pos.z,
                 hold.ori.x, hold.ori.y, hold.ori.z)
        local mp = tes3.mobilePlayer
        if mp then mp.movementCollision = false; mp.isFlying = true end
        -- name the lava / ghost fence: every loaded reference whose mesh says lava or ghost, its distance and how its shapes are drawn
        for _, cell in ipairs(tes3.getActiveCells()) do
            for ref in cell:iterateReferences() do
                local mesh = ref.object.mesh or ""
                local ml = mesh:lower()
                if ml:find("lava") or ml:find("ghost") or ml:find("gg_") then
                    mwse.log("[viewshot] ref %s mesh %s at (%.0f, %.0f, %.0f) dist %.0f scale %.2f", ref.id, mesh,
                             ref.position.x, ref.position.y, ref.position.z, ref.position:distance(hold.pos), ref.scale)
                    local function walk(node, d)
                        if not node or d > 8 then return end
                        local a = node:getProperty(ni.propertyType.alpha)
                        local tex = node:getProperty(ni.propertyType.texturing)
                        local ctl = node.controller
                        mwse.log("[viewshot]   %s%s %s alpha=%s flags=%s tex=%s ctl=%s", string.rep(" ", d),
                                 node.RTTI and node.RTTI.name or "?", node.name or "",
                                 a and "yes" or "no", a and tostring(a.propertyFlags) or "-",
                                 tex and tex.maps[1] and tex.maps[1].texture and tex.maps[1].texture.fileName or "-",
                                 ctl and ctl.RTTI and ctl.RTTI.name or "-")
                        local m = node:getProperty(ni.propertyType.material)
                        local z = node:getProperty(ni.propertyType.zBuffer)
                        local vc = node:getProperty(ni.propertyType.vertexColor)
                        local nvc = 0
                        pcall(function() nvc = node.data and node.data.colors and #node.data.colors or 0 end)
                        if m or z or vc or nvc > 0 then
                            local function c3(c) return c and string.format("(%.2f,%.2f,%.2f)", c.r, c.g, c.b) or "-" end
                            mwse.log("[viewshot]   %s  mat dif%s amb%s emi%s a=%s | zbuf=%s | vcprop src=%s light=%s | vcols=%d",
                                     string.rep(" ", d), m and c3(m.diffuse) or "-", m and c3(m.ambient) or "-",
                                     m and c3(m.emissive) or "-", m and string.format("%.2f", m.alpha) or "-",
                                     z and tostring(z.propertyFlags) or "-", vc and tostring(vc.source) or "-",
                                     vc and tostring(vc.lighting) or "-", nvc)
                        end
                        if node.children then for _, c in ipairs(node.children) do walk(c, d + 1) end end
                    end
                    pcall(walk, ref.sceneNode, 0)
                end
            end
        end
    end
    tes3.player.position = hold.pos:copy()
    tes3.player.orientation = hold.ori:copy()
    if n < kShots and os.time() - t0 >= kWarm + n * kGap and not tes3.menuMode() then
        local path = string.format("hdrdump\\viewshot_%02d.png", n)
        os.remove(path)
        local ok, err = pcall(mge.saveScreenshot, { path = path, captureWithUI = false })
        mwse.log("[viewshot] shot %d -> %s ok=%s %s", n, path, tostring(ok), tostring(err or ""))
        n = n + 1
    end
end)
