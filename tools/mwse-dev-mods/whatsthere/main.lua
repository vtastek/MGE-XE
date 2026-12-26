-- Dev only: 3 s after a load, lists what the crosshair looks at and every object near that spot (MWSE.log, "[whatsthere]").
local function out(...) mwse.log("[whatsthere] " .. string.format(...)) end
event.register("loaded", function()
    timer.start({ type = timer.real, duration = 3, callback = function()
        local eye, dir = tes3.getPlayerEyePosition(), tes3.getPlayerEyeVector()
        out("eye %s looking %s", eye, dir)
        local hits = tes3.rayTest({ position = eye, direction = dir, findAll = true, maxDistance = 8192, ignore = { tes3.player } }) or {}
        for i, h in ipairs(hits) do
            out("ray %d: %.0f u, %s, %s", i, h.distance, h.reference and h.reference.id or "land", h.object and h.object.name or "?")
        end
        local spot = hits[1] and hits[1].intersection or (eye + dir * 600)
        out("spot %s", spot)
        for _, cell in ipairs(tes3.getActiveCells()) do
            for ref in cell:iterateReferences() do
                local d = ref.position:distance(spot)
                if d < 1200 or (d < 4000 and ref.object.objectType == tes3.objectType.light) then
                    local r = ref.light and ref.light.radius or 0
                    out("%5.0f u  %s  mesh %s  at %s  light %s%s", d, ref.id, ref.object.mesh or "-", ref.position, r, ref.disabled and "  DISABLED" or "")
                end
            end
        end
    end })
end)
