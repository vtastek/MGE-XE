-- The player never moves faster than this (user 2026-12-25: "max speed 5000. just for me"). Dev install only, never in assets/.
-- Only their own walking, running, swimming and flying: what a script or the renderer moves (loading fly-bys) is not touched.
-- "max" in Data Files\MWSE\config\Speed Cap.json changes it.
local cfg = mwse.loadConfig("Speed Cap", { max = 5000 })

-- calcMoveSpeed comes after all the other speed events; the lowest priority puts this after every mod that raises it.
event.register("calcMoveSpeed", function(e)
    local m = e.mobile
    if m ~= tes3.mobilePlayer then return end
    -- MW adds the forward and the sideways speed: the way across is 1.41 times faster. (RunFix makes up for that before this runs, but
    -- a speed cut to the cap after it would be too fast again. Its constants: 3rd person moves by its animations.)
    local across = (m.isMovingForward or m.isMovingBack) and (m.isMovingLeft or m.isMovingRight)
    e.speed = math.min(e.speed, across and cfg.max * (m.is3rdPerson and 0.77 or 0.70711) or cfg.max)
end, { priority = -1000000 })

-- Check: anything still faster than the cap goes to MWSE.log. Over half a second: MW counts a slow frame's time one frame late,
-- so the speed of single frames jumps around (12-25: readings of 8700 in play).
local last, dist, time, said = nil, 0, 0, 0
event.register("simulate", function(e)
    if e.menuMode or not tes3.player or e.delta <= 0 then return end
    local p = tes3.player.position
    if last then dist = dist + last:distance(p); time = time + e.delta end
    last = p:copy()
    if time < 0.5 then return end
    local v = dist / time
    dist, time = 0, 0
    if v > cfg.max * 1.1 and said < 20 then
        said = said + 1
        mwse.log("[speedcap] %.0f units a second over half a second, the cap is %.0f", v, cfg.max)
    end
end)
event.register("loaded", function() last, dist, time = nil, 0, 0; mwse.log("[speedcap] on: at most %.0f units a second", cfg.max) end)
