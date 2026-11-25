-- menughost (DEV fixture): reproduce "in the ambient debug view, after opening a menu and going back to the
-- game, faint ghost geometry stays stuck in the camera view". Run with the host knob debugForce=7.
-- After load + delay: shots at yaw A and yaw B (the baseline), then the inventory menu for 3 s, then the same
-- two views again. A ghost stuck to the camera shows in BOTH post shots minus their pre twins; a frame that
-- only went stale shows in A alone. Files land in hdrdump\menughost_*.png.
--
-- INERT UNLESS THE MARKER FILE EXISTS: no `ACTIVE` beside this file, no event registration, no timer.
local markerPath = "Data Files/MWSE/mods/mgexe/menughost/ACTIVE"
local marker = io.open(markerPath, "r")
if not marker then return end
marker:close()

local cfg = { delay = 20, turn = 0.7 }

local function log(fmt, ...) mwse.log("[menughost] " .. fmt, ...) end
mwse.log("[menughost] ARMED - marker present; this session WILL be driven")

local function shot(name)
    local path = "hdrdump\\menughost_" .. name .. ".png"
    local ok, err = pcall(mge.saveScreenshot, { path = path, captureWithUI = false })
    log("screenshot %s ok=%s %s", path, tostring(ok), tostring(err or ""))
end

local function turn(d)
    local o = tes3.player.orientation
    tes3.player.orientation = tes3vector3.new(o.x, o.y, o.z + d)
    log("yaw -> %.3f", tes3.player.orientation.z)
end

local function at(t, fn) timer.start({ type = timer.real, duration = t, callback = fn }) end

local function run()
    if tes3.menuMode() then log("menu mode at start - skipping"); return end
    shot("pre_a")
    at(1,  function() turn(cfg.turn) end)
    at(4,  function() shot("pre_b") end)
    at(5,  function() turn(-cfg.turn) end)
    at(8,  function() shot("pre_a2") end)
    at(9,  function() log("enterMenuMode -> %s", tostring(tes3ui.enterMenuMode("MenuInventory"))) end)
    at(12, function() log("leaveMenuMode -> %s", tostring(tes3ui.leaveMenuMode())) end)
    at(15, function() shot("post_a") end)
    at(16, function() turn(cfg.turn) end)
    at(19, function() shot("post_b") end)
    at(20, function() log("done sampling") end)
end

event.register("loaded", function()
    log("loaded - starting in %d s", cfg.delay)
    timer.start({ type = timer.real, duration = cfg.delay, callback = run })
end)
