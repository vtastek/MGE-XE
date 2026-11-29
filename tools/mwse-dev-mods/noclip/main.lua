-- MGE XE - NO-CLIP FIXTURE (test fixture, NOT a gameplay mod).
--
-- A save made with the console's ToggleCollision ("tcl") inside a wall does not keep it: the flag is not saved, so on load
-- the physics pushes the player out of the wall before anyone can type tcl again (user 2026-11-29: "noclip save ready. but
-- game physics pushing player. so lock the camera or add tcl command"). This runs ToggleCollision once after the load and
-- holds the player at the saved position and facing for the first frames, so the view the save was made at is the view seen.
--
-- ⚠ INERT UNLESS the save's file name contains "noclip", or MGE_NOCLIP=1 is in the game's environment. Any other load is
-- untouched. Loading a noclip save and then a normal one: collision is switched back on for the normal one.

local envOn = os.getenv("MGE_NOCLIP") == "1"
mwse.log("[noclip] loaded (MGE_NOCLIP=%s) - ToggleCollision after loading a *noclip* save", envOn and "1" or "0")

local collisionOff = false   -- our toggle state (ToggleCollision flips; we track what we did)
local hold = nil             -- { pos, ori, frames } while the player is held at the saved spot

local function toggle()
    tes3.runLegacyScript({ command = "ToggleCollision" })
    collisionOff = not collisionOff
end

local function onSimulate()
    if not hold then return end
    local p = tes3.player
    if hold.frames == 0 or hold.frames == 30 then
        mwse.log("[noclip] frame %d: at (%.1f, %.1f, %.1f), saved (%.1f, %.1f, %.1f)", hold.frames,
            p.position.x, p.position.y, p.position.z, hold.pos.x, hold.pos.y, hold.pos.z)
    end
    p.position = hold.pos:copy()
    p.orientation = hold.ori:copy()
    hold.frames = hold.frames + 1
    if hold.frames > 30 then
        hold = nil
        event.unregister(tes3.event.simulate, onSimulate)
    end
end

local function onLoaded(e)
    local name = string.lower(e.filename or "")
    local want = envOn or string.find(name, "noclip", 1, true) ~= nil
    if want == collisionOff then return end
    toggle()
    mwse.log("[noclip] save '%s': ToggleCollision run, collision now %s", e.filename or "?", collisionOff and "OFF" or "ON")
    if collisionOff then
        hold = { pos = tes3.player.position:copy(), ori = tes3.player.orientation:copy(), frames = 0 }
        if not event.isRegistered(tes3.event.simulate, onSimulate) then
            event.register(tes3.event.simulate, onSimulate)
        end
    end
end

event.register(tes3.event.loaded, onLoaded)
