-- menucycle: the artificial 24 fps trigger's MENU half (2026-12-07). The stuck-at-24 state (G-Sync low-framerate
-- mode held by our RT copy's wait on DXVK's present) was seen coming OUT of menus, not from slow play alone.
-- Armed by a `MENUCYCLE` file beside this one, one episode per line: "<open at s> <hold s>" (seconds after the
-- save finished loading, real time). Each episode taps Esc to open MW's options menu and taps it again to close.
-- A line "load <at s>" instead SAVES the game to menucycle_tmp.ess and loads it back a second later (the
-- save + load the real catches came out of). Only the first load's episodes run (the file is read once).
-- Pair with the client's MGE_STALL_TEST (slow play before a menu). Logs to MWSE.log as [menucycle]. Delete the
-- file to disarm.

local kDir = "Data Files/MWSE/mods/mgexe/menucycle/"

local function readEpisodes()
    local f = io.open(kDir .. "MENUCYCLE", "r")
    if not f then return nil end
    local eps = {}
    for line in f:lines() do
        local lat = line:match("^%s*load%s+([%d%.]+)")
        local at, hold = line:match("^%s*([%d%.]+)%s+([%d%.]+)")
        if lat then eps[#eps + 1] = { tonumber(lat), nil, true }
        elseif at then eps[#eps + 1] = { tonumber(at), tonumber(hold) } end
    end
    f:close()
    return eps
end

local function tapEsc(what)
    tes3.tapKey(tes3.scanCode.escape)
    mwse.log("[menucycle] %s at t=%.2f (menuMode=%s)", what, os.clock(), tostring(tes3.menuMode()))
end

local armed = false
event.register(tes3.event.loaded, function()
    if armed then return end
    local eps = readEpisodes()
    if not eps or #eps == 0 then return end
    armed = true
    mwse.log("[menucycle] ARMED: %d episode(s)", #eps)
    for _, ep in ipairs(eps) do
        local at, hold = ep[1], ep[2]
        if ep[3] then
            timer.start({ type = timer.real, duration = at, callback = function()
                mwse.log("[menucycle] SAVE + LOAD at t=%.2f", os.clock())
                tes3.saveGame({ file = "menucycle_tmp", name = "menucycle" })
                timer.start({ type = timer.real, duration = 1, callback = function()
                    tes3.loadGame("menucycle_tmp.ess")
                end })
            end })
            goto continue
        end
        timer.start({ type = timer.real, duration = at, callback = function()
            if tes3.menuMode() then mwse.log("[menucycle] skip open at %.1f: already in a menu", at) return end
            tapEsc(string.format("OPEN (episode at %.1f s)", at))
            timer.start({ type = timer.real, duration = hold, callback = function()
                if not tes3.menuMode() then mwse.log("[menucycle] menu already closed") return end
                tapEsc("CLOSE")
            end })
        end })
        ::continue::
    end
end)
