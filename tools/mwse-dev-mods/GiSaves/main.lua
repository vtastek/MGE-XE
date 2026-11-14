--- GiSaves (DEV): one key cycles the notorious interior-GI saves, for judging live with the host's GI capture key.
---   numpad 3         = load the NEXT save of the list
---   shift + numpad 3 = load the PREVIOUS one
---   ctrl + numpad 3  = reload the current one
--- The list is below, in the order the problems were found; edit it freely (basenames, no .ess). A save that is
--- missing from Saves\ is skipped with a message. It only ever LOADS: nothing is written.
--- The host's keys (they need no mod): numpad 1 = dump the frame, numpad 2 = GI capture (hdrdump\gicap_NNNN\).

local saves = {
    { "ibovivectelvannileak",            "U-hall: judge FAR wall + floor" },
    { "ibovivectelvannisquareartifact",  "faint rectangle" },
    { "ibovivectelvannibettersquare",    "floor: squares left and right" },
    { "ibovivectelvannidarkblotch",      "dark region behind the banner" },
    { "ibovivectelvannidarkblotch2",     "rectangle on the wall" },
    { "ibovivectelvannidarkshadow",      "large shadow too dark (not every time)" },
    { "ibovivectelvanniunderfurniture",  "dark shape under the furniture" },
    { "ibofortancylismoreleak",          "fort: door to the lit room on the right" },
    { "ibofortancyliseasternkeepleak",   "fort: eastern keep" },
    { "ibofortancylisstairdynamiclea",   "fort: stair" },
    { "ibofortancylisallleak",           "fort: hallway (path-traced truth)" },
}

local KEY = 0x51   -- DIK_NUMPAD3, raw scan code (ControllerProbe's precedent: no scanCode-name guessing)
local index = 0    -- 0 = nothing loaded by this mod yet
local busy = false

local function log(fmt, ...)
    mwse.log("[GiSaves] " .. fmt, ...)
end

local function exists(name)
    local f = io.open("Saves\\" .. name .. ".ess", "rb")
    if f then f:close() return true end
    return false
end

local function load(step)
    if busy or #saves == 0 then return end
    local n = #saves
    local i = index
    for _ = 1, n do
        if step == 0 then
            if i < 1 then i = 1 end
        else
            i = ((i - 1 + step) % n) + 1
        end
        if exists(saves[i][1]) then break end
        log("skipped '%s': not in Saves\\", saves[i][1])
        if step == 0 then step = 1 end
    end
    if not exists(saves[i][1]) then
        tes3.messageBox("GiSaves: none of the listed saves exist")
        return
    end
    index = i
    busy = true
    local name, what = saves[i][1], saves[i][2]
    log("loading %d/%d '%s' (%s)", i, n, name, what)
    -- Deferred one tick: the key event runs inside the game's input handling.
    timer.delayOneFrame(function()
        local ok, err = pcall(tes3.loadGame, name)
        busy = false
        if not ok then
            log("!! loadGame('%s') FAILED: %s", name, tostring(err))
            tes3.messageBox("GiSaves: could not load %s", name)
            return
        end
        tes3.messageBox("GI save %d/%d: %s\n%s", i, n, name, what)
    end, timer.real)
end

local function onKey(e)
    if tes3.menuMode() then return end   -- never mid-load or inside a menu
    if e.isControlDown then
        load(0)
    elseif e.isShiftDown then
        load(-1)
    else
        load(1)
    end
end

event.register("keyDown", onKey, { filter = KEY })
log("ready: numpad 3 = next, shift = previous, ctrl = reload (%d saves)", #saves)
