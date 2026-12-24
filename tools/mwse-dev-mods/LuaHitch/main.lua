-- Which mod, and which line of it, is running during a hitch. LuaJIT's own sampler (jit.profile) looks once a millisecond, so nothing
-- is wrapped, no mod needs to be known and the frame costs the same; ProFi (Nexus 58582) hooks every call and return instead.
-- A C call (MWSE, the engine) can not be interrupted: its time goes to the Lua line that made it. Dev installs only.
-- MWSE\config\LuaHitch.txt, written every 10 slow frames: samples (= ms) in slow frames, beside the same line's in all frames.
local ok, profile = pcall(require, "jit.profile")
if not ok then mwse.log("[luahitch] no jit.profile: %s", profile) return end
local GAME = "(the game and MWSE, no Lua running)"
local SLOW = 1.6                                   -- times the usual frame
local out = "Data Files\\MWSE\\config\\LuaHitch.txt"
local frame, all, slow = {}, {}, {}                -- stack line -> samples
local frames, slows, slowMs, usual, last = 0, 0, 0, nil, nil

local function add(to, from) for k, n in pairs(from) do to[k] = (to[k] or 0) + n end end

-- "Data Files\MWSE\mods\abot\x\main.lua:12;..." -> "abot\x"
local function modOf(line) return line:lower():match("mwse[\\/]mods[\\/]([^\\/:]+[\\/]?[^\\/:]*)[\\/]") or line:lower():match("mwse[\\/]mods[\\/]([^\\/:]+)") end

local function sample(thread, n)
    local where                                     -- the innermost line that belongs to a mod, else the innermost one
    local stack = profile.dumpstack(thread, "pl\n", 24)
    for l in stack:gmatch("[^\n]+") do
        where = where or l
        if l:lower():find("mwse[\\/]mods[\\/]") then where = l break end
    end
    -- Outside Lua the sampler only counts, and hands the sum to the next line that runs: the first one of event.trigger.
    if where and n > 1 and where == stack:match("[^\n]+") and where:lower():find("core[\\/]lib[\\/]event%.lua") then
        frame[GAME] = (frame[GAME] or 0) + n - 1
        n = 1
    end
    if where then frame[where] = (frame[where] or 0) + n end
end

local function report()
    local f = io.open(out, "w")
    if not f then return end
    f:write(string.format("%d frames, %d slow ones (over %.1f x %.1f ms), %.0f ms each on average\n", frames, slows, SLOW, usual or 0, slowMs / math.max(1, slows)))
    local mods, lines = {}, {}
    for l, n in pairs(slow) do
        local m = modOf(l) or l == GAME and GAME or "(MWSE's own Lua)"
        mods[m] = (mods[m] or 0) + n
        lines[#lines + 1] = { l, n }
    end
    local function list(title, t, most)
        table.sort(t, function(a, b) return a[2] > b[2] end)
        f:write("\n" .. title .. "\n")
        for i = 1, math.min(most, #t) do f:write(string.format("%7.2f  %s\n", t[i][2] / math.max(1, slows), t[i][1])) end
    end
    local ms = {}
    for m, n in pairs(mods) do ms[#ms + 1] = { m, n } end
    list("ms in a slow frame, by mod", ms, 20)
    for _, l in ipairs(lines) do l[1] = string.format("%s   (all frames: %d samples)", l[1], all[l[1]] or 0) end
    list("ms in a slow frame, by line", lines, 40)
    f:close()
end

event.register("enterFrame", function()
    local t = os.clock()
    local ms = last and (t - last) * 1000 or 0
    last = t
    if tes3.player and ms > 0 and ms < 400 then
        usual = usual and usual + (math.min(ms, usual * 2) - usual) * 0.02 or ms
        frames = frames + 1
        add(all, frame)
        if frames > 200 and ms > usual * SLOW then
            slows = slows + 1; slowMs = slowMs + ms
            add(slow, frame)
            if slows % 10 == 0 or slows == 5 then report() end
        end
    end
    frame = {}
end, { priority = 1000000 })
event.register("initialized", function() profile.start("li1", sample); mwse.log("[luahitch] sampling") end)
