-- MGE XE - OBJECT LIST CHECK (dev tool, NOT a gameplay mod). INERT unless `ACTIVE` sits beside this file.
-- Walks Morrowind's list of game objects (NonDynamicData.list; offsets from MWSE's TES3DataHandler.h / TES3Object.h), reads only, and
-- says when a link of it stops being an object, and which objects stood there at the last good walk.
local f = io.open("Data Files/MWSE/mods/mgexe/objlist/ACTIVE", "r")
if not f then return end
f:close()
local ffi = require("ffi")
ffi.cdef("int __stdcall IsBadReadPtr(const void*, unsigned int);")
local function u32(at) return ffi.cast("unsigned int*", at)[0] end
local function live(at) return at >= 0x10000 and at < 0xFFFF0000 and at % 4 == 0 and ffi.C.IsBadReadPtr(ffi.cast("void*", at), 0x30) == 0
    and u32(at) >= 0x746000 and u32(at) < 0x7C0000 end   -- (its first word is a table of Morrowind.exe's)
local IdOf = ffi.typeof("const char* (__thiscall*)(void*)")   -- (once: every parse of it is a new type)
local function name(at)
    local fn = ffi.cast(IdOf, u32(u32(at) + 0x20))
    local ok, id = pcall(function() local p = fn(ffi.cast("void*", at)); return p ~= nil and ffi.string(p) or "?" end)
    local t = u32(at + 4)
    return string.format("%08X %s '%s' flags %X", at, string.char(t % 256, math.floor(t / 256) % 256, math.floor(t / 65536) % 256, math.floor(t / 16777216)), ok and id or "?", u32(at + 8))
end
local order, names, broken, before = {}, {}, false, "start"
local function walk(when)
    if broken then return end
    local dh = u32(0x7C67E0); if dh == 0 then return end
    local list = u32(u32(dh) + 0xC)
    local at, n, last, new = u32(list + 4), 0, 0, {}
    while at ~= 0 and n < 2000000 do
        if not live(at) then
            broken = true
            mwse.log("[objlist] BROKEN at %s (last good: %s): link %d is %08X, after %s", when, before, n, at, last ~= 0 and name(last) or "the head")
            for i = 1, #order do if order[i] == last then
                for k = math.max(1, i - 3), math.min(#order, i + 4) do mwse.log("[objlist]   then %d: %s", k, names[order[k]] or "?") end
                break
            end end
            if last ~= 0 then for k = 0, 11 do mwse.log("[objlist]   +%02X %08X", k * 4, u32(last + k * 4)) end end
            return
        end
        n = n + 1; new[n] = at
        if not names[at] then names[at] = name(at) end
        last = at; at = u32(at + 0x20)
    end
    if #order ~= n then mwse.log("[objlist] %s: %d objects (count says %d), last %s", when, n, u32(list), names[last]) end
    order, before = new, when
end
for _, e in ipairs({ "initialized", "load", "loaded", "cellChanged" }) do
    event.register(e, function() walk(e .. " (first)") end, { priority = 100000 })
    event.register(e, function() walk(e .. " (last)") end, { priority = -100000 })
end
local frames = 0
event.register("enterFrame", function() frames = frames + 1; if frames % 20 == 0 then walk("frame " .. frames) end end)
-- What came to the list after the start-up: named here, for a dump that is read later.
local first
event.register("load", function()
    if not first then first = {}; for _, at in ipairs(order) do first[at] = true end; return end
    walk("the next load")
    for _, at in ipairs(order) do if not first[at] then mwse.log("[objlist] new: %s", names[at]) end end
end, { priority = 90000 })
mwse.log("[objlist] ARMED")
