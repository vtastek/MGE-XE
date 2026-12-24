-- Times every mod's event handlers and writes, per second in which the cell changed, who took how long ([crossprof] in MWSE.log).
-- The "!" makes MWSE load it before the others, so it sees their event.register. Dev tool, never ship.
local ffi = require("ffi")
ffi.cdef [[ int QueryPerformanceCounter(int64_t*); int QueryPerformanceFrequency(int64_t*); ]]
local q = ffi.new("int64_t[1]")
ffi.C.QueryPerformanceFrequency(q)
local perMs = tonumber(q[0]) / 1000
local function now() ffi.C.QueryPerformanceCounter(q); return tonumber(q[0]) / perMs end

local sums, depth = {}, 0
local wrapped = {}   -- event -> callback -> wrapper
local register, unregister, isRegistered = event.register, event.unregister, event.isRegistered

function event.register(id, callback, options)
    if type(callback) ~= "function" then return register(id, callback, options) end
    wrapped[id] = wrapped[id] or {}
    local w = wrapped[id][callback]
    if not w then
        local src = (debug.getinfo(callback, "S").short_src or "?"):gsub("\\", "/"):gsub("^.*[Mm][Ww][Ss][Ee]/", "")
        local key = tostring(id) .. " " .. src .. ":" .. debug.getinfo(callback, "S").linedefined
        w = function(e)
            if depth > 0 then return callback(e) end   -- inside another handler: that one's time
            depth = 1
            local t = now()
            local ok, r = pcall(callback, e)
            local s = sums[key]
            if not s then s = { 0, 0 }; sums[key] = s end
            s[1] = s[1] + now() - t; s[2] = s[2] + 1
            depth = 0
            if not ok then error(r, 0) end
            return r
        end
        wrapped[id][callback] = w
    end
    return register(id, w, options)
end
function event.unregister(id, callback, options)
    local w = wrapped[id] and wrapped[id][callback]
    return unregister(id, w or callback, options)
end
if isRegistered then
    function event.isRegistered(id, callback, options)
        local w = wrapped[id] and wrapped[id][callback]
        return isRegistered(id, w or callback, options)
    end
end

-- One line per frame that had loading events; the frame's own handlers are left out by name.
local loading = { cellActivated = 1, cellDeactivated = 1, referenceActivated = 1, referenceDeactivated = 1, mobileActivated = 1, mobileDeactivated = 1,
    referenceSceneNodeCreated = 1, bodyPartAssigned = 1, bodyPartsUpdated = 1, meshLoaded = 1, cellChanged = 1, objectCreated = 1 }
local sawCell = false
register("cellActivated", function() sawCell = true end)
register("enterFrame", function()
    if sawCell then
        local list, all = {}, 0
        for k, s in pairs(sums) do
            if loading[k:match("^%S+")] then list[#list + 1] = { k, s[1], s[2] }; all = all + s[1] end
        end
        table.sort(list, function(a, b) return a[2] > b[2] end)
        local out = {}
        for i = 1, math.min(#list, 14) do out[i] = string.format("%s = %.2f ms x%d", list[i][1], list[i][2], list[i][3]) end
        mwse.log("[crossprof] %.1f ms in handlers | %s", all, table.concat(out, " | "))
    end
    sawCell = false
    sums = {}
end)
