--[[
	Two repairs for Tamriel Data, made in memory while the game runs. No file of Tamriel Data is touched, and with a version that does
	not look like the one these were made for (12), nothing is done.

	Hats: Tamriel Data makes its hats with tes3.createObject, which leaves clothing without the flag that says "my body parts are
	links, not names" (8). Morrowind then frees the body parts with the hat at the next load, and crashes.

	Snow: every flake is copied again at each cell change, 70 to 150 ms, even when it is the same flake already.
]]--

local log = mwse.Logger.new({ name = "MGE XES Tamriel Data fixes" })
local LINKS_RESOLVED = 8

local createObject = tes3.createObject
function tes3.createObject(params)
	if type(params) == "table" and params.objectType == tes3.objectType.clothing and params.objectFlags == nil then
		local caller = debug.getinfo(2, "S")
		if caller and caller.source:lower():find("tamrieldata", 1, true) then
			params.objectFlags = LINKS_RESOLVED
		end
	end
	return createObject(params)
end

-- A local of a function's file that the function uses.
local function upvalue(f, name)
	for i = 1, 255 do
		local found, value = debug.getupvalue(f, i)
		if not found then return end
		if found == name then return value, i end
	end
end

local function fixSnow(weather)
	local f = weather.manageWeathers
	for _, name in ipairs({ "changeWeather", "changeWeatherPrecipitation" }) do
		f = type(f) == "function" and upvalue(f, name)
	end
	if type(f) ~= "function" then return false end
	local swapNode, i = upvalue(f, "swapNode")
	if type(swapNode) ~= "function" or debug.getlocal(swapNode, 1) ~= "particle" or debug.getlocal(swapNode, 2) ~= "newParticleMesh" then return false end
	debug.setupvalue(f, i, function(particle, newParticleMesh, ...)
		if particle.object and particle.object.name == newParticleMesh.name then return end   -- already this one
		return swapNode(particle, newParticleMesh, ...)
	end)
	return true
end

event.register(tes3.event.initialized, function()
	local weather = include("TamrielData.weather")
	if type(weather) ~= "table" then return end   -- not installed
	log:info(fixSnow(weather) and "Snow at cell changes repaired." or "This version of Tamriel Data is not known here: its snow is left alone.")
end)
