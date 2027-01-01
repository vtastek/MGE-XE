--[[
	MGE XES Light Reach
	Morrowind gives a candle a reach of 128 units and fills the rest of the room with flat ambient light. Our renderer
	lights a room from its lamps, so with those numbers it stays black outside a few small circles. Lamps reach further
	here: 1.4 x radius + 240, in memory only - no plugin and no save is changed. The renderer is told, for the lamps of the distant land.
	Stands back when Let There Be Darkness is installed: it sets the radii itself.
]]
local scale, add = 1.4, 240
local config = mwse.loadConfig("MGE XES Light Reach", { enabled = true })

event.register(tes3.event.modConfigReady, function()
	local template = mwse.mcm.createTemplate({ name = "MGE XES Light Reach", config = config })
	template:saveOnClose("MGE XES Light Reach", config)
	template:register()
	local page = template:createSideBarPage({ label = "Settings", description = "Lamps and candles light more of a room, as our renderer needs. Off: Morrowind's own, small circles of light. Not used together with Let There Be Darkness." })
	page:createYesNoButton({ label = "Lamps reach further", description = "Takes effect at the next start of the game.", configKey = "enabled", restartRequired = true })
end)

event.register(tes3.event.initialized, function()
	if not config.enabled or tes3.isLuaModActive("RFD.LetThereBeDarkness") then return end
	local n = 0
	for light in tes3.iterateObjects(tes3.objectType.light) do
		-- 16 and less = a lamp that is out; a negative light takes light away
		if light.radius > 16 and not light.isNegative then
			light.radius = math.floor(scale * light.radius + add)
			n = n + 1
		end
	end
	local told = pcall(function()
		local ffi = require("ffi")
		ffi.cdef("void MGELampReach(float scale, float add);")
		ffi.load("mgexes").MGELampReach(scale, add)
	end)
	mwse.log("[MGE XES Light Reach] %d lights%s", n, told and "" or ", the renderer could not be told")
end, { priority = -1000 })   -- after the mods that set lights
