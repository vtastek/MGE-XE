--[[
	MGE XES Night Eye
	Morrowind shows Night Eye as more flat ambient light. Our renderer lights a room from its lamps and the sky, without that
	light, so it is told how strong the effect on the player is and lifts what the eye sees.
]]
local tell
local last = 0

event.register(tes3.event.initialized, function()
	pcall(function()
		local ffi = require("ffi")
		ffi.cdef("void MGENightEye(float magnitude);")
		local lib = ffi.load("mgexes")
		tell = lib.MGENightEye
	end)
	if not tell then mwse.log("[MGE XES Night Eye] the renderer could not be told") return end
	event.register(tes3.event.simulate, function()
		local now = tes3.getEffectMagnitude({ reference = tes3.player, effect = tes3.effect.nightEye }) or 0
		if now ~= last then
			last = now
			tell(now)
		end
	end)
end)
