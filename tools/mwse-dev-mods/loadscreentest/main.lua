-- MGE XE - LOADING SCREEN TEST (dev tool, NOT a gameplay mod): another mod changing the loading screens through their interop.
event.register(tes3.event.initialized, function()
	local ls = include("mgexes.loadingScreens.interop")
	if not ls then return end
	local n = #ls.getHints()
	ls.removeHint("mgexe:tired")
	ls.registerHint({ id = "mgexe:creeper", text = "Creeper pays half now, and haggles." })
	mwse.log("[loadscreentest] hints %d, after a removal and a replacement %d", n, #ls.getHints())
	ls.clearHints()
	local loads = 0
	event.register(tes3.event.loaded, function() loads = loads + 1 end)
	ls.registerHint({ id = "test:count", text = function() return "Games loaded before this one: " .. loads end })
	ls.registerHint({ id = "test:never", text = "This must never show.", condition = function() return false end })
	ls.registerHint({ id = "test:broken", text = "Nor this.", condition = function() return nothing.here end })
	ls.registerScreen({
		id = "test:netch", background = "mgexe\\loadingScreens\\Background03.dds",
		figures = { { mesh = "r\\netch_betty.nif", x = 0.6, y = 0.6, h = 0.8, front = 0.1, rate = 0.3 } },
		texts = { { say = "Netch", name = true, x = 0.085, y = 0.325, size = 0.052 },
			{ font = "Ash Cards", x = 0.05, y = 0.05, size = 0.054, wrap = 0.6, r = 0.92, g = 0.78, b = 0.42, shadow = 0.95, bevel = 1, wear = 1 } },
	})
	ls.registerScreen({ id = "test:nomesh", background = "mgexe\\loadingScreens\\Background03.dds", figures = { { mesh = "r\\nosuch.nif" } } })
	ls.registerScreen({ id = "test:badkey", background = "x.dds", wibble = 3 })
end)
