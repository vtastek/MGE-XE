-- Our own screens. A figure's keys are the host's (mgeHost64/loadscreen.cpp, FigDesc and TextDesc): x and y in fractions of the
-- screen, h and size in screen heights. Meshes are paths under Data Files\Meshes, images under Data Files\Textures.
local art = "mgexe\\loadingScreens\\"

return {
	{
		id = "mgexe:bonelord",
		background = art .. "Background01.dds",
		figures = {
			{ mesh = "r\\bonelord.nif", group = "idle3", time = 1.67, x = 0.40, y = 0.55, h = 0.60, front = 0.10, soft = 0.06, noise = 0.10,
				ax = -0.1, ay = 1, az = 0.25, seed = 2, rate = 0.3 },
			{ mesh = "r\\bonelord.nif", group = "attack3", time = 0.23, x = 0.13, y = 0.98, h = 0.95, yaw = 12, pitch = 28, front = 0.40, soft = 0.08,
				noise = 0.2, ax = -0.5, ay = 0.8, az = 0.5, seed = 5, fade0 = -0.05, fade1 = -0.3, rate = 0 },
			{ mesh = "r\\bonelord.nif", group = "walkforward", time = 0.9, x = 0.83, y = 0.84, h = 1.58, yaw = -32, front = 0.10, soft = 0.07,
				noise = 0.16, ax = -0.75, ay = 0.75, az = 0.45, seed = 3, rate = 0.12, wake = 1.2, waking = 3.5, ["then"] = "idle3" },
		},
		images = { { file = art .. "Logo.dds", x = 0.04, y = 0.04, w = 0.40 } },
		-- name: which text it is, for the "show names" option. A text without `say` is where the hint goes.
		texts = {
			{ name = true, say = "screens.bonelord", x = 0.085, y = 0.325, size = 0.052, alpha = 1 },
			{ font = "Ash Cards", x = 0.452, y = 0.05, size = 0.054, wrap = 0.53, step = 0.3, lead = 1.15, alpha = 1, r = 0.92, g = 0.78, b = 0.42,
				shadow = 0.95, spread = 1, bevel = 1, wear = 1.3, glow = 0.15 },
		},
	},
}
