-- What our screens have in common. A figure's keys are the host's (mgeHost64/loadscreen.cpp, FigDesc and TextDesc): x and y in
-- fractions of the screen, h in screen heights. Meshes are paths under Data Files\Meshes, images under Data Files\Textures.
-- Every figure starts as a pen drawing, more or less of it already in 3D (`front`), and stands still. They wake one after the
-- other, in another order every time (`shuffle`: the `wake` times change places).
local layout = {}

local art = "mgexes\\loadingScreens\\"

--- One figure: the mesh under Meshes\r (nil = the screen's body), the pose it is held in, where it stands, how far the 3D has come;
--- `more` = whatever else it needs. Awake it goes on idling, the way it was held if that was an idle.
function layout.figure(mesh, group, time, x, y, h, yaw, front, wake, more)
	local f = { mesh = mesh and "r\\" .. mesh .. ".nif", group = group, time = time, x = x, y = y, h = h, yaw = yaw, front = front, wake = wake,
		["then"] = group:find("^idle") and group or nil, waking = 2.3, soft = 0.07, noise = 0.16, seed = math.floor(x * 97 + y * 31), ax = yaw < 0 and -0.6 or 0.6, ay = 0.75, az = 0.4 }
	for k, v in pairs(more or {}) do f[k] = v end
	return f
end

-- Where the logo and the hint go. The rest of the page is the figures': a very large one on the other side, small ones round the words.
-- Nothing of ours stands at the bottom in the middle: Morrowind's bar does.
local places = {
	top = { logo = { 0.04, 0.04 }, hint = { 0.452, 0.05, 0.50, 0.36 } },          -- both along the top, the logo left
	left = { logo = { 0.04, 0.04 }, hint = { 0.065, 0.24, 0.54, 0.36 } },         -- the hint under the logo
	right = { logo = { 0.56, 0.04 }, hint = { 0.60, 0.24, 0.56, 0.36 } },
	lowLeft = { logo = { 0.04, 0.70 }, hint = { 0.065, 0.40, 0.54, 0.29 } },      -- the hint over the logo
	lowRight = { logo = { 0.56, 0.70 }, hint = { 0.60, 0.40, 0.54, 0.29 } },
}

--- place = one of the above. names = { { say, x, y, longest line in screen heights }, ... }, each beside its figure.
function layout.screen(id, place, names, figures)
	local at = places[place]
	local screen = {
		id = "mgexes:" .. id,
		background = art .. "Background01.dds",
		shuffle = 1,
		figures = figures,
		images = { { file = art .. "Logo.dds", x = at.logo[1], y = at.logo[2], w = 0.40 } },
		texts = {},
	}
	-- name: which text it is, for the "show names" option. A text without `say` is where the hint goes.
	for i, name in ipairs(names) do
		screen.texts[i] = { name = true, say = name[1], x = name[2], y = name[3], size = 0.052, wrap = name[4] or 0.6, lead = 0.95, alpha = 1 }
	end
	table.insert(screen.texts, { font = "Ash Cards", x = at.hint[1], y = at.hint[2], size = 0.054, wrap = at.hint[3], tall = at.hint[4], step = 0.3,
		lead = 1.15, alpha = 1, r = 0.92, g = 0.78, b = 0.42, shadow = 0.95, spread = 1, bevel = 1, wear = 1.3, glow = 0.15 })
	return screen
end

--- "Press E to continue", where Morrowind's bar was.
function layout.prompt(say)
	return { font = "Ash Cards", say = say, prompt = 1, mid = 1, x = 0.5, y = 0.915, size = 0.046, wrap = 1.2, alpha = 1, r = 0.92, g = 0.78, b = 0.42, shadow = 0.95, spread = 1, bevel = 1, glow = 0.1 }
end

--- A still picture over the whole screen, whatever its shape, as Morrowind shows it.
function layout.still(id, file)
	return { id = id, dark = 1, mist = 0, images = { { file = file, x = 0, y = 0, w = 1, h = 1 } } }
end

-- The light on somebody with a name of their own, after the official wallpapers: black all round, a strong coloured light from one
-- side and another colour from behind on the other. first and second: red, green, blue.
local lights = {
	{ { 1.00, 0.58, 0.24 }, { 0.16, 0.80, 0.26 } },   -- fire and green
	{ { 1.00, 0.76, 0.40 }, { 0.22, 0.42, 1.00 } },   -- lamp and blue
	{ { 1.00, 0.50, 0.22 }, { 0.10, 0.62, 0.85 } },   -- fire and sea
	{ { 0.62, 0.86, 0.82 }, { 1.00, 0.42, 0.14 } },   -- moon and embers
	{ { 0.96, 0.82, 0.52 }, { 0.10, 0.66, 0.60 } },   -- lamp and teal
}

--- One figure alone on black. The light from the front begins low and from the side, and is there within a second.
--- right = the logo in the right corner, the figure on the left. number picks the lights.
--- dead = the figure lies across the lower half, cold light from above, and nothing moves.
function layout.stage(id, right, say, number, figure, dead)
	local pair = lights[number % #lights + 1]
	local first, second = pair[1], pair[2]
	local side = right and 1 or -1
	for k, v in pairs({
		lx = -0.75 * side, ly = 0.45, lz = 0.62, lr = first[1], lg = first[2], lb = first[3], light = 2.1, ambient = 0.03, spec = 0.30,
		sx = 0.95 * side, sy = 0.25, sz = -0.35, sr = second[1], sg = second[2], sb = second[3], second = 2.4,
		fade0 = -9, fade1 = -10, wake = 2.0, waking = 2.4,
	}) do
		if figure[k] == nil then figure[k] = v end
	end
	if dead then
		for k, v in pairs({ lx = -0.35 * side, ly = 0.9, lz = 0.25, lr = 0.50, lg = 0.68, lb = 0.95, light = 2.6, second = 1.1, sz = -0.6, wake = -1, dawning = 1.5 }) do figure[k] = v end
	end
	local x, wrap = right and 0.56 or 0.06, 0.62
	return {
		id = "mgexes:" .. id,
		dark = 1,
		figures = { figure },
		images = { { file = art .. "Logo.dds", x = x, y = 0.06, w = 0.38 } },
		texts = {
			{ name = true, say = say, x = dead and (right and 0.06 or 0.56) or x + 0.02, y = dead and 0.075 or 0.26, size = 0.058, wrap = wrap, lead = 0.95, alpha = 1, r = 0.80, g = 0.77, b = 0.70, glow = 0 },
			{ font = "Ash Cards", x = dead and (right and 0.06 or 0.56) or x + 0.02, y = dead and 0.21 or 0.66, size = dead and 0.045 or 0.050, wrap = wrap, step = 0, lead = 1.15, alpha = 1,
				r = 0.92, g = 0.78, b = 0.42, shadow = 0, bevel = 1, wear = 1.3, glow = 0 },
		},
	}
end

return layout
