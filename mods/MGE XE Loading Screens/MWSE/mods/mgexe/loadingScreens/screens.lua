-- The creatures' screens (layout.lua). A name is a key in i18n; main.lua puts the words in.
local layout = require("mgexe.loadingScreens.layout")
local figure = layout.figure
local function screen(id, right, name, figures) return layout.screen(id, right, "screens." .. id, name, figures) end

local bust = { fade0 = -0.05, fade1 = -0.3 }   -- fades into the paper below the chest
local person = "xbase_anim.kf"                 -- the skeleton moves as people do

return {
	screen("bonelord", false, { 0.085, 0.325 }, {
		figure("bonelord", "idle3", 1.67, 0.40, 0.55, 0.60, 0, 0.10, 1.9, { soft = 0.06, noise = 0.10, ax = -0.1, ay = 1, az = 0.25, seed = 2, rate = 1, ["then"] = "idle" }),
		figure("bonelord", "attack3", 0.23, 0.13, 0.98, 0.95, 12, 0.40, 0.9, { pitch = 28, soft = 0.08, noise = 0.2, ax = -0.5, ay = 0.8, az = 0.5,
			seed = 5, fade0 = -0.05, fade1 = -0.3 }),
		figure("bonelord", "walkforward", 0.9, 0.83, 0.84, 1.58, -32, 0.10, 2.9, { waking = 2.6, ax = -0.75, az = 0.45, seed = 3, rate = 0.12, ["then"] = "idle3" }),
	}),
	screen("clannfear", true, { 0.05, 0.08 }, {
		figure("clannfear", "idle2", 4, 0.17, 0.62, 0.80, 40, 0.05, 0.9),
		figure("clannfear", "runforward", 0.5, 0.52, 0.79, 0.32, 80, 0.3, 1.9),
		figure("clannfear", "idle3", 1.5, 0.86, 0.79, 0.38, -30, 0.1, 2.9),
	}),
	screen("daedroth", false, { 0.24, 0.36 }, {
		figure("daedroth", "idle2", 2, 0.13, 0.66, 0.62, 25, 0.1, 0.9),
		figure("daedroth", "attack2", 0.6, 0.40, 0.75, 0.42, -60, 0.4, 1.9),
		figure("daedroth", "walkforward", 2, 0.85, 1.02, 1.12, -62, 0.05, 2.9, { ["then"] = "idle2" }),
	}),
	screen("hunger", true, { 0.40, 0.10 }, {
		figure("hunger", "runforward", 0.6, 0.17, 0.56, 0.62, 60, 0.1, 0.9),
		figure("hunger", "idle2", 3, 0.51, 0.88, 0.19, -45, 0.4, 1.9),
		figure("hunger", "idle4", 1.5, 0.85, 1.02, 0.70, -10, 0.2, 2.9, bust),
	}),
	screen("kwamaWarrior", false, { 0.075, 0.27 }, {
		figure("kwama forager", "idle", 0.5, 0.115, 0.90, 0.09, 35, 0.1, 0.9),
		figure("kwama worker", "idle", 1, 0.40, 0.70, 0.31, 50, 0.35, 1.9),
		figure("kwama warior", "idle", 1, 0.86, 0.70, 0.96, -35, 0.05, 2.9),
	}),
	screen("netch", false, { 0.075, 0.27 }, {
		figure("netch_betty", "idle", 1, 0.13, 0.68, 0.46, 30, 0.1, 0.9),
		figure("netch_bull", "walkforward", 2, 0.40, 0.75, 0.42, 60, 0.6, 1.9),
		figure("netch_bull", "attack3", 1.5, 0.87, 0.58, 0.90, -40, 0.05, 2.9, { pitch = -15 }),
	}),
	screen("nixHound", true, { 0.06, 0.08 }, {
		figure("nixhound", "idle3", 2.5, 0.23, 0.58, 0.52, 60, 0.0, 0.9),
		figure("nixhound", "walkforward", 0.6, 0.63, 0.82, 0.25, -55, 0.4, 1.9),
		figure("nixhound", "idle3", 1, 0.88, 0.80, 0.30, 0, 0.1, 2.9),
	}),
	screen("ogrim", false, { 0.075, 0.27 }, {
		figure("clannfear_daddy", "attack1", 0.4, 0.13, 0.68, 0.52, 35, 0.1, 0.9),
		figure("clannfear_daddy", "idle5", 0.6, 0.41, 0.76, 0.42, 15, 0.4, 1.9),
		figure("clannfear_daddy", "idle3", 1.2, 0.85, 0.82, 1.10, -25, 0.05, 2.9),
	}),
	screen("siltStrider", true, { 0.40, 0.10 }, {
		figure("siltstrider", "idle", 5, 0.20, 0.58, 1.05, 45, 0.05, 0.9),
		figure("siltstrider", "idle2", 8, 0.56, 0.79, 0.36, 85, 0.5, 1.9),
		figure("siltstrider", "idle", 15, 0.87, 0.79, 0.36, 0, 0.5, 2.9),
	}),
	screen("skeleton", false, { 0.24, 0.36 }, {
		figure("skeleton", "idle2c", 1, 0.12, 0.66, 0.60, 35, 0.1, 0.9, { anim = person }),
		figure("skeleton", "runforward", 0.4, 0.40, 0.75, 0.42, 60, 0.5, 1.9, { anim = person }),
		figure("skeleton", "idlesneak", 1, 0.83, 0.74, 1.10, -35, 0.05, 2.9, { anim = person }),
	}),
	screen("sphereCenturion", false, { 0.24, 0.36 }, {
		figure("sphere_centurions", "idle", 1, 0.12, 0.68, 0.52, 25, 0.1, 0.9),
		figure("sphere_centurions", "idle5", 0.4, 0.31, 0.84, 0.17, 0, 0.6, 1.9, { ["then"] = "idle" }),
		figure("sphere_centurions", "idle5", 5, 0.45, 0.82, 0.23, 10, 0.4, 2.4, { ["then"] = "idle" }),
		figure("sphere_centurions", "attack1", 0.5, 0.86, 0.86, 1.15, -45, 0.05, 2.9),
	}),
	screen("dreugh", true, { 0.38, 0.09 }, {
		figure("dreugh", "idle", 1, 0.20, 0.82, 1.35, 30, 0.05, 0.9),
		figure("dreugh", "walkforward", 2, 0.52, 0.84, 0.16, 70, 0.3, 1.9),
		figure("dreugh", "idle3", 1, 0.86, 1.03, 0.85, -20, 0.2, 2.9, bust),
	}),
}
