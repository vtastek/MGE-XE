-- The creatures' screens (layout.lua), arranged like the game's own loading pictures: one very large, cut off by the edge of the page,
-- the others small, from behind, from above, on the run. A name is a key in i18n; main.lua puts the words in.
local layout = require("mgexes.loadingScreens.layout")
local figure = layout.figure
--- names = { key, x, y, longest line }, one after the other
local function screen(id, place, names, figures)
	for _, name in ipairs(names) do name[1] = "screens." .. name[1] end
	return layout.screen(id, place, names, figures)
end

local bust = { fade0 = -0.05, fade1 = -0.3 }   -- fades into the paper below the chest
local person = { anim = "xbase_anim.kf" }      -- these move as people do
local woman = { anim = "xbase_anim_female.kf" }

return {
	screen("bonelord", "top", { { "bonelord", 0.085, 0.325 } }, {
		figure("bonelord", "idle3", 1.67, 0.40, 0.55, 0.60, 0, 0.10, 1.9, { soft = 0.06, noise = 0.10, ax = -0.1, ay = 1, az = 0.25, seed = 2, rate = 1, ["then"] = "idle" }),
		figure("bonelord", "attack3", 0.23, 0.13, 0.98, 0.95, 12, 0.40, 0.9, { pitch = 28, soft = 0.08, noise = 0.2, ax = -0.5, ay = 0.8, az = 0.5,
			seed = 5, fade0 = -0.05, fade1 = -0.3 }),
		figure("bonelord", "walkforward", 0.9, 0.86, 0.92, 1.35, -32, 0.10, 2.9, { waking = 2.6, ax = -0.75, az = 0.45, seed = 3, rate = 0.12, ["then"] = "idle3" }),
	}),
	screen("clannfear", "left", { { "clannfear", 0.45, 0.06 } }, {
		figure("clannfear", "idle3", 1.5, 0.13, 0.8, 0.32, 25, 0.3, 0.9),
		figure("clannfear", "runforward", 0.5, 0.37, 0.82, 0.26, 80, 0.3, 1.9),
		figure("clannfear", "idle2", 4, 0.81, 0.64, 0.8, -40, 0.05, 2.9),
	}),
	screen("daedroth", "lowRight", { { "daedroth", 0.42, 0.10 } }, {
		figure("daedroth", "walkforward", 2, 0.15, 0.95, 1.15, 55, 0.05, 0.9, { ["then"] = "idle2", ambient = 0.30, light = 1.6 }),
		figure("daedroth", "attack2", 0.6, 0.44, 0.68, 0.44, -60, 0.4, 1.9),
		figure("daedroth", "idle2", 2, 0.80, 0.20, 0.36, 160, 0.4, 2.9),
	}),
	screen("hunger", "left", { { "hunger", 0.46, 0.1 } }, {
		figure("hunger", "idle2", 3, 0.11, 0.82, 0.28, -45, 0.4, 0.9),
		figure("hunger", "runforward", 0.6, 0.37, 0.76, 0.36, 60, 0.2, 1.9),
		figure("hunger", "idle2", 2, 0.86, 0.76, 0.9, -15, 0.1, 2.9),
	}),
	screen("kwamaWarrior", "top", { { "kwamaForager", 0.05, 0.46 }, { "kwamaWorker", 0.21, 0.86 }, { "kwamaWarrior", 0.49, 0.55, 0.3 } }, {
		figure("kwama forager", "idle", 0.5, 0.1, 0.62, 0.075, 35, 0.1, 0.9),
		figure("kwama worker", "idle", 1, 0.35, 0.71, 0.28, 50, 0.35, 1.9),
		figure("kwama warior", "idle", 1, 0.85, 0.8, 0.95, -35, 0.05, 2.9),
	}),
	screen("netch", "lowLeft", { { "netchBetty", 0.05, 0.30 }, { "netchBull", 0.42, 0.7 } }, {
		figure("netch_betty", "idle", 1, 0.14, 0.18, 0.30, 30, 0.2, 0.9),
		figure("netch_betty", "walkforward", 2, 0.38, 0.17, 0.20, 100, 0.6, 1.9),
		figure("netch_bull", "attack3", 1.5, 0.79, 0.50, 1.05, -40, 0.05, 2.9, { pitch = -15 }),
	}),
	screen("nixHound", "top", { { "nixHound", 0.28, 0.46 } }, {
		figure("nixhound", "idle3", 1, 0.13, 0.56, 0.34, 5, 0.1, 0.9),
		figure("nixhound", "walkforward", 0.6, 0.32, 0.82, 0.2, 70, 0.4, 1.9),
		figure("nixhound", "idle3", 2.5, 0.83, 0.66, 0.5, -55, 0.0, 2.9),
	}),
	screen("ogrim", "left", { { "ogrim", 0.42, 0.3 } }, {
		figure("clannfear_daddy", "attack1", 0.4, 0.12, 0.82, 0.28, 35, 0.2, 0.9),
		figure("clannfear_daddy", "idle5", 0.6, 0.37, 0.98, 0.44, 15, 0.3, 1.9, bust),
		figure("clannfear_daddy", "idle3", 1.2, 0.82, 0.7, 1.05, -25, 0.05, 2.9),
	}),
	screen("siltStrider", "right", { { "siltStrider", 0.4, 0.08, 0.2 } }, {
		figure("siltstrider", "idle", 5, 0.17, 0.66, 1.2, 45, 0.05, 0.9),
		figure("siltstrider", "idle2", 8, 0.56, 0.79, 0.36, 85, 0.5, 1.9),
		figure("siltstrider", "idle", 15, 0.87, 0.79, 0.36, 0, 0.5, 2.9),
	}),
	screen("skeleton", "lowLeft", { { "skeleton", 0.495, 0.10 } }, {
		figure("skeleton", "runforward", 0.4, 0.13, 0.20, 0.34, 60, 0.4, 0.9, person),
		figure("skeleton", "idle2c", 1, 0.52, 0.60, 0.62, 25, 0.2, 1.9, { anim = person.anim, weapon = "w\\w_iron_claymore.nif" }),
		figure("skeleton", "idlesneak", 1, 0.82, 0.86, 1.50, -35, 0.05, 2.9, person),
	}),
	screen("sphereCenturion", "left", { { "sphereCenturion", 0.45, 0.05, 0.35 } }, {
		figure("sphere_centurions", "idle5", 0.4, 0.08, 0.84, 0.13, 0, 0.6, 0.9, { ["then"] = "idle" }),
		figure("sphere_centurions", "idle5", 5, 0.23, 0.82, 0.2, 10, 0.4, 1.4, { ["then"] = "idle" }),
		figure("sphere_centurions", "idle", 1, 0.45, 0.70, 0.40, 25, 0.2, 1.9),
		figure("sphere_centurions", "attack1", 0.5, 0.88, 0.88, 1.25, -45, 0.05, 2.9),
	}),
	screen("dreugh", "lowRight", { { "dreugh", 0.41, 0.8 } }, {
		figure("dreugh", "idle", 1, 0.20, 0.72, 1.25, 30, 0.05, 0.9),
		figure("dreugh", "walkforward", 2, 0.52, 0.17, 0.18, 80, 0.4, 1.9),
		figure("dreugh", "idle3", 1, 0.87, 0.17, 0.3, -20, 0.2, 2.9, bust),
	}),
	screen("atronachs", "lowLeft", { { "atronachFire", 0.03, 0.05, 0.25 }, { "atronachStorm", 0.36, 0.06, 0.3 }, { "atronachFrost", 0.84, 0.05, 0.25 } }, {
		figure("atronach_fire", "idle2", 2, 0.22, 0.19, 0.34, 25, 0.1, 0.9),
		figure("atronach_storm", "idle2", 2, 0.56, 0.52, 0.80, 10, 0.2, 1.9),
		figure("atronach_frost", "attack1", 0.6, 0.86, 0.72, 0.85, -35, 0.05, 2.9),
	}),
	screen("bonewalker", "right", { { "bonewalkerLesser", 0.39, 0.08, 0.2 }, { "bonewalkerGreater", 0.66, 0.9 } }, {
		figure("bonewalker", "idle2", 2, 0.17, 0.85, 1.45, 35, 0.05, 0.9),
		figure("bonewalker", "walkforward", 1, 0.55, 0.74, 0.34, 150, 0.4, 1.9),
		figure("greatbonewalker", "idle3", 1, 0.82, 0.76, 0.28, -30, 0.1, 2.9),
	}),
	screen("centurionSpider", "right", { { "centurionSpider", 0.08, 0.2 } }, {
		figure("g_centurionspider", "idle3", 1, 0.27, 0.6, 0.42, 30, 0.05, 0.9, { pitch = 12 }),
		figure("g_centurionspider", "walkforward", 2, 0.73, 0.76, 0.18, 0, 0.6, 1.9, { pitch = 80 }),
		figure("g_centurionspider", "attack1", 0.5, 0.90, 0.72, 0.24, -40, 0.4, 2.9),
	}),
	screen("cliffRacer", "left", { { "cliffRacer", 0.42, 0.55 } }, {
		figure("cliffracer", "walkforward", 0.5, 0.14, 0.82, 0.24, 80, 0.4, 0.9),
		figure("cliffracer", "runforward", 1, 0.60, 0.20, 0.20, 20, 0.4, 1.9, { pitch = 60 }),
		figure("cliffracer", "idle", 1, 0.8, 0.72, 0.62, -25, 0.05, 2.9, { ambient = 0.35, ly = 0.2, lz = 0.9, light = 1.5 }),
	}),
	screen("dremora", "lowRight", { { "dremora", 0.46, 0.10 } }, {
		figure("dremora", "idle2", 2, 0.17, 1.02, 1.75, 30, 0.05, 0.9, { anim = person.anim, ambient = 0.30, light = 1.6 }),
		figure("dremora", "walkforward", 0.4, 0.47, 0.60, 0.58, 65, 0.3, 1.9, { anim = person.anim, ambient = 0.25 }),
		figure("dremora", "idle3", 1, 0.80, 0.20, 0.36, 155, 0.3, 2.9, { anim = person.anim, ambient = 0.25 }),
	}),
	screen("goldenSaint", "left", { { "goldenSaint", 0.45, 0.10 } }, {
		figure("golden saint", "walkforward", 0.4, 0.12, 0.82, 0.3, 75, 0.4, 0.9, woman),
		figure("golden saint", "idle2", 2, 0.47, 0.62, 0.62, 20, 0.2, 1.9, person),
		figure("golden saint", "idle", 1, 0.82, 1.05, 1.75, -30, 0.05, 2.9, person),
	}),
	screen("alit", "right", { { "alit", 0.45, 0.10 } }, {
		figure("duskyalit", "idle2", 2, 0.23, 0.62, 0.85, 50, 0.05, 0.9),
		figure("duskyalit", "idle3", 2, 0.62, 0.78, 0.30, 0, 0.4, 1.9),
		figure("duskyalit", "walkforward", 0.6, 0.87, 0.76, 0.32, -65, 0.3, 2.9),
	}),
	screen("guar", "lowLeft", { { "guar", 0.72, 0.3 } }, {
		figure("guar", "walkforward", 0.6, 0.17, 0.19, 0.26, 70, 0.3, 0.9),
		figure("guar", "idle4", 1, 0.56, 0.17, 0.24, 20, 0.2, 1.9),
		figure("guar", "idle3", 1, 0.82, 0.71, 0.42, -55, 0.05, 2.9),
	}),
	screen("kagouti", "right", { { "kagouti", 0.38, 0.14 } }, {
		figure("leastkagouti", "idle2", 2, 0.2, 0.66, 0.85, 30, 0.05, 0.9),
		figure("leastkagouti", "walkforward", 0.6, 0.66, 0.8, 0.26, 80, 0.3, 1.9),
		figure("leastkagouti", "attack1", 0.4, 0.88, 0.76, 0.32, -30, 0.3, 2.9),
	}),
	screen("mudcrab", "left", { { "mudcrab", 0.44, 0.24 } }, {
		figure("cavemudcrab", "knockout", 1, 0.12, 0.82, 0.13, 20, 0.4, 0.9),
		figure("cavemudcrab", "walkforward", 1, 0.32, 0.78, 0.19, 60, 0.4, 1.9),
		figure("cavemudcrab", "idle", 1, 0.76, 0.66, 0.62, -20, 0.05, 2.9),
	}),
	screen("rat", "right", { { "rat", 0.4, 0.26 } }, {
		figure("rust rat", "idle2", 3, 0.22, 0.68, 0.38, 55, 0.05, 0.9),
		figure("rust rat", "walkforward", 0.8, 0.63, 0.84, 0.12, 85, 0.4, 1.9),
		figure("rust rat", "idle4", 2, 0.89, 0.78, 0.18, -25, 0.3, 2.9),
	}),
	screen("scamp", "lowRight", { { "scamp", 0.42, 0.10 } }, {
		figure("scamp_fetch", "idle2", 2, 0.13, 0.86, 1.2, 35, 0.05, 0.9),
		figure("scamp_fetch", "walkforward", 1, 0.47, 0.64, 0.36, 155, 0.4, 1.9),
		figure("scamp_fetch", "attack1", 0.4, 0.80, 0.18, 0.33, -35, 0.3, 2.9),
	}),
	screen("scrib", "lowLeft", { { "scrib", 0.66, 0.12 } }, {
		figure("minescrib", "walkforward", 1, 0.18, 0.20, 0.17, 80, 0.4, 0.9),
		figure("minescrib", "idle", 1, 0.55, 0.22, 0.20, 0, 0.3, 1.9, { pitch = 70 }),
		figure("minescrib", "idle2", 1, 0.78, 0.66, 0.60, -40, 0.05, 2.9),
	}),
	screen("slaughterfish", "left", { { "slaughterfish", 0.62, 0.28 }, { "slaughterfishSmall", 0.05, 0.8 } }, {
		figure("babelfish", "idle", 1, 0.13, 0.72, 0.1, 80, 0.3, 0.9),
		figure("babelfish", "walkforward", 0.5, 0.4, 0.8, 0.11, 40, 0.4, 1.9),
		figure("slaughterfish", "attack1", 1, 0.76, 0.56, 0.23, -55, 0.05, 2.9),
	}),
	screen("steamCenturion", "right", { { "steamCenturion", 0.4, 0.08, 0.2 } }, {
		figure("steam_centurions", "idle2", 1, 0.17, 0.82, 1.3, 35, 0.05, 0.9),
		figure("steam_centurions", "walkforward", 1, 0.58, 0.72, 0.36, 70, 0.5, 1.9),
		figure("steam_centurions", "attack2", 0.5, 0.87, 0.78, 0.32, -25, 0.3, 2.9),
	}),
	screen("wingedTwilight", "lowLeft", { { "wingedTwilight", 0.34, 0.05, 0.2 } }, {
		figure("wingedtwilight", "walkforward", 0.7, 0.18, 0.20, 0.32, 40, 0.4, 0.9),
		figure("wingedtwilight", "idle3", 2, 0.5, 0.32, 0.34, 160, 0.3, 1.9),
		figure("wingedtwilight", "idle2", 1, 0.83, 0.68, 1.10, -30, 0.05, 2.9),
	}),
	screen("durzog", "top", { { "durzog", 0.31, 0.47 } }, {
		figure("durzog", "idle3", 2, 0.11, 0.56, 0.28, 15, 0.3, 0.9),
		figure("durzog", "walkforward", 0.6, 0.35, 0.83, 0.2, 75, 0.4, 1.9),
		figure("durzog", "idle2", 2, 0.82, 0.74, 0.5, -35, 0.05, 2.9),
	}),
}
