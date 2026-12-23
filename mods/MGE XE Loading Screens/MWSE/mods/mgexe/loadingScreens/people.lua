--[[
	Who is drawn. Ordinary people always; the ones with a name of their own only when the player's character has met them, so that
	no screen tells what the story has yet to (met.lua). ids: the same person's records, the first one there is drawn.
	name = a key under "screens" in i18n; without it the game's own name is used.
	pose = how somebody is held on the dark stage (portrait.lua, held); without it with the weapon in hand, if there is one.
	figure = keys of the figure there that differ from everybody else's; dead = the same for how they lie once they are dead
	(false: nothing to show then). deadIds = whose death counts, where it is not any of `ids`.
	groups = a creature's animations when it has no plain idle and walk.
]]
return {
	-- One of each race.
	{ id = "ordinator", ids = { "ordinator wander" }, name = "ordinator" },
	{ id = "imperialGuard", ids = { "imperial guard" }, name = "imperialGuard" },
	{ id = "slave", ids = { "khajit slave male" }, name = "slave" },
	{ id = "hunter", ids = { "nine_toes" }, name = "hunter" },
	{ id = "warrior", ids = { "burul gro-orbuma" }, name = "warrior" },
	{ id = "barbarian", ids = { "maering" }, name = "barbarian" },
	{ id = "eggMiner", ids = { "dinok" }, name = "eggMiner" },
	{ id = "healer", ids = { "derelle ysciele" }, name = "healer" },
	{ id = "mage", ids = { "tunengore" }, name = "mage" },
	{ id = "archer", ids = { "aglaril" }, name = "archer" },

	-- Once met.
	{ id = "vivec", ids = { "vivec_god" }, groups = { "idle2" }, dead = false, met = true },
	{ id = "dagothUr", ids = { "dagoth_ur_1", "dagoth_ur_2" }, deadIds = { "dagoth_ur_2" }, met = true },
	{ id = "yagrumBagarn", ids = { "yagrum bagarn" }, figure = { x = 0.84, h = 1.45, y = 0.92 }, dead = { x = 0.5, y = 0.70, h = 0.95, yaw = -25, pitch = 12 }, met = true },
	{ id = "almalexia", ids = { "almalexia", "Almalexia_warrior" }, met = true },
	{ id = "creeper", ids = { "scamp_creeper" }, figure = { x = 0.86, h = 1.55, y = 0.98 }, met = true },
	{ id = "caiusCosades", ids = { "caius cosades" }, pose = "fists", met = true },
	{ id = "jiub", ids = { "chargen name" }, pose = "stand", met = true },
	{ id = "sellusGravius", ids = { "chargen captain" }, met = true },
	{ id = "fargoth", ids = { "fargoth" }, pose = "hands", met = true },
	{ id = "arrille", ids = { "arrille" }, pose = "hands", met = true },
	{ id = "divaythFyr", ids = { "divayth fyr" }, pose = "ward", met = true },
	{ id = "helseth", ids = { "King Hlaalu Helseth" }, pose = "think", met = true },
	{ id = "barenziah", ids = { "barenziah" }, pose = "wave", met = true },
	{ id = "crassiusCurio", ids = { "crassius curio" }, pose = "muse", met = true },
	{ id = "vedamDren", ids = { "Vedam Dren" }, pose = "stand", met = true },
	{ id = "orvasDren", ids = { "Orvas Dren Druglord" }, met = true },
	{ id = "athynSarethi", ids = { "athyn sarethi" }, figure = { x = 0.80, h = 2.3, y = 1.27 }, pose = "brood", met = true },
	{ id = "bolvynVenim", ids = { "bolvyn venim" }, met = true },
	{ id = "gothren", ids = { "gothren" }, pose = "gather", met = true },
	{ id = "aryon", ids = { "aryon" }, pose = "spell", met = true },
	{ id = "therana", ids = { "therana" }, pose = "cast", met = true },
	{ id = "dratha", ids = { "dratha" }, pose = "ward", met = true },
	{ id = "neloth", ids = { "neloth" }, pose = "spell", met = true },
	{ id = "baladas", ids = { "baladas demnevanni" }, pose = "think", met = true },
	{ id = "nibaniMaesa", ids = { "nibani maesa" }, pose = "spell", met = true },
	{ id = "sulMatuul", ids = { "sul-matuul" }, met = true },
	{ id = "tholerSaryoni", ids = { "tholer saryoni" }, pose = "gather", met = true },
	{ id = "mehraMilo", ids = { "mehra milo" }, pose = "hands", met = true },
	{ id = "trebonius", ids = { "trebonius artorius" }, pose = "cast", met = true },
	{ id = "ranisAthrys", ids = { "ranis athrys" }, pose = "ward", met = true },
	{ id = "ajira", ids = { "ajira" }, pose = "hands", met = true },
	{ id = "jimStacey", ids = { "stacey" }, pose = "muse", met = true },
	{ id = "habasi", ids = { "habasi" }, met = true },
	{ id = "eydis", ids = { "eydis fire-eye" }, met = true },
	{ id = "larriusVarro", ids = { "larrius varro" }, met = true },
	{ id = "hasphat", ids = { "hasphat antabolis" }, pose = "fists", met = true },
	{ id = "umbra", ids = { "umbra" }, met = true },
	{ id = "maiq", ids = { "m'aiq" }, pose = "think", met = true },
	{ id = "falxCarius", ids = { "falx carius", "falx carius2" }, met = true },
	{ id = "huleeya", ids = { "huleeya" }, met = true },
	{ id = "mudcrabMerchant", ids = { "mudcrab_unique" }, name = "mudcrabMerchant", figure = { x = 0.74, y = 0.60, h = 0.5, pitch = 8 }, dead = { yaw = -30, y = 0.68, h = 0.75 }, met = true },
}
