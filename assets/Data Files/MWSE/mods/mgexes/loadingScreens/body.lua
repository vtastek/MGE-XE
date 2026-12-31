-- What a person looks like, for MGE XES's host: the skeleton and every mesh on it, as the game would dress them. Taken from the
-- game's own records, so body and clothing replacers show. "skeleton|animation|slot:mesh|slot:mesh ..." (screen key `body`).
local body = {}

local slot = tes3.activeBodyPart
local skin = {   -- a race's part -> where it goes
	{ "neck", slot.neck }, { "chest", slot.chest }, { "groin", slot.groin }, { "hands", slot.rightHand, slot.leftHand },
	{ "wrist", slot.rightWrist, slot.leftWrist }, { "forearm", slot.rightForearm, slot.leftForearm },
	{ "upperArm", slot.rightUpperArm, slot.leftUpperArm }, { "foot", slot.rightFoot, slot.leftFoot },
	{ "ankle", slot.rightAnkle, slot.leftAnkle }, { "knee", slot.rightKnee, slot.leftKnee },
	{ "upperLeg", slot.rightUpperLeg, slot.leftUpperLeg }, { "clavicle", slot.rightPauldron, slot.leftPauldron }, { "tail", slot.tail },
}
-- What is worn over what, outermost first, and which places a robe or skirt covers.
local armor, clothing = tes3.armorSlot, tes3.clothingSlot
local order = {
	{ "c", clothing.robe, { slot.groin, slot.rightUpperLeg, slot.leftUpperLeg, slot.rightKnee, slot.leftKnee, slot.rightUpperArm,
		slot.leftUpperArm, slot.rightForearm, slot.leftForearm, slot.chest } },
	{ "c", clothing.skirt, { slot.groin, slot.rightUpperLeg, slot.leftUpperLeg } },
	{ "a", armor.helmet, { slot.hair } }, { "a", armor.cuirass }, { "a", armor.greaves }, { "a", armor.leftPauldron }, { "a", armor.rightPauldron },
	{ "a", armor.boots }, { "a", armor.leftGauntlet }, { "a", armor.rightGauntlet }, { "a", armor.leftBracer }, { "a", armor.rightBracer },
	{ "a", armor.shield }, { "c", clothing.shoes }, { "c", clothing.leftGlove }, { "c", clothing.rightGlove }, { "c", clothing.shirt }, { "c", clothing.pants },
}
local bothHands = {}   -- weapons that leave no hand for a shield
for _, n in ipairs({ "longBladeTwoClose", "bluntTwoClose", "bluntTwoWide", "spearTwoWide", "axeTwoHand", "marksmanBow", "marksmanCrossbow" }) do
	bothHands[tes3.weaponType[n]] = true
end

--- @param npc tes3npc
--- @return string? body, tes3weapon? weapon
function body.of(npc)
	local race, female, beast = npc.race, npc.female, npc.race.isBeast
	local worn, weapon = {}, nil
	for _, stack in pairs(npc.inventory) do
		local item = stack.object
		local kind = item.objectType == tes3.objectType.armor and "a" or item.objectType == tes3.objectType.clothing and "c"
		if kind and not (beast and not item.isUsableByBeasts) then
			local key = kind .. item.slot
			if not worn[key] or item.value > worn[key].value then worn[key] = item end
		elseif item.objectType == tes3.objectType.weapon and item.type <= tes3.weaponType.marksmanCrossbow then
			if not weapon or item.value > weapon.value then weapon = item end
		end
	end

	local places = {}   -- slot -> mesh; false = covered
	local function put(where, part)
		if places[where] == nil and part and part.mesh and part.mesh ~= "" then places[where] = part.mesh end
	end
	for _, o in ipairs(order) do
		local item = worn[o[1] .. o[2]]
		if item then
			for _, part in pairs(item.parts) do
				if part.valid ~= false and part.type and part.type >= 0 and part.type <= slot.tail then
					put(part.type, female and part.female or part.male)
				end
			end
			for _, where in ipairs(o[3] or {}) do
				if places[where] == nil then places[where] = false end
			end
		end
	end
	put(slot.head, npc.head)
	put(slot.hair, npc.hair)
	local own, other = race.maleBody, race.femaleBody
	if female then own, other = other, own end
	for _, s in ipairs(skin) do
		for i = 2, #s do put(s[i], own[s[1]] or other[s[1]]) end
	end
	if weapon then
		places[slot.weapon] = weapon.mesh
		if bothHands[weapon.type] then places[slot.shield] = nil end
	end
	if not places[slot.head] then return end

	local out = { beast and "base_animkna.nif" or female and "base_anim_female.nif" or "base_anim.nif", beast and "xbase_animkna.kf" or "xbase_anim.kf" }
	for where = 0, slot.tail do
		if places[where] then out[#out + 1] = where .. ":" .. places[where] end
	end
	return table.concat(out, "|"), weapon
end

return body
