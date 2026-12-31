-- Remembers, in the save, which of the named people this character has met: talked to, or fought. The game itself counts who died.
local met = {}

local wanted = {}   -- record id, lower case -> true
local coming   -- while a load begins: what its save says, { met, killed }

local function memory()
	local data = tes3.player and tes3.player.data
	if not data then return end
	data.mgexe = data.mgexe or {}
	data.mgexe.met = data.mgexe.met or {}
	return data.mgexe.met
end

local function note(mobile)
	local object = mobile and mobile.reference and mobile.reference.baseObject
	local id = object and object.id:lower()
	if not id or not wanted[id] then return end
	local m = memory()
	if m then m[id] = true end
end

--- @param ids string[]
function met.watch(ids)
	for _, id in ipairs(ids) do wanted[id:lower()] = true end
end

--- @param ids string[]
--- @return boolean
function met.any(ids)
	local m
	if coming then m = coming.met else m = memory() end
	if not m then return false end
	for _, id in ipairs(ids) do
		if m[id:lower()] then return true end
	end
	return false
end

--- @param ids string[]
--- @return boolean
function met.dead(ids)
	if coming then
		for _, id in ipairs(ids) do
			if (coming.killed[id:lower()] or 0) > 0 then return true end
		end
		return false
	end
	if not tes3.player then return false end
	for _, id in ipairs(ids) do
		if tes3.getObject(id) and tes3.getKillCount({ actor = id }) > 0 then return true end
	end
	return false
end

-- A save from before this mod: whoever is around and still remembers the talk.
local function whoIsHere(cell)
	for ref in cell:iterateReferences({ tes3.objectType.npc, tes3.objectType.creature }) do
		if ref.mobile and ref.mobile.talkedTo then note(ref.mobile) end
	end
end

--- @param people { met: table<string, boolean>, killed: table<string, number> }? nil = back to whoever is playing.
function met.of(people) coming = people end

function met.start()
	event.register(tes3.event.uiActivated, function() note(tes3ui.getServiceActor()) end, { filter = "MenuDialog" })
	event.register(tes3.event.combatStarted, function(e)
		if e.target == tes3.mobilePlayer then note(e.actor) elseif e.actor == tes3.mobilePlayer then note(e.target) end
	end)
	event.register(tes3.event.loaded, function()
		for _, cell in ipairs(tes3.getActiveCells()) do whoIsHere(cell) end
	end)
end

return met
