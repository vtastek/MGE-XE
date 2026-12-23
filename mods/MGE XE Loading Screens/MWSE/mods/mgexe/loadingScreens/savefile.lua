-- What a save says about the people in it, before it is loaded: the loading screen is for the character that is coming, not for the
-- one that was played last (or for nobody, at the main menu). A save is a row of records: 4 letters, the size of what follows after
-- 16 bytes, and inside them the same again with 8 bytes.
local savefile = {}

local function u32(data, at)   -- at = 0 for the first byte
	local a, b, c, d = data:byte(at + 1, at + 4)
	return a + b * 0x100 + c * 0x10000 + d * 0x1000000
end

--- @param path string
--- @return table<string, boolean>? met The record ids met.lua had noted.
--- @return table<string, number>? killed The game's own death counts, by record id in lower case.
function savefile.people(path)
	local file = io.open(path, "rb")
	if not file then return end
	local data = file:read("*a")
	file:close()
	if data:sub(1, 4) ~= "TES3" then return end

	local met, killed = {}, {}
	local at, size = 0, #data
	while at + 16 <= size do
		local kind, length = data:sub(at + 1, at + 4), u32(data, at + 4)
		local from, to = at + 16, at + 16 + length
		if to > size then return end
		if kind == "KLST" then
			local id
			while from + 8 <= to do
				local what, n = data:sub(from + 1, from + 4), u32(data, from + 4)
				if what == "KNAM" then
					id = data:sub(from + 9, from + 8 + n):match("^%Z*"):lower()
				elseif what == "CNAM" and id then
					killed[id] = u32(data, from + 8)
				end
				from = from + 8 + n
			end
		elseif kind == "REFR" then
			-- The player's own: the frame number, then the name. What mods keep for the player is a text in it.
			local name = data:find("PlayerSaveGame", from + 1, true)
			if name and name <= from + 40 then
				local lua = data:find("LUAT", from + 1, true)
				if lua and lua < to then
					local ok, kept = pcall(json.decode, data:sub(lua + 8, lua + 7 + u32(data, lua + 3)):match("^%Z*"))
					met = ok and type(kept) == "table" and kept.mgexe and kept.mgexe.met or {}
				end
			end
		end
		at = to
	end
	return met, killed
end

return savefile
