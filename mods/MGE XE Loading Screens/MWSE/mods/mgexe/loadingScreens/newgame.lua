--[[
	A new game out of the main menu: MGE XE looks up from the vista to the moons, a storm closes over them, and it dives to the prison ship on
	her way to Seyda Neen, in through her stern. Morrowind loads under the last seconds; then all is black and its film comes, as always. A key or a click
	ends it at once.
]]
local config = require("mgexe.loadingScreens.config")
local interop = require("mgexe.loadingScreens.interop")
local newgame = {}

local STORM, DOWN, LOAD = 3, 4, 5   -- parts of the way (voyage.h)
local SHIP = { "x\\Ex_DE_ship.NIF", "x\\Ex_DE_ship_oarleft.NIF", "x\\Ex_DE_ship_oarright.NIF" }

local function shapes(node, out)
	if not node or node.appCulled or node:isInstanceOfType(ni.type.RootCollisionNode) then return out end
	if node:isInstanceOfType(ni.type.NiTriShape) then
		out[#out + 1] = node
	elseif node.children then
		for _, child in ipairs(node.children) do shapes(child, out) end
	end
	return out
end

-- Hands one shape over in the ship's own space; gives back how far to the stern it goes.
local function send(shape)
	local ffi = require("ffi")
	local data, base = shape.data, shape.texturingProperty and shape.texturingProperty.baseMap
	local texture = base and base.texture and base.texture.fileName
	if not texture or data.vertexCount < 3 or #data.normals == 0 or #data.texCoords == 0 then return 0 end
	local n, m = data.vertexCount, shape.worldTransform
	local v, c = ffi.new("MGEFlyVertex[?]", n), #data.colors > 0 and data.colors
	local vertices, normals, coords, stern = data.vertices, data.normals, data.texCoords, 0
	for i = 1, n do
		local p, d, t, o = m * vertices[i], m.rotation * normals[i], coords[i], v[i - 1]
		o.x, o.y, o.z, o.nx, o.ny, o.nz, o.u, o.v = p.x, p.y, p.z, d.x, d.y, d.z, t.x, t.y
		o.color = c and c[i].a * 0x1000000 + c[i].r * 0x10000 + c[i].g * 0x100 + c[i].b or 0xFFFFFFFF
		if p.z > 200 then stern = math.max(stern, p.y) end   -- her cabins, not the rudder
	end
	local triangles = data.triangles
	local index = ffi.new("unsigned short[?]", #triangles * 3)
	for i = 1, #triangles do
		local t = triangles[i].vertices
		for k = 0, 2 do index[(i - 1) * 3 + k] = t[k + 1] end
	end
	local alpha = shape.alphaProperty
	local test = alpha and bit.band(alpha.propertyFlags, 0x200) ~= 0 and alpha.alphaTestRef / 255 or alpha and 0.5 or 0
	interop.shipPart(v, n, index, #triangles * 3, texture, test, c ~= false)
	return stern
end

local function sail()
	local stern = 0
	for _, path in ipairs(SHIP) do
		local mesh = tes3.loadMesh(path)
		if mesh then
			mesh:update()
			for _, shape in ipairs(shapes(mesh, {})) do stern = math.max(stern, send(shape)) end
		end
	end
	return interop.voyage(stern, 330)
end

local function play(id, loop, volume)
	local sound = tes3.getSound(id)
	if sound then sound:play(loop and 1 or 0, volume, 1, true) end
	return sound
end

local heard = {}
local function quiet()
	for _, sound in ipairs(heard) do sound:stop() end
	heard = {}
end
event.register(tes3.event.cellChanged, quiet)   -- the ship's hold is there, the film comes next
event.register(tes3.event.loaded, quiet)

function newgame.start()
	local ok, going = true, false
	if config.newGame and config.menuVistas and interop.canSail() then ok, going = pcall(sail) end
	if not ok then mwse.log("[MGE XE Loading Screens] no way to the ship: %s", going) end
	if not ok or not going then return interop.newGame() end
	local thunder, rain, boat, strikes = { "Thunder0", "Thunder1", "Thunder2", "Thunder3" }, nil, nil, 0
	local fine, why = pcall(function()
		while true do
			local part, struck = interop.voyageStep()
			if part == 0 then return quiet() end
			if part >= STORM and not rain then rain = play("rain heavy", true, 0.8); heard[#heard + 1] = rain end
			if part >= DOWN and not boat then boat = play("Boat Hull", true, 0.9); heard[#heard + 1] = boat; play("sound_boat_creak", false, 1) end
			if part == LOAD then return end
			if struck > strikes then strikes = struck; play(thunder[strikes % 4 + 1], false, 1) end
		end
	end)
	if fine then return end
	mwse.log("[MGE XE Loading Screens] the voyage: %s", why)
	while interop.voyageStep(true) ~= 0 do end
	quiet()
end

return newgame
