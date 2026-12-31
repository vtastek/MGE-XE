-- A row of lamps and flames in front of the camera (nothing is saved). YAW = which way the row stands from the save's view.
local ids = { "light_com_torch_01", "light_fire_nosmoke", "light_com_candle_01", "light_de_candle_20", "light_de_lantern_01", "light_de_lantern_02",
              "light_de_lantern_06a", "light_de_lamp_07_blue", "light_de_lamp_08_red", "light_com_lantern_01", "light_com_candle_16" }
local function start()
  local p, a = tes3.getPlayerEyePosition(), tes3.player.orientation.z + math.rad(tonumber(os.getenv("LAMPS_YAW") or "180"))
  local f, s = tes3vector3.new(math.sin(a), math.cos(a), 0), tes3vector3.new(math.cos(a), -math.sin(a), 0)
  for i, id in ipairs(ids) do
    local o = tes3.getObject(id)
    if o then
      local b = o.boundingBox; local c = b and (b.min + b.max) * 0.5 or tes3vector3.new(0, 0, 0)
      local at = p + f * 120 + s * ((i - (#ids + 1) / 2) * 24) - tes3vector3.new(0, 0, c.z)
      local ok, e = pcall(tes3.createReference, { object = o, position = at, orientation = tes3vector3.new(0, 0, a), cell = tes3.player.cell })
      mwse.log("[pose] lamp %d %s %s", i, id, ok and "ok" or tostring(e))
    else mwse.log("[pose] lamp %d %s missing", i, id) end
  end
end
return { start = start, {"row", 0,0,0,180,0,8, mw=true}, {"near", -40,0,0,180,0,3} }
