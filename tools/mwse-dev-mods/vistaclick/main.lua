-- Test: clicks at the main menu by itself, through MWSE's own mouse event. The cursor rests in the middle, beside the menu's words.
-- Seconds after the first picture; the third comes while the next view is still being drawn.
local at, first, k = { 24, 34, 36 }, nil, 1
event.register(tes3.event.enterFrame, function()
	first = first or os.clock()
	if at[k] and os.clock() - first >= at[k] then
		k = k + 1
		mwse.log("[vistaclick] click %d", k - 1)
		event.trigger(tes3.event.mouseButtonDown, { button = 0 }, { filter = 0 })
	end
end)
