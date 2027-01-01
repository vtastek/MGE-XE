return mwse.loadConfig("MGE XES Free Camera", {
	key = { keyCode = false, mouseButton = false, mouseWheel = false, isShiftDown = false, isAltDown = false, isControlDown = false },   -- none: `tfc` in the console
	speed = 600,        -- units a second; the wheel changes it on the way
	fast = 6,           -- x with the Run key held
	sensitivity = 100,  -- %
	smooth = 20,        -- hundredths of a second until the camera follows
	hideMenus = true,
	showBody = true,
})
