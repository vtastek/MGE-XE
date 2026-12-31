local this = {}

-- Custom components
local function createGroup(parent, id)
	local group = parent:createThinBorder{id = id}
	group.borderAllSides = 8
	group.paddingAllSides = 6
	group.widthProportional = 1.0
	group.autoHeight = true
	group.flowDirection = tes3.flowDirection.topToBottom

	-- Propagate update event to children
	group:registerBefore("update", function(e)
		for i, child in ipairs(e.source.children) do
			child:triggerEvent(e)
		end
	end)
	return group
end

local function createSpacer(parent)
	local element = parent:createBlock()
	element.height = 12
	return element
end

local function createRightAlignedLabel(parent, text, minWidth)
	local element = parent:createBlock()
	element.autoWidth = true
	element.autoHeight = true
	element.minWidth = minWidth

	local label = element:createLabel{text = text}
	label.justifyText = tes3.justifyText.right
	label.wrapText = true
	return label
end

local function createThinButton(parent, text)
	local b = parent:createButton{text = text}
	b.contentPath = "menu_thin_border.nif"
	b.borderAllSides = 0
	b.paddingAllSides = 1
	b.autoWidth = true
	b.autoHeight = true
	b.widthProportional = 1.0
	return b
end

local function createNumberEdit(parent, id, text, getter, setter, delta)
	local block = parent:createBlock{id = id}
	block.widthProportional = 1.0
	block.autoHeight = true
	block.childAlignY = 0.5

	local label = block:createLabel{text = text}
	local valueLabel = createRightAlignedLabel(block, getter(), 60)
	label.minWidth = 250
	valueLabel.borderRight = 10

	local function modify(delta)
		setter(delta)
		valueLabel.text = getter()
		block:getTopLevelMenu():updateLayout()
	end

	local decr = createThinButton(block, '-')
	local incr = createThinButton(block, '+')
	decr.maxWidth = 25
	incr.maxWidth = 25
	decr:register("mouseClick", function(e) modify(-delta) end)
	incr:register("mouseClick", function(e) modify(delta) end)

	block:registerBefore("update", function(e) valueLabel.text = getter() end)
	return block
end

local function createFeatureToggle(parent, varname, onChange)
	local block = parent:createBlock{id = varname}
	block.widthProportional = 1.0
	block.autoHeight = true
	block.childAlignY = 0.5

	local label = block:createLabel{text = this.i18n(varname)}
	label.minWidth = 240
	label.borderRight = 10

	local function getter()
		return mge.render[varname] and this.i18n("On") or this.i18n("Off")
	end

	local b = createThinButton(block, getter())
	b:register("mouseClick", function(e)
		local newValue = not mge.render[varname]
		mge.render[varname] = newValue
		b.text = getter()
		if onChange then
			onChange()
		end
	end)

	block:registerBefore("update", function(e) b.text = getter() end)
	return b
end

local function fixWorldRenderUpdate()
	-- Some updates don't appear until the next frame due to logic ordering.
	-- Temporarily turn off paused world rendering until next frame.
	if mge.render.pauseRenderingInMenus then
		mge.render.pauseRenderingInMenus = false
		timer.delayOneFrame(function() mge.render.pauseRenderingInMenus = true end, timer.real)
	end
end

function this.run()
	local i18n = this.i18n

	-- Close menu if triggered second time
	local menu = tes3ui.findMenu("MenuMGE-XE")
	if menu then
		menu:destroy()
		return
	end

	-- Create menu
	menu = tes3ui.createMenu{id = "MenuMGE-XE", dragFrame = true, loadable = true}
	menu.text = "MGE XES"
	menu.width = 520
	menu.height = 400
	menu.minWidth = 480
	menu.minHeight = 400

	-- Right-align menu default position
	menu.positionX = 0.5 * menu.maxWidth - menu.width
	menu.positionY = 0.5 * menu.height + 20
	-- Restore menu position
	menu:loadMenuPosition()

	-- UI creation
	local element
	local section

	section = createGroup(menu)
	createFeatureToggle(section, "fpsCounter")
	createFeatureToggle(section, "crosshairAutoHide",
		function(newValue)
			-- Make sure crosshair is visible when switching off auto-hide.
			if not newValue then
				tes3.worldController.cursorOff = false
			end
		end)

	section = createGroup(menu)
	createNumberEdit(section, nil, i18n("UIScale"),
		function() return string.format("%0.2f", mge.getUIScale()) end,
		function(s)
			s = mge.getUIScale() + s
			s = math.max(0.5, math.min(4.0, s))

			-- On scale change, the menu system partially resets. The menu has to be moved back to where it was after scaling.
			local x, y = menu.positionX, menu.positionY
			mge.setUIScale(s)
			menu.positionX, menu.positionY = x, y
			menu:updateLayout()
		end,
		0.05)

	section = createGroup(menu)
	createNumberEdit(section, nil, i18n("FOV"),
		function() return string.format("%0.1f", mge.camera.fov) end,
		function(x)
			mge.camera.fov = math.max(45.0, mge.camera.fov + x)
			-- FOV updates have one frame latency.
			fixWorldRenderUpdate()
		end,
		1.0)
	createNumberEdit(section, nil, i18n("ThirdPersonCameraX"),
		function() return string.format("%0.1f", mge.camera.thirdPersonOffset.x) end,
		function(x) mge.camera.thirdPersonOffset = mge.camera.thirdPersonOffset + tes3vector3.new(x, 0, 0) end,
		5.0)
	createNumberEdit(section, nil, i18n("ThirdPersonCameraY"),
		function() return string.format("%0.1f", mge.camera.thirdPersonOffset.y) end,
		function(x) mge.camera.thirdPersonOffset = mge.camera.thirdPersonOffset + tes3vector3.new(0, x, 0) end,
		5.0)
	createNumberEdit(section, nil, i18n("ThirdPersonCameraZ"),
		function() return string.format("%0.1f", mge.camera.thirdPersonOffset.z) end,
		function(x) mge.camera.thirdPersonOffset = mge.camera.thirdPersonOffset + tes3vector3.new(0, 0, x) end,
		5.0)

	section = menu:createBlock()
	section.widthProportional = 1.0
	section.heightProportional = 1.0
	section.childAlignY = 1.0
	section.autoHeight = true

	-- Bottom bar. Save, load, close.
	element = section:createButton{text = i18n("Save")}
	element:register("mouseClick", function(e)
		mge.saveConfig()
		tes3.messageBox{message = i18n("MsgSaved")}
	end)
	element = section:createButton{text = i18n("Load")}
	element:register("mouseClick", function(e)
		local x, y = menu.positionX, menu.positionY

		mge.loadConfig()
		tes3.messageBox{message = i18n("MsgLoaded")}
		for _, child in ipairs(menu:getContentElement().children) do
			child:triggerEvent("update")
		end

		-- On scale change, the menu system partially resets. The menu has to be moved back to where it was after scaling.
		menu.positionX, menu.positionY = x, y
		menu:updateLayout()
	end)
	element = section:createBlock()
	element.widthProportional = 1.0
	element.autoHeight = true
	element.childAlignX = 1.0
	element:createButton{text = i18n("Close")}
	element:register("mouseClick", function(e) menu:destroy() end)

	-- Run layout twice to iron out use of proportional sizing on multiple branches.
	menu:updateLayout()
	menu:updateLayout()

	return menu
end

return this
