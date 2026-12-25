-- The "nothing" baseline (save ibovivecforeignquarternothing): collision off on load, as the user made it, so the
-- player stays under the ground with nothing in view. Without it Morrowind pushes them up to the sea floor.
event.register(tes3.event.loaded, function()
    local pos = tes3.player.position:copy()
    tes3.runLegacyScript{ command = "ToggleCollision" }
    timer.start{ duration = 0.5, callback = function() tes3.player.position = pos end }
end)
