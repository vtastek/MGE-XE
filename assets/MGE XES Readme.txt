MGE XES 0.21.0 beta
-------------------

A new renderer for Morrowind. Morrowind still runs the game; MGE XES draws it, in a program of its own that uses DirectX 12.
It is based on MGE XE by Hrnchamd. This is a beta: keep your saves, and expect faults.

Source code: https://github.com/vtastek/MGE-XE
Free software under the GNU General Public License: mgexes\license.txt. What others made: mgexes\third-party-notices.txt


What you need
-------------
- Morrowind with Tribunal and Bloodmoon (Game of the Year, Steam and GOG are fine).
- Windows 10 or 11, 64-bit.
- A graphics card with DirectX 12: GeForce RTX 2060 or Radeon RX 6600, or better. A GTX 1660 or an RX 5600 should work, slower.
  A current driver.
- MWSE for the small mods that come with it (settings inside the game, loading screens and others). MWSE needs Morrowind Code
  Patch: https://www.nexusmods.com/morrowind/mods/19510

If your card is older, or you play on Linux, please use MGE XE: https://www.nexusmods.com/morrowind/mods/41102


What you get
------------
- The whole land in view, with its buildings, trees and grass.
- Sunlight, sky and moonlight worked out from the real thing; light that bounces from walls and ground.
- Shadows from the sun, the moons, lamps and fires.
- Water with waves, reflections, and rings where you swim. Rain and lightning.
- Materials with relief, from the material maps of mods.
- No stop at the borders of cells: the picture goes on while Morrowind loads.
- Drawn loading screens, and views of the land behind the main menu.


Install
-------
1. Close Morrowind and run the installer. Choose the folder with Morrowind.exe in it.
2. If MGE XE or another graphics extender is there, the installer asks first. Morrowind can use one at a time, and they share two
   files, d3d8.dll and dinput8.dll. Those two are moved to mgexes\replaced and come back when you uninstall. Nothing else of the
   other extender is touched; its settings and its distant land stay.
3. Open MGEXESgui.exe in the Morrowind folder. On the page "Distant land" press "Make distant land". It takes seconds for the plain
   game and some minutes with many mods.
4. Play. The first start takes a minute or two longer while your graphics driver prepares. The same happens after an update of MGE
   XES or of the driver.

Make distant land again when you add or remove mods that change land, buildings or plants. Grass mods: press "Choose the mods and
details..." and tick them there; they do not have to be switched on in the game.

Mod Organizer 2: start MGEXESgui.exe from inside Mod Organizer, so that it sees your mods. (Not tested much yet.)


Settings
--------
MGEXESgui.exe has the size of the picture, field of view, size of the menus, distant land, screenshots, camera, macros and keys. The
first time, it takes these over from an MGE XE in the same folder, if there is one.

With MWSE, some can be changed while you play: Esc, Options, Mod Config, MGE XES.

Morrowind.ini is never written.


Materials
---------
Mods can bring maps that tell how rough a surface is and what relief it has. MGE XES has its own kind (files that end in _paramh.dds),
and can make them from the maps you already have: from packs made for OpenMW (_n, _nh, _spec, _param), and from the Materials folder of
old MGE XE packs.

MGEXESgui, page "Materials": "Look what is there" only reads. It lists what it found; you tick what you want. The new files go into a folder of their own,
Data Files\Textures\mgexes\pbr. No file of a mod is changed, and "Remove what was made" takes them all away again. A map that a mod made for MGE XES
always comes first.

If a mod looks too shiny or too dull afterwards, tick only that one, change "Roughness maps are" and make it again: some packs store
the shine, others the opposite, and the program can only guess.


The small mods (they need MWSE; each can be left out in the installer)
----------------------------------------------------------------------
- Settings inside the game
- Loading screens and main menu
- Your body in first person: your shadow and reflection move as your arms do
- Free camera: type tfc in the console and close it; the same again brings you back. A key can be set in the mod
  settings; none is set at first.
- Doors without the fade
- Doors on the small map
- Tamriel Data repairs: a crash after a new game, and long stops when it snows. The repair is made in memory; no file of Tamriel
  Data is changed.


Other mods
----------
- Shaders made for MGE XE (Data Files\shaders) are not used.
- Lua mods that ask for MGE XE find MGE XES. Not everything they can ask for does something.
- Steam overlay and other overlays (RTSS, ReShade) may not show, or not work.


What is known not to work yet
-----------------------------
- Linux (Wine, Proton).
- DLSS. It is not included.


If something goes wrong
-----------------------
- "MGE XES could not start its renderer": your card or its driver cannot run it. Update the driver. Morrowind goes on without it.
- The land ends close to you, the sun casts no shadows, or a red line at the start says so: make distant land (Install, step 3).
- Reports: please send mgexes\mgexes.log and mgexes\mgexesHost64.log from right after the fault, with where you were and what you did.
  Look through them first if you do not want to share the folder names in them. https://github.com/vtastek/MGE-XE/issues


Uninstall
---------
Run mgexes\uninstall.exe, or use Windows' list of apps. The two files that were moved aside come back. It asks whether to delete what MGE XES made
too (settings, logs, distant land, made materials). Your saves are Morrowind's own and work without MGE XES.


Credits
-------
MGE was written by Timeslip, LizTail, Krzymar and Phal. MGE XE is by Hrnchamd. MGE XES is by vtastek.
MWSE is by NullCascade and the MWSE team. Thanks to the authors of The Forge, DXVK, and of the OpenMW project, whose work told us much
about how Morrowind does things.
