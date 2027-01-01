using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Windows.Forms;
using MGEgui.INI;
using MGEgui.Localization;

namespace MGEgui {
    /// <summary>
    /// The settings window. It holds only what the new renderer reads; every other key has its default in the game
    /// (src/mge/inidata.h) and is left alone here. Morrowind.ini and the registry are never written.
    /// Texts: a language file may have a [SettingsForm.Text] section, one line per control Name.
    /// </summary>
    public partial class SettingsForm : Form {
        private const string sMain = "Main", sGraph = "Global Graphics", sRend = "Render State", sMisc = "Misc", sDist = "Distant Land";

        private static INIFile.INIVariableDef Def(string section, string key, string def) {
            return new INIFile.INIVariableDef(key, section, key, INIFile.INIVariableType.String, def);
        }

        public static readonly INIFile.INIVariableDef iniLanguage = new INIFile.INIVariableDef("Language", sMain, "GUI Language", INIFile.INIVariableType.String, "English (default)");
        public static readonly INIFile.INIVariableDef iniAutoLang = new INIFile.INIVariableDef("AutoLang", sMain, "Language Autodetection", INIFile.INIBoolType.Text, "True");

        // Every key this window reads and writes. The defaults are the game's own (inidata.h).
        private static readonly INIFile.INIVariableDef[] iniVars = {
            INIFile.iniDefEmpty,
            Def(sMain, "Version", Statics.versionString),
            iniLanguage, iniAutoLang,
            Def(sGraph, "Screen Width", "0"), Def(sGraph, "Screen Height", "0"),
            Def(sGraph, "Antialiasing Level", "4x"), Def(sGraph, "Upscaler", "Off"), Def(sGraph, "FPS Limit", "0"),
            Def(sDist, "Draw Distance", "16"),
            Def(sRend, "Anisotropic Filtering Level", "8x"),
            Def(sRend, "Match FOV To Aspect Ratio", "True"), Def(sRend, "Horizontal Screen FOV", "75"),
            Def(sRend, "Match UI Scaling To Resolution", "True"), Def(sRend, "UI Scaling", "1"),
            Def(sRend, "Window Align X", "Center"), Def(sRend, "Window Align Y", "Center"),
            Def(sRend, "MGE FPS Counter", "False"),
            Def(sRend, "Screenshot Format", "PNG"), Def(sRend, "Screenshot Name Prefix", "Morrowind"),
            Def(sRend, "Screenshot Name Suffix", "Timestamp"), Def(sRend, "Screenshot Output Directory", ""),
            Def(sMisc, "Skip Intro Movies", "True"), Def(sMisc, "Crosshair Autohide", "False"),
            Def(sMisc, "Daggerfall Combat Controls", "False"), Def(sMisc, "Customize 3rd Person Camera", "False"),
            Def(sMisc, "Initial 3rd Person Camera X", "0"), Def(sMisc, "Initial 3rd Person Camera Y", "-160"),
            Def(sMisc, "Initial 3rd Person Camera Z", "0"),
        };

        // What is taken over, once, from an MGE XE in the same game folder: the player's own choices. Its picture
        // settings are for another renderer and stay behind.
        private static readonly string[] importKeys = {
            "Screen Width", "Screen Height", "FPS Limit", "Match FOV To Aspect Ratio", "Horizontal Screen FOV",
            "Match UI Scaling To Resolution", "UI Scaling", "Screenshot Format", "Screenshot Name Prefix",
            "Screenshot Name Suffix", "Screenshot Output Directory", "Skip Intro Movies", "Crosshair Autohide",
            "Daggerfall Combat Controls", "Customize 3rd Person Camera", "Initial 3rd Person Camera X",
            "Initial 3rd Person Camera Y", "Initial 3rd Person Camera Z", "Language", "AutoLang"
        };
        public const string fn_oldIni = @"mge3\MGE.ini";

        /// <summary>The first start: writes MGEXES.ini, with the player's choices from an older MGE XE if there is one.</summary>
        public static void FirstRun() {
            if (File.Exists(Statics.fn_inifile)) {
                return;
            }
            var ini = new INIFile(Statics.fn_inifile, iniVars, true);
            ini.initialize();
            if (File.Exists(fn_oldIni)) {
                var old = new INIFile(fn_oldIni, iniVars, true);
                foreach (string k in importKeys) {
                    if (old.isKeySet(k)) {
                        ini.setKey(k, old.getKeyString(k));
                    }
                }
                // Before it had the automatic size, a menu size was always the player's own.
                if (!old.isKeySet("Match UI Scaling To Resolution") && old.isKeySet("UI Scaling")) {
                    ini.setKey("Match UI Scaling To Resolution", ToDecimal(old.getKeyString("UI Scaling"), 1) == 1 ? "True" : "False");
                }
                LoadInput(old);
                SaveInput(ini);
            }
            ini.save();
        }

        private static bool IsOn(string s) {
            s = s.Trim().ToLowerInvariant();
            return s == "true" || s == "on" || s == "yes" || s == "1";
        }

        private static decimal ToDecimal(string s, decimal def) {
            decimal d;
            return decimal.TryParse(s, System.Globalization.NumberStyles.Float, Statics.NumFormat, out d) ? d : def;
        }

#region window
        private readonly TabControl tabs = new TabControl();
        private readonly ToolTip toolTip = new ToolTip { AutoPopDelay = 32000, InitialDelay = 300 };
        private readonly bool loading = true;

        // A list whose entries stand for ini values: the words can be translated, the values can not.
        private class Choice {
            public ComboBox box;
            public List<string> values = new List<string>();
            public int fallback;        // for a value this list does not have
            public string Value {
                get { return box.SelectedIndex < 0 ? values[0] : values[box.SelectedIndex]; }
                set {
                    int i = values.FindIndex(v => string.Equals(v, value.Trim(), StringComparison.OrdinalIgnoreCase));
                    box.SelectedIndex = i < 0 ? fallback : i;
                }
            }
        }

        private ComboBox cmbSize, cmbLanguage;
        private Choice edges, sharp, alignX, alignY, shotFormat, shotSuffix;
        private CheckBox cbFov, cbMenu, cbFps, cbIntro, cbCross, cbCombat, cbCam, cbAutoLang;
        private NumericUpDown udFov, udMenu, udLimit, udDist, udCamX, udCamY, udCamZ;
        private TextBox tbShotName, tbShotDir;
        private Label lDistState;

        private TableLayoutPanel Page(string name, string text) {
            var page = new TabPage(text) { Name = name, Padding = new Padding(12), UseVisualStyleBackColor = true, AutoScroll = true };
            var t = new TableLayoutPanel { ColumnCount = 2, AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, Dock = DockStyle.Top };
            t.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 185));
            t.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            page.Controls.Add(t);
            tabs.TabPages.Add(page);
            return t;
        }

        // One line: words on the left, control(s) on the right, one explanation for all of them.
        // [SettingsForm.Strings] "<name>.tip" of a language file takes the place of an explanation.
        private readonly List<KeyValuePair<string, Control>> tipped = new List<KeyValuePair<string, Control>>();

        private void Tip(string name, Control c, string tip) {
            toolTip.SetToolTip(c, tip);
            tipped.Add(new KeyValuePair<string, Control>(name + ".tip", c));
        }

        private void Row(TableLayoutPanel t, string name, string text, string tip, params Control[] right) {
            var l = new Label { Name = name, Text = text, AutoSize = true, Anchor = AnchorStyles.Left, Margin = new Padding(3, 7, 3, 7) };
            var f = new FlowLayoutPanel { AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, WrapContents = false, Margin = new Padding(0) };
            foreach (Control c in right) {
                c.Margin = c is CheckBox ? new Padding(6, 6, 6, 3) : new Padding(3, 3, 6, 3);
                f.Controls.Add(c);
                Tip(name, c, tip);
            }
            Tip(name, l, tip);
            t.Controls.Add(l);
            t.Controls.Add(f);
        }

        // A line of its own over the whole width.
        private T Wide<T>(TableLayoutPanel t, T c, string tip = null) where T : Control {
            t.Controls.Add(c);
            t.SetColumnSpan(c, 2);
            if (tip != null) { Tip(c.Name, c, tip); }
            return c;
        }

        private static CheckBox Check(string name, string text) {
            return new CheckBox { Name = name, Text = text, AutoSize = true, Margin = new Padding(3, 5, 3, 5) };
        }

        private static Label Note(string name, string text) {
            return new Label { Name = name, Text = text, AutoSize = true, MaximumSize = new Size(500, 0), Margin = new Padding(3, 6, 3, 8) };
        }

        private static Label Head(string name, string text) {
            return new Label { Name = name, Text = text, AutoSize = true, Font = new Font("Segoe UI", 9F, FontStyle.Bold), Margin = new Padding(3, 12, 3, 4) };
        }

        private static Button Do(string name, string text, EventHandler click) {
            var b = new Button { Name = name, Text = text, AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, MinimumSize = new Size(150, 27), Margin = new Padding(3, 4, 6, 4) };
            b.Click += click;
            return b;
        }

        private static NumericUpDown Number(decimal min, decimal max, int places, decimal step) {
            return new NumericUpDown { Minimum = min, Maximum = max, DecimalPlaces = places, Increment = step, Width = 75 };
        }

        private static Choice List(int width, params string[] valuesAndWords) {
            var c = new Choice { box = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList, Width = width } };
            for (int i = 0; i < valuesAndWords.Length; i += 2) {
                c.values.Add(valuesAndWords[i]);
                c.box.Items.Add(valuesAndWords[i + 1]);
            }
            return c;
        }

        private static void Set(NumericUpDown ud, string s) {
            ud.Value = Math.Min(ud.Maximum, Math.Max(ud.Minimum, ToDecimal(s, ud.Value)));
        }

        private static string Get(NumericUpDown ud) {
            return ud.Value.ToString("F" + ud.DecimalPlaces, Statics.NumFormat);
        }

        public SettingsForm() {
            SuspendLayout();
            Name = "SettingsForm";
            Text = Statics.programName + " " + Statics.versionNumber;
            Font = new Font("Segoe UI", 9F);
            AutoScaleDimensions = new SizeF(96F, 96F);
            AutoScaleMode = AutoScaleMode.Dpi;
            Icon = Properties.Resources.AppIcon;
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            ClientSize = new Size(570, 520);

            BuildPicture();
            BuildDistantLand();
            BuildMaterials();
            BuildGame();
            BuildHelp();

            var bottom = new FlowLayoutPanel { Dock = DockStyle.Bottom, FlowDirection = FlowDirection.RightToLeft, Height = 40, Padding = new Padding(6, 2, 6, 2) };
            var bCancel = Do("bCancel", "Cancel", (s, e) => Close());
            var bSave = Do("bSave", "Save and close", (s, e) => { if (SaveSettings()) { Close(); } });
            bCancel.MinimumSize = new Size(90, 27);
            bottom.Controls.Add(bCancel);
            bottom.Controls.Add(bSave);
            tabs.Dock = DockStyle.Fill;
            Controls.Add(tabs);
            Controls.Add(bottom);
            AcceptButton = bSave;
            CancelButton = bCancel;
            ResumeLayout(true);

            Statics.Localizations.Apply(this);
            foreach (var x in tipped) {
                string tip;
                if (strings.TryGetValue(x.Key, out tip)) { toolTip.SetToolTip(x.Value, tip); }
            }
            LoadSettings();
            loading = false;
            UpdateAutomatic();
        }

        // A number box scales its own margin again at a larger Windows text size, and tears its line apart.
        protected override void OnLoad(EventArgs e) {
            base.OnLoad(e);
            foreach (var ud in new[] { udFov, udMenu, udLimit, udCamX, udCamY, udCamZ }) {
                ud.Margin = new Padding(3, 3, 6, 3);
            }
        }
#endregion

#region pages
        private void BuildPicture() {
            var t = Page("tpPicture", "Picture");

            cmbSize = new ComboBox { Width = 150 };
            Rectangle screen = Screen.PrimaryScreen.Bounds;
            cmbSize.Items.Add(SizeText(screen.Width, screen.Height));
            foreach (Point p in DirectX.DXMain.GetResolutions()) {
                string s = SizeText(p.X, p.Y);
                if (!cmbSize.Items.Contains(s)) { cmbSize.Items.Add(s); }
            }
            cmbSize.TextChanged += (s, e) => UpdateAutomatic();
            Row(t, "lSize", "Size", "The size of the picture, width x height. The first one is your whole screen. You can also type your own.", cmbSize);

            alignX = List(90, "Left", "Left", "Center", "Middle", "Right", "Right");
            alignY = List(90, "Left", "Top", "Center", "Middle", "Right", "Bottom");
            Row(t, "lAlign", "Place on the screen", "Where the window stands when it is smaller than the screen.", alignX.box, alignY.box);

            // Upscaler and antialiasing are one choice: an upscaler takes the place of the other.
            var e1 = new List<string> { "None|Off", "Off", "2x|Off", "2x", "4x|Off", "4x (recommended)", "8x|Off", "8x",
                                        "None|MSAA 4x + 2x upsample", "4x at half size, widened (faster)" };
            if (File.Exists(Path.Combine(Statics.dir, "nvngx_dlss.dll"))) {
                foreach (string d in new[] { "DLAA", "DLSS Quality", "DLSS Balanced", "DLSS Performance", "DLSS Ultra Performance" }) {
                    e1.Add("None|" + d);
                    e1.Add(d);
                }
            }
            edges = List(230, e1.ToArray());
            edges.fallback = 2;
            Row(t, "lEdges", "Smooth edges (antialiasing)", "How well the edges of things are smoothed. 4x is what the picture was made with.\n"
                + "\"4x at half size, widened\" is much faster and a little softer: for large screens and slower graphics cards.", edges.box);

            sharp = List(90, "Off", "Off", "2x", "2x", "4x", "4x", "8x", "8x", "16x", "16x");
            Row(t, "lSharp", "Anisotropic filtering", "Keeps ground and walls sharp when they are seen at an angle.", sharp.box);

            udFov = Number(30, 150, 1, 1);
            cbFov = Check("cbFov", "Fit it to the picture's shape");
            cbFov.CheckedChanged += (s, e) => UpdateAutomatic();
            Row(t, "lFov", "Field of view", "How wide you see, in degrees from left to right. Morrowind's own is 75 on an old 4:3 screen;\n"
                + "\"Fit\" gives a wide screen the same height of view.", udFov, cbFov);

            udMenu = Number(0.5M, 5, 2, 0.05M);
            cbMenu = Check("cbMenu", "Fit it to the picture's size");
            cbMenu.CheckedChanged += (s, e) => UpdateAutomatic();
            Row(t, "lMenu", "Size of the menus", "Menus and letters grow by this number. \"Fit\" keeps them as large on your screen as they were made to be.", udMenu, cbMenu);

            udLimit = Number(0, 1000, 0, 5);
            Row(t, "lLimit", "Frame rate limit", "Holds the game at this many frames a second: a cooler and quieter computer. 0 = no limit.", udLimit);
            cbFps = Wide(t, Check("cbFps", "Show the frame rate"));

            Wide(t, Head("hShots", "Screenshots (Print Screen key)"));
            shotFormat = List(75, "PNG", "PNG", "JPEG", "JPEG", "TGA", "TGA", "BMP", "BMP", "DDS", "DDS");
            tbShotName = new TextBox { Width = 105 };
            tbShotName.KeyPress += (s, e) => { if (!char.IsControl(e.KeyChar) && Array.IndexOf(Path.GetInvalidFileNameChars(), e.KeyChar) >= 0) { e.Handled = true; } };
            shotSuffix = List(130, "Timestamp", "date and time", "Ordinal", "number", "Character Name, Ordinal", "character, number",
                              "Character Name, Game Time, Ordinal", "character, day, number");
            Row(t, "lShotName", "Name and kind", "The file's name: your word, then the date or a number.", tbShotName, shotSuffix.box, shotFormat.box);
            tbShotDir = new TextBox { Width = 240 };
            var bDir = Do("bShotDir", "...", (s, e) => {
                using (var d = new FolderBrowserDialog { SelectedPath = tbShotDir.Text != "" ? tbShotDir.Text : Statics.runDir }) {
                    if (d.ShowDialog(this) == DialogResult.OK) { tbShotDir.Text = d.SelectedPath; }
                }
            });
            bDir.MinimumSize = new Size(32, 25);
            Row(t, "lShotDir", "Folder", "Where the screenshots go. Empty = the game's folder.", tbShotDir, bDir);
        }

        private void BuildDistantLand() {
            var t = Page("tpDistant", "Distant land");
            Wide(t, Note("lDistWhat", "Morrowind only knows the land close to you. Everything beyond it is drawn from files that are made here once, "
                + "from the game and the mods you have switched on. Make them before you play, and again after you change mods that add "
                + "land, buildings or plants."));
            udDist = Number(4, 100, 0, 1);
            Row(t, "lDist", "Distance in cells (16 is good)", "How far land and buildings are drawn. Farther takes more of the graphics card and its memory. Nothing has to be made again.", udDist);
            lDistState = Wide(t, Head("lDistState", ""));
            Wide(t, Do("bDistMake", "Make distant land", (s, e) => MakeDistantLand(true)),
                "Uses the mods that are switched on in Morrowind, and those you ticked under \"Choose the mods\".");
            Wide(t, Do("bDistChoose", "Choose the mods...", (s, e) => MakeDistantLand(false)),
                "For grass mods and others that are not switched on in the game.");
            Wide(t, Note("lDistNote", "This takes seconds for the plain game and some minutes with many mods. The files go to Data Files\\distantland_xes; "
                + "an MGE XE in the same game keeps its own."));
        }

        private void BuildGame() {
            var t = Page("tpGame", "Game");
            cbIntro = Wide(t, Check("cbIntro", "Skip the films at the start"));
            cbCross = Wide(t, Check("cbCross", "Hide the crosshair when nothing is under it"),
                "It shows when you aim at something you can use, and with a weapon or a spell ready.");
            cbCombat = Wide(t, Check("cbCombat", "Choose the attack with the mouse"),
                "As in Daggerfall: hold the attack button and move the mouse; its direction chooses the blow.");

            Wide(t, Head("hCam", "Third person camera"));
            cbCam = Wide(t, Check("cbCam", "Start with my own place for the camera"));
            udCamX = Number(-250, 250, 0, 5);
            udCamY = Number(-2500, -25, 0, 5);
            udCamZ = Number(-250, 250, 0, 5);
            Row(t, "lCam", "Right, back, up", "In the game's units: 70 is about a metre. Back is a minus number.", udCamX, udCamY, udCamZ);
            cbCam.CheckedChanged += (s, e) => udCamX.Enabled = udCamY.Enabled = udCamZ.Enabled = cbCam.Checked;
            udCamX.Enabled = udCamY.Enabled = udCamZ.Enabled = false;

            Wide(t, Head("hKeys", "Keys"));
            Wide(t, Do("bMacros", "Macros...", (s, e) => { using (var f = new MacroEditorForm()) { f.ShowDialog(this); } }),
                "Let one key press others, type a console command or do something of MGE XES.");
            Wide(t, Do("bRemap", "Swap keys...", (s, e) => { using (var f = new KeyRemapper()) { f.ShowDialog(this); } }),
                "Make one key act as another.");
        }

        private void BuildHelp() {
            var t = Page("tpHelp", "Help");
            Wide(t, Note("lHelp", "MGE XES draws Morrowind with a new renderer. It needs Windows 10 or 11 and a graphics card like a GeForce RTX 2060 "
                + "or a Radeon RX 6600; older ones may work, slower. The first start of the game after an update takes a minute longer.\n\n"
                + "To remove it, run mgexes\\uninstall.exe in your Morrowind folder."));
            Wide(t, Do("bReadme", "Read me", (s, e) => Open("MGE XES Readme.txt")));
            Wide(t, Do("bLogs", "Folder with the logs", (s, e) => Open(Statics.dir)),
                "mgexes.log and mgexesHost64.log tell what happened in the last game. Send both with a report of a problem.");

            Wide(t, Head("hSettings", "Settings"));
            Wide(t, Do("bReset", "Set everything back", (s, e) => {
                if (Ask("AskReset", "Set everything in this window back to how it was at first? Your macros and swapped keys stay.")) {
                    var ini = new INIFile(Statics.fn_nul, iniVars, true);
                    ini.initialize();
                    Show(ini);
                    UpdateAutomatic();
                }
            }));

            Wide(t, Head("hLanguage", "Language"));
            cmbLanguage = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList, Width = 180 };
            cmbLanguage.Items.AddRange(Statics.Localizations.Languages);
            cbAutoLang = Check("cbAutoLang", "The same as Windows");
            cbAutoLang.CheckedChanged += (s, e) => cmbLanguage.Enabled = !cbAutoLang.Checked;
            Row(t, "lLanguage", "At the next start", "The language of this program.", cmbLanguage, cbAutoLang);
        }
#endregion

        // Texts that are not on a control: [SettingsForm.Strings] of a language file.
        public static Dictionary<string, string> strings = new Dictionary<string, string>();

        private static string Say(string key, string english) {
            string s;
            return strings.TryGetValue(key, out s) ? s : english;
        }

        private bool Ask(string key, string english) {
            return MessageBox.Show(this, Say(key, english), Text, MessageBoxButtons.YesNo, MessageBoxIcon.Question, MessageBoxDefaultButton.Button2) == DialogResult.Yes;
        }

        private void Open(string path) {
            try {
                Process.Start(Path.Combine(Statics.runDir, path));
            } catch (Exception ex) {
                MessageBox.Show(this, path + "\n\n" + ex.Message, Text);
            }
        }

        private static string SizeText(int w, int h) { return w + " x " + h; }

        private bool PictureSize(out int w, out int h) {
            w = h = 0;
            string[] s = cmbSize.Text.ToLowerInvariant().Split('x');
            return s.Length == 2 && int.TryParse(s[0].Trim(), out w) && int.TryParse(s[1].Trim(), out h)
                && w >= 640 && h >= 480 && w <= 16384 && h <= 16384;
        }

        // The two "Fit" boxes, by the same sums as the game (configuration.cpp, MatchScreen).
        private void UpdateAutomatic() {
            udFov.Enabled = !cbFov.Checked;
            udMenu.Enabled = !cbMenu.Checked;
            int w, h;
            if (loading || !PictureSize(out w, out h)) {
                return;
            }
            if (cbFov.Checked) {
                double x = 2.0 * Math.Atan((double)w / h / (4.0 / 3.0) * Math.Tan(75.0 * Math.PI / 360.0));
                udFov.Value = Math.Min(udFov.Maximum, (decimal)(x * 180.0 / Math.PI));
            }
            if (cbMenu.Checked) {
                udMenu.Value = Math.Max(udMenu.Minimum, Math.Min(udMenu.Maximum, (decimal)Math.Round(h / 768.0, 2)));
            }
        }

#region load and save
        private void LoadSettings() {
            var ini = new INIFile(Statics.fn_inifile, iniVars, true);
            Show(ini);
            cbAutoLang.Checked = ini.getKeyValue("AutoLang") == 1;
            cmbLanguage.SelectedIndex = Math.Max(0, cmbLanguage.FindStringExact(Statics.Localizations.Current));
            LoadInput(ini);
            ShowDistantLand();
        }

        private void Show(INIFile ini) {
            int w = (int)ToDecimal(ini.getKeyString("Screen Width"), 0), h = (int)ToDecimal(ini.getKeyString("Screen Height"), 0);
            cmbSize.Text = w > 0 && h > 0 ? SizeText(w, h) : (string)cmbSize.Items[0];
            string up = ini.getKeyString("Upscaler");
            edges.Value = (string.Equals(up, "Off", StringComparison.OrdinalIgnoreCase) ? ini.getKeyString("Antialiasing Level") : "None") + "|" + up;
            sharp.Value = ini.getKeyString("Anisotropic Filtering Level");
            alignX.Value = ini.getKeyString("Window Align X");
            alignY.Value = ini.getKeyString("Window Align Y");
            Set(udFov, ini.getKeyString("Horizontal Screen FOV"));
            cbFov.Checked = IsOn(ini.getKeyString("Match FOV To Aspect Ratio"));
            Set(udMenu, ini.getKeyString("UI Scaling"));
            cbMenu.Checked = IsOn(ini.getKeyString("Match UI Scaling To Resolution"));
            Set(udLimit, ini.getKeyString("FPS Limit"));
            Set(udDist, ini.getKeyString("Draw Distance"));
            cbFps.Checked = IsOn(ini.getKeyString("MGE FPS Counter"));
            shotFormat.Value = ini.getKeyString("Screenshot Format");
            shotSuffix.Value = ini.getKeyString("Screenshot Name Suffix");
            tbShotName.Text = ini.getKeyString("Screenshot Name Prefix");
            tbShotDir.Text = ini.getKeyString("Screenshot Output Directory");
            cbIntro.Checked = IsOn(ini.getKeyString("Skip Intro Movies"));
            cbCross.Checked = IsOn(ini.getKeyString("Crosshair Autohide"));
            cbCombat.Checked = IsOn(ini.getKeyString("Daggerfall Combat Controls"));
            cbCam.Checked = IsOn(ini.getKeyString("Customize 3rd Person Camera"));
            Set(udCamX, ini.getKeyString("Initial 3rd Person Camera X"));
            Set(udCamY, ini.getKeyString("Initial 3rd Person Camera Y"));
            Set(udCamZ, ini.getKeyString("Initial 3rd Person Camera Z"));
        }

        private bool SaveSettings() {
            int w, h;
            if (!PictureSize(out w, out h)) {
                MessageBox.Show(this, Say("BadSize", "The size of the picture must be two numbers, like 1920 x 1080."), Text);
                return false;
            }
            var ini = new INIFile(Statics.fn_inifile, iniVars, true);
            Func<CheckBox, string> on = c => c.Checked ? "True" : "False";
            string[] aa = edges.Value.Split('|');
            ini.setKey("Version", Statics.versionString);
            ini.setKey("Language", cmbLanguage.Text);
            ini.setKey("AutoLang", cbAutoLang.Checked);
            ini.setKey("Screen Width", w.ToString());
            ini.setKey("Screen Height", h.ToString());
            ini.setKey("Antialiasing Level", aa[0]);
            ini.setKey("Upscaler", aa[1]);
            ini.setKey("Anisotropic Filtering Level", sharp.Value);
            ini.setKey("Window Align X", alignX.Value);
            ini.setKey("Window Align Y", alignY.Value);
            ini.setKey("Match FOV To Aspect Ratio", on(cbFov));
            ini.setKey("Horizontal Screen FOV", Get(udFov));
            ini.setKey("Match UI Scaling To Resolution", on(cbMenu));
            ini.setKey("UI Scaling", Get(udMenu));
            ini.setKey("FPS Limit", Get(udLimit));
            ini.setKey("Draw Distance", Get(udDist));
            ini.setKey("MGE FPS Counter", on(cbFps));
            ini.setKey("Screenshot Format", shotFormat.Value);
            ini.setKey("Screenshot Name Suffix", shotSuffix.Value);
            ini.setKey("Screenshot Name Prefix", tbShotName.Text);
            ini.setKey("Screenshot Output Directory", tbShotDir.Text);
            ini.setKey("Skip Intro Movies", on(cbIntro));
            ini.setKey("Crosshair Autohide", on(cbCross));
            ini.setKey("Daggerfall Combat Controls", on(cbCombat));
            ini.setKey("Customize 3rd Person Camera", on(cbCam));
            ini.setKey("Initial 3rd Person Camera X", Get(udCamX));
            ini.setKey("Initial 3rd Person Camera Y", Get(udCamY));
            ini.setKey("Initial 3rd Person Camera Z", Get(udCamZ));
            SaveInput(ini);
            if (!ini.save()) {
                MessageBox.Show(this, Say("NotSaved", "The settings could not be written to:") + "\n" + Path.GetFullPath(Statics.fn_inifile), Text);
                return false;
            }
            return true;
        }

        private static void LoadInput(INIFile iniFile) {
            for (int i = 0; i < Statics.MACROS; ++i) {
                Statics.Macros[i] = new Macro();
            }
            for (int i = 0; i < Statics.TRIGGERS; ++i) {
                Statics.Triggers[i] = new Trigger();
            }
            for (int i = 0; i < Statics.Remapper.Length; ++i) {
                Statics.Remapper[i] = 0;
            }

            var macroDesc = iniFile.getSectionKeys("MacrosDesc");
            foreach (var entry in iniFile.getSectionKeys("Macros")) {
                int i;
                if (!(entry.Key.StartsWith("M") && int.TryParse(entry.Key.Substring(1), out i))) {
                    continue;
                }

                Macro m = Statics.Macros[i];
                string[] values = entry.Value.Split(',');

                try {
                    m.Type = (MacroType)Enum.Parse(typeof(MacroType), values[0], true);
                } catch (ArgumentException) {
                    continue;
                }

                switch (m.Type) {
                    case MacroType.Console1:
                    case MacroType.Console2:
                        m.Console.Length = 0;
                        for (int j = 1; j < values.Length; j += 2, m.Console.Length++) {
                            m.Console.KeyCodes[m.Console.Length].Code = byte.Parse(values[j]);
                            m.Console.KeyCodes[m.Console.Length].Down = bool.Parse(values[j + 1]);
                        }
                        macroDesc.TryGetValue(entry.Key, out m.Console.Description);
                        if (m.Console.Description == null) {
                            m.Console.Description = "";
                        }
                        break;
                    case MacroType.Press1:
                    case MacroType.Press2:
                    case MacroType.Unpress:
                    case MacroType.Hammer1:
                    case MacroType.Hammer2:
                    case MacroType.Unhammer:
                    case MacroType.AHammer1:
                    case MacroType.AHammer2:
                    case MacroType.AUnhammer:
                        for (int j = 1; j < values.Length; ++j) {
                            m.Press.KeyStates[int.Parse(values[j])] = true;
                        }
                        break;
                    case MacroType.BeginTimer:
                    case MacroType.EndTimer:
                        m.Timer.TimerID = byte.Parse(values[1]);
                        break;
                    case MacroType.Graphics:
                        m.Graphics.function = byte.Parse(values[1]);
                        break;
                }
            }

            foreach (var entry in iniFile.getSectionKeys("InputTriggers")) {
                int i;
                if (entry.Key.StartsWith("T") && int.TryParse(entry.Key.Substring(1), out i)) {
                    Trigger t = Statics.Triggers[i];
                    string[] values = entry.Value.Split(',');

                    t.Active = bool.Parse(values[0]);
                    t.TimeInterval = uint.Parse(values[1]);

                    for (int j = 2; j < values.Length; ++j) {
                        t.data.KeyStates[int.Parse(values[j])] = true;
                    }
                }
            }

            foreach (var entry in iniFile.getSectionKeys("InputRemap")) {
                int i;
                if (entry.Key.StartsWith("R") && int.TryParse(entry.Key.Substring(1), out i)) {
                    Statics.Remapper[i] = byte.Parse(entry.Value);
                }
            }
        }

        private static void SaveInput(INIFile iniFile) {
            var text = new List<string>();
            var macroDesc = new List<string>();
            for (int i = 0; i < Statics.MACROS; ++i) {
                Macro m = Statics.Macros[i];
                string s = string.Format("M{0}={1}", i, m.Type);
                switch (m.Type) {
                    case MacroType.Console1:
                    case MacroType.Console2:
                        if (m.Console.Description.Length > 0) {
                            macroDesc.Add(string.Format("M{0}={1}", i, m.Console.Description));
                        }
                        for (int j = 0; j < m.Console.Length; ++j) {
                            s += string.Format(",{0},{1}", m.Console.KeyCodes[j].Code, m.Console.KeyCodes[j].Down);
                        }
                        break;
                    case MacroType.Press1:
                    case MacroType.Press2:
                    case MacroType.Unpress:
                    case MacroType.Hammer1:
                    case MacroType.Hammer2:
                    case MacroType.Unhammer:
                    case MacroType.AHammer1:
                    case MacroType.AHammer2:
                    case MacroType.AUnhammer:
                        for (int j = 0; j < Statics.MACROS; ++j) {
                            if (m.Press.KeyStates[j]) {
                                s += string.Format(",{0}", j);
                            }
                        }
                        break;
                    case MacroType.BeginTimer:
                    case MacroType.EndTimer:
                        s += string.Format(",{0}", m.Timer.TimerID);
                        break;
                    case MacroType.Graphics:
                        s += string.Format(",{0}", m.Graphics.function);
                        break;
                    default:
                        continue;
                }
                text.Add(s);
            }
            iniFile.setSectOrderedList("Macros", text.ToArray());
            iniFile.setSectOrderedList("MacrosDesc", macroDesc.ToArray());

            text.Clear();
            for (int i = 0; i < Statics.TRIGGERS; i++) {
                Trigger t = Statics.Triggers[i];
                string s = "";

                for (int j = 0; j < Statics.MACROS; j++) {
                    if (t.data.KeyStates[j]) {
                        s += string.Format(",{0}", j);
                    }
                }
                if (s.Length > 0) {
                    text.Add(string.Format("T{0}={1},{2}{3}", i, t.Active, t.TimeInterval, s));
                }
            }
            iniFile.setSectOrderedList("InputTriggers", text.ToArray());

            text.Clear();
            for (int i = 0; i < Statics.Remapper.Length; i++) {
                if (Statics.Remapper[i] != 0) {
                    text.Add(string.Format("R{0}={1}", i, Statics.Remapper[i]));
                }
            }
            iniFile.setSectOrderedList("InputRemap", text.ToArray());
        }
#endregion

#region distant land
        private enum DistantState { None, Old, Ready }

        private static DistantState DistantLandState() {
            if (!File.Exists(Statics.fn_dlver)) {
                return DistantState.None;
            }
            byte[] b = File.ReadAllBytes(Statics.fn_dlver);
            return b.Length == 1 && b[0] == Statics.DistantLandVersion ? DistantState.Ready : DistantState.Old;
        }

        private void ShowDistantLand() {
            switch (DistantLandState()) {
                case DistantState.Ready:
                    lDistState.Text = Say("DistReady", "Ready. Made on ") + File.GetLastWriteTime(Statics.fn_dlver).ToString("d", System.Globalization.CultureInfo.InstalledUICulture);
                    break;
                case DistantState.Old:
                    lDistState.Text = Say("DistOld", "Made by another version. Please make it again.");
                    break;
                default:
                    lDistState.Text = Say("DistNone", "Not made yet.");
                    break;
            }
        }

        private void MakeDistantLand(bool automatic) {
            if (DistantLandState() == DistantState.Old || (Directory.Exists(Statics.fn_dl) && DistantLandState() == DistantState.None)) {
                if (!Ask("DistClear", "The files in Data Files\\distantland_xes are unfinished or from another version. Delete them and make new ones?")) {
                    return;
                }
                Directory.Delete(Statics.fn_dl, true);
            }
            int w, h;
            if (PictureSize(out w, out h)) {
                Statics.pictureWidth = w;
            }
            Statics.pictureFov = (float)udFov.Value;
            using (var f = new DistantLand.DistantLandForm(DistantLandState() == DistantState.Ready, automatic)) {
                f.ShowDialog(this);
            }
            ShowDistantLand();
        }
#endregion

        /// <summary>Development: draws every page into a PNG without showing the window.</summary>
        public void Shoot(string file) {
            StartPosition = FormStartPosition.Manual;
            Location = new Point(-20000, 0);
            ShowInTaskbar = false;
            Show();
            using (var all = new Bitmap(Width * 2, Height * ((tabs.TabCount + 1) / 2)))
            using (var g = Graphics.FromImage(all)) {
                for (int i = 0; i < tabs.TabCount; ++i) {
                    tabs.SelectedIndex = i;
                    Application.DoEvents();
                    if (tabs.SelectedTab.Name == "tpMaterials") {
                        MapScan();
                        while (mapWork != null) { Application.DoEvents(); }
                    }
                    using (var one = new Bitmap(Width, Height)) {
                        DrawToBitmap(one, new Rectangle(0, 0, Width, Height));
                        g.DrawImageUnscaled(one, i % 2 * Width, i / 2 * Height);
                    }
                }
                all.Save(file);
            }
            using (var f = new DistantLand.DistantLandForm(true, false)) { f.Shoot(System.IO.Path.ChangeExtension(file, null) + "_mods.png"); }
            Close();
        }
    }
}
