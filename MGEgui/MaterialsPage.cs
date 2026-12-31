using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace MGEgui {
    /// <summary>
    /// The page "Materials": maps for our renderer out of the ones installed for others. The work is mgeBake64's (pbrconvert.cpp);
    /// here is the asking. Looking changes nothing; making writes only to Data Files\Textures\mgexes\pbr; removing takes back what was made.
    /// </summary>
    public partial class SettingsForm {
        private class MapFolder {
            public string name;
            public int textures, made;
            public string text;
            public override string ToString() { return text; }
        }

        private CheckedListBox lbMaps;
        private Label lMapState;
        private ProgressBar pbMaps;
        private Button bMapLook, bMapMake, bMapRemove;
        private Choice shine;
        private Process mapWork;
        private bool mapStopped;
        private readonly List<string> mapBad = new List<string>();

        private void BuildMaterials() {
            var t = Page("tpMaterials", "Materials");
            Wide(t, Note("lMapWhat", "Texture mods made for OpenMW or for an old MGE XE often bring maps that say how rough and how deep a surface is "
                + "(files ending in _n, _nh, _spec and others). MGE XES reads its own kind, and can make it from those.\n\n"
                + "None of your files is changed. The new ones go to Data Files\\Textures\\mgexes\\pbr and can be removed here."));
            bMapLook = Wide(t, Do("bMapLook", "Look what is there", (s, e) => MapScan()), "Only reads. Nothing is written.");
            lbMaps = Wide(t, new CheckedListBox { Name = "lbMaps", Anchor = AnchorStyles.Left | AnchorStyles.Right, Height = 110, CheckOnClick = true, IntegralHeight = false });
            lbMaps.ItemCheck += (s, e) => BeginInvoke((Action)UpdateMaps);
            shine = List(230, "auto", "judged by themselves", "asis", "as they are", "invert", "the other way round", "ignore", "left out (all rough)");
            shine.box.SelectedIndex = 0;
            Row(t, "lShine", "Roughness maps are", "Some mods have these maps the other way round: bricks that shine and metal that does not.\n"
                + "By themselves = stone, wood and cloth in a set must be rough. Choose another if things shine that should not, and make them again.", shine.box);
            var f = new FlowLayoutPanel { AutoSize = true, WrapContents = false, Margin = new Padding(0) };
            bMapMake = Do("bMapMake", "Make the ticked ones", (s, e) => MapMake());
            bMapRemove = Do("bMapRemove", "Remove what was made", (s, e) => MapRemove());
            f.Controls.Add(bMapMake);
            f.Controls.Add(bMapRemove);
            Wide(t, f);
            pbMaps = Wide(t, new ProgressBar { Anchor = AnchorStyles.Left | AnchorStyles.Right, Height = 12, Visible = false });
            lMapState = Wide(t, Note("lMapState", ""));
            FormClosing += (s, e) => MapStop();
            UpdateMaps();
        }

        private void UpdateMaps() {
            bool busy = mapWork != null;
            bMapLook.Enabled = lbMaps.Enabled = shine.box.Enabled = !busy;
            bMapMake.Text = busy ? Say("MapStop", "Stop") : Say("MapMake", "Make the ticked ones");
            bMapMake.Enabled = busy || lbMaps.CheckedItems.Count > 0;
            bMapRemove.Enabled = !busy && File.Exists(@"Data Files\Textures\mgexes\pbr\made.txt");
            pbMaps.Visible = busy;
        }

        // Runs mgeBake64; every line of its output comes to `line` on this window's thread, then `end`.
        private void MapRun(string args, Action<string[]> line, Action<bool> end) {
            var info = new ProcessStartInfo(Path.Combine(Statics.dir, "mgeBake64.exe"), args + " --mw .") {
                UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, StandardOutputEncoding = Encoding.Default
            };
            mapStopped = false;
            try {
                mapWork = Process.Start(info);
                mapWork.PriorityClass = ProcessPriorityClass.BelowNormal;
            } catch (Exception ex) {
                if (mapWork == null) {
                    lMapState.Text = ex.Message;
                    return;
                }
            }
            UpdateMaps();
            Process p = mapWork;
            new Thread(() => {
                string l;
                while ((l = p.StandardOutput.ReadLine()) != null) {
                    string[] w = l.Split('\t');
                    try { Invoke((Action)(() => line(w))); } catch (InvalidOperationException) { return; }   // the window is gone
                }
                p.WaitForExit();
                try { Invoke((Action)(() => { mapWork = null; end(p.ExitCode == 0 && !mapStopped); UpdateMaps(); })); } catch (InvalidOperationException) { }
            }) { IsBackground = true }.Start();
        }

        private void MapStop() {
            mapStopped = true;
            try { if (mapWork != null) { mapWork.Kill(); } } catch (Exception) { }   // it ended by itself
        }

        private static int Int(string s) {
            int i;
            return int.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out i) ? i : 0;
        }

        private void MapScan() {
            lbMaps.Items.Clear();
            lMapState.Text = Say("MapLooking", "Looking...");
            pbMaps.Style = ProgressBarStyle.Marquee;
            int own = 0, made = 0, madeMb = 0;
            MapRun("--pbr-scan", w => {
                if (w[0] == "folder" && w.Length >= 7) {
                    var f = new MapFolder { name = w[1], textures = Int(w[2]), made = Int(w[3]) };
                    f.text = string.Format(Say("MapRow", "{0}: {1} textures, {2} MB to write"), f.name, f.textures, w[4]);
                    if (f.made > 0) { f.text += string.Format(Say("MapRowMade", ", {0} made already"), f.made); }
                    if (Int(w[6]) > 0) { f.text += string.Format(Say("MapRowTurned", ", {0} the other way round"), Int(w[6])); }
                    lbMaps.Items.Add(f, f.made < f.textures);
                } else if (w[0] == "left" && w.Length >= 2) {
                    own = Int(w[1]);
                } else if (w[0] == "made" && w.Length >= 3) {
                    made = Int(w[1]);
                    madeMb = Int(w[2]);
                }
            }, ok => {
                string s = lbMaps.Items.Count == 0 ? Say("MapNone", "There are no such maps in your Data Files.") : "";
                if (own > 0) { s += "\n" + string.Format(Say("MapOwn", "{0} textures have maps made for us by their mod; those stay as they are."), own); }
                if (made > 0) { s += "\n" + string.Format(Say("MapMade", "Made here so far: {0} maps, {1} MB."), made, madeMb); }
                lMapState.Text = ok ? s.Trim() : Say("MapFailed", "That did not work.");
            });
        }

        private void MapMake() {
            if (mapWork != null) {
                MapStop();
                return;
            }
            string args = "--pbr-convert --shine " + shine.Value;
            foreach (MapFolder f in lbMaps.CheckedItems) {
                args += " --folder \"" + f.name + "\"";
            }
            mapBad.Clear();
            pbMaps.Style = ProgressBarStyle.Blocks;
            pbMaps.Value = 0;
            string last = "", error = "";
            MapRun(args, w => {
                if ((w[0] == "ok" || w[0] == "bad") && w.Length >= 5) {
                    pbMaps.Maximum = Math.Max(1, Int(w[2]));
                    pbMaps.Value = Math.Min(pbMaps.Maximum, Int(w[1]));
                    lMapState.Text = w[1] + " / " + w[2] + "   " + w[3];
                    if (w[0] == "bad") { mapBad.Add(w[3] + ": " + w[4]); }
                } else if (w[0] == "done" && w.Length >= 2) {
                    last = w[1];
                } else if (w[0] == "todo" && w.Length >= 2 && w[1] == "0") {
                    last = "0";
                } else if (w[0] == "error" && w.Length >= 2) {
                    error = w[1];
                }
            }, ok => {
                if (mapStopped) {
                    lMapState.Text = Say("MapStopped", "Stopped. What is finished stays; make them again to go on.");
                } else {
                    lMapState.Text = error != "" ? error : string.Format(Say("MapDone", "{0} maps made. They show at the next start of the game. "
                        + "For the far land, also make the distant land again."), last);
                    if (mapBad.Count > 0) { lMapState.Text += "\n" + string.Format(Say("MapBad", "{0} could not be made, the first: "), mapBad.Count) + mapBad[0]; }
                }
            });
        }

        private void MapRemove() {
            if (!Ask("AskMapRemove", "Remove the maps that were made here? Your own files stay as they are.")) {
                return;
            }
            pbMaps.Style = ProgressBarStyle.Marquee;
            string gone = "0", kept = "0";
            MapRun("--pbr-remove", w => { if (w[0] == "removed" && w.Length >= 3) { gone = w[1]; kept = w[2]; } }, ok => {
                lbMaps.Items.Clear();
                lMapState.Text = string.Format(Say("MapRemoved", "{0} maps removed."), gone);
                if (kept != "0") { lMapState.Text += " " + string.Format(Say("MapKept", "{0} were changed by somebody since and stay."), kept); }
            });
        }
    }
}
