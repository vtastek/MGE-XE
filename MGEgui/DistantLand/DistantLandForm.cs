using System;
using StringBuilder = System.Text.StringBuilder;
using System.Collections.Generic;
using System.Windows.Forms;
using System.IO;
using MGEgui.DirectX;
using MGEgui.INI;

namespace MGEgui.DistantLand {

    public partial class DistantLandForm : Form {

        private readonly bool automatic;
        public bool closeWhenDone;      // for a run without anyone at the screen (--make-distant-land)

        public DistantLandForm(bool exists, bool automatic) {
            this.automatic = automatic;
            InitializeComponent();
            // The host reads the land itself (T4 below): these two pages have nothing to do any more.
            tabControl.TabPages.Remove(tabTex);
            tabControl.TabPages.Remove(tabMesh);
            Statics.Localizations.Apply(this);
            Statics.Localizations.ApplyDialogs(this, new string[] { "saveStaticListDialog" });

            this.saveStaticListDialog.InitialDirectory = Path.Combine(Statics.runDir, Statics.fn_dlOverridesPath);
            Exists = exists;
            if (Exists) {
                StaticsExist = File.Exists(Statics.fn_usagedata);
            }
            LoadSettings();
            Directory.CreateDirectory(Statics.fn_dl);

            statusText.Text = strings["LoadBSAInit"];
            statusProgress.Style = ProgressBarStyle.Marquee;
            backgroundWorker.DoWork += workerInitBSAs;
            backgroundWorker.RunWorkerCompleted += workerFInitBSAs;
            statusWarnings.Text = strings["NoWarnings"]; 
            statusWarnings.Enabled = false;
            allWarnings = new List<string>();
            lastFileProcessed = "";
            lTexDesc.Text += DXMain.mCaps.MaxTexSize.ToString();
            DXMain.CreateDevice(this);
            LTEX.ReleaseCache();
            backgroundWorker.RunWorkerAsync();
        }

        public static Dictionary<string, string> strings = new Dictionary<string, string>();

        #region tooltip_messages
        public Dictionary<string, string[]> tooltip_messages = new Dictionary<string, string[]> {
            { "StaticMinSize", new string [] { "lStatMinSize", "cmbStatMinSize" } },
            { "StaticGrassDensity", new string [] { "lStatGrassDensity", "cmbStatGrassDensity" } },
            { "StaticSkipMips", new string [] { "lStatSkipMipLevels", "cmbStatSkipMipLevels" } },
            { "IncludeLargeInt", new string [] { "cbStatLargeInt" } },
            { "IncludeIntExt", new string [] { "cbStatIntExt" } },
            { "IncludeIntWater", new string [] { "cbStatIntWater" } },
            { "IncludeActivators", new string [] { "cbStatActivators" } },
            { "IncludeMisc", new string [] { "cbStatIncludeMisc" } },
            { "EditOverrideList", new string [] { "bStatOverrideList" } },
            { "ExportOverrideList", new string [] { "bStatExportStatics" } },
        };
        #endregion

        /* Static methods */

        private static void DumpError(Exception ex) {
            var str = new StringBuilder(ex.ToString());
            while ((ex = ex.InnerException) != null) {
                str.AppendLine();
                str.Append(ex.ToString());
            }
            File.WriteAllText(Statics.fn_dlLog, str.ToString());
        }

        /* Common properties */

        private bool ChangingPage;
        private bool Exists;
        private bool StaticsExist;
        private string[] files;
        private List<string> warnings;
        private List<string> allWarnings;
        private string lastFileProcessed;

        // Keeps track of map extents in terms of cells


        private static LTEX DefaultTex;

        /* Common handlers */

        private void IgnoreKeyPress(object sender, KeyPressEventArgs e) {
            e.Handled = true;
        }

        private void statusWarnings_ButtonClick(object sender, EventArgs e) {
            (new WarningsForm(warnings)).ShowDialog();
        }

        private void UpdateProgress(object sender, System.ComponentModel.ProgressChangedEventArgs e) {
            statusProgress.Value = e.ProgressPercentage;
            if (e.UserState != null) {
                statusText.Text = (string)e.UserState;
            }
        }

        private void tabControl_Selecting(object sender, TabControlCancelEventArgs e) {
            if (ChangingPage) {
                ChangingPage = false;
            } else {
                e.Cancel = true;
            }
        }

        private void DistantLandForm_FormClosing(object sender, FormClosingEventArgs e) {
            if (!ChangingPage) {
                if (backgroundWorker.IsBusy) {
                    e.Cancel = true;
                    MessageBox.Show(strings["PleaseWait"], Statics.strings["Error"]);
                } else {
                    if (MessageBox.Show(strings["ConfirmExit"], Statics.strings["Warning"], MessageBoxButtons.YesNo) != DialogResult.Yes) {
                        e.Cancel = true;
                    }
                }
            }
        }

        // Used for override ListBox items
        public class OverrideListItem {
            public string FileName { get; set; }
            public string ShortName { get; set; }

            public OverrideListItem(string s) {
                FileName = s;
                ShortName = Path.GetFileName(s);
            }
        }

        /* Common methods */

        private void saveWarnings(string source) {
            try {
                File.AppendAllText(Statics.fn_dlLog, "### " + source + " ###\r\n\r\n" + string.Join("\r\n", warnings.ToArray()) + "\r\n\r\n");
            } catch {
            }
        }

        public static void ModCell(ref int cell, ref int tex) {
            if (tex < 0) {
                cell--;
                tex += 16;
            } else if (tex >= 16) {
                cell++;
                tex -= 16;
            }
        }

        /* Configuration properties */

        // INI dictionaries

        private static Dictionary<string, double> sortOrder = new Dictionary<string, double> {
            { "Name", 0 },
            { "Type", 1 },
            { "Load order", 2 }
        };

        private static Dictionary<string, double> texRes = new Dictionary<string, double> {
            { "128", 0 },
            { "256", 1 },
            { "512", 2 },
            { "1024", 3 },
            { "2048", 4 },
            { "4096", 5 },
            { "8192", 6 }
        };

        private static Dictionary<string, double> wMeshDet = new Dictionary<string, double> {
            { "Auto", -1 },
            { "Ultra High", 0 },
            { "Very High", 1 },
            { "High", 2 },
            { "Medium", 3 },
            { "Low", 4 }
        };

        private static Dictionary<string, double> sMeshDet = new Dictionary<string, double> {
            { "Full", 0 },
            { "90%", 1 },
            { "75%", 2 },
            { "50%", 3 },
            { "25%", 4 }
        };

        // INI sections
        private const string iniDLWizardSets = "DLWizard Settings";
        private const string iniDLWizardPlugDirs = "DLWizard Plugin Dirs";
        private const string iniDLWizardPlugs = "DLWizard Plugins";
        private const string iniDLWizardExtraPlugs = "DLWizard Extra Plugins";   // ticked here, not switched on in the game
        private const string iniDLWizardStatOvr = "DLWizard Static Overrides";

        // INI key definitions
        private static INIFile.INIVariableDef iniPlugSort = new INIFile.INIVariableDef("PlugSort", iniDLWizardSets, "Plugins view sort order", INIFile.INIVariableType.Dictionary, "Load order", sortOrder);
        private static INIFile.INIVariableDef iniTexRes = new INIFile.INIVariableDef("TexRes", iniDLWizardSets, "World texture resolution", INIFile.INIVariableType.Dictionary, "2048", texRes);
        private static INIFile.INIVariableDef iniNormRes = new INIFile.INIVariableDef("NormRes", iniDLWizardSets, "World normalmap resolution", INIFile.INIVariableType.Dictionary, "1024", texRes);
        private static INIFile.INIVariableDef iniTex2Step = new INIFile.INIVariableDef("Tex2Step", iniDLWizardSets, "Create world texture in two steps", INIFile.INIBoolType.Text, "False");
        private static INIFile.INIVariableDef iniWorldMesh = new INIFile.INIVariableDef("WorldMesh", iniDLWizardSets, "World mesh detail", INIFile.INIVariableType.Dictionary, "Auto", wMeshDet);
        private static INIFile.INIVariableDef iniMinStat = new INIFile.INIVariableDef("MinStat", iniDLWizardSets, "Minimum static size", INIFile.INIVariableType.UInt16, "150", 0, 9999);
        private static INIFile.INIVariableDef iniGrassDens = new INIFile.INIVariableDef("GrassDens", iniDLWizardSets, "Grass density", INIFile.INIVariableType.Byte, "100", 0, 100);
        private static INIFile.INIVariableDef iniStatMesh = new INIFile.INIVariableDef("StatMesh", iniDLWizardSets, "Mesh detail", INIFile.INIVariableType.Dictionary, "Full", sMeshDet);
        private static INIFile.INIVariableDef iniSkipMip = new INIFile.INIVariableDef("SkipMip", iniDLWizardSets, "Skip mipmap levels", INIFile.INIVariableType.Byte, "1", 0, 3);
        private static INIFile.INIVariableDef iniStatLargeInt = new INIFile.INIVariableDef("StatLargeInt", iniDLWizardSets, "Statics for large interiors", INIFile.INIBoolType.OnOff, "On");
        private static INIFile.INIVariableDef iniStatIntExt = new INIFile.INIVariableDef("StatIntExt", iniDLWizardSets, "Statics for behave like exterior cells", INIFile.INIBoolType.OnOff, "On");
        private static INIFile.INIVariableDef iniStatIntWater = new INIFile.INIVariableDef("StatIntWater", iniDLWizardSets, "Statics for interiors with water", INIFile.INIBoolType.OnOff, "Off");
        private static INIFile.INIVariableDef iniActivators = new INIFile.INIVariableDef("Activators", iniDLWizardSets, "Include activators", INIFile.INIBoolType.Text, "True");
        private static INIFile.INIVariableDef iniMiscObj = new INIFile.INIVariableDef("MiscObj", iniDLWizardSets, "Include misc objects", INIFile.INIBoolType.Text, "True");
        private static INIFile.INIVariableDef iniUseStatOvr = new INIFile.INIVariableDef("UseStatOvr", iniDLWizardSets, "Use static overrides", INIFile.INIBoolType.Text, "True");
        private static INIFile.INIVariableDef iniFixMips = new INIFile.INIVariableDef("FixMips", iniDLWizardSets, "Change my texture files: complete their mipmaps", INIFile.INIBoolType.OnOff, "Off");
        // Procedural grass: keep grass MESHES in the library but leave their PLACEMENTS out of
        // usage.data, because mgeBake64 --grass (bakeGrass below) reduces them to a per-cell density
        // field (Data Files\distantland_xes\statics\grass.bin), which is what the host draws.
        // See tasks/dl-gen-ownership.md.
        private static INIFile.INIVariableDef iniProcGrass = new INIFile.INIVariableDef("ProcGrass", iniDLWizardSets, "Procedural grass", INIFile.INIBoolType.OnOff, "On");

        // set of keys to read at form creation
        private static INIFile.INIVariableDef[] iniDLWizardVars = {
            INIFile.iniDefEmpty,
            iniPlugSort,
            iniTexRes,
            iniNormRes,
            iniTex2Step,
            iniWorldMesh,
            iniMinStat,
            iniGrassDens, 
            iniStatMesh, 
            iniSkipMip,
            iniStatLargeInt,
            iniStatIntExt,
            iniStatIntWater,
            iniActivators, 
            iniMiscObj, 
            iniUseStatOvr,
            iniFixMips,
            iniProcGrass
        };

        // set of keys to write after plugin selection
        private static INIFile.INIVariableDef[] iniPlugsTab = {
            INIFile.iniDefEmpty,
            iniPlugSort
        };

        // set of keys to write after land texture created
        private static INIFile.INIVariableDef[] iniTexTab = {
            INIFile.iniDefEmpty,
            iniTexRes,
            iniNormRes,
            iniTex2Step
        };

        // set of keys to write after land mesh created
        private static INIFile.INIVariableDef[] iniMeshTab = {
            INIFile.iniDefEmpty,
            iniWorldMesh
        };

        // set of keys to write after statics created
        private static INIFile.INIVariableDef[] iniStatTab = {
            INIFile.iniDefEmpty,
            iniMinStat,
            iniGrassDens,
            iniStatMesh,
            iniSkipMip,
            iniStatLargeInt,
            iniStatIntExt,
            iniStatIntWater,
            iniActivators, 
            iniMiscObj, 
            iniUseStatOvr,
            iniFixMips,
            iniProcGrass
        };

        // configuration of setup steps
        private Dictionary<string, bool> SetupFlags = new Dictionary<string, bool>() {
            { "RunSetup", false },
            { "AutoRun", false },
            { "Debug", false },
            { "ChkLandTex", true },
            { "ChkLandMesh", true },
            { "ChkLandAuto", true },
            { "ChkStatics", true },
            { "EnaLandTex", true },
            { "EnaLandMesh", true },
            { "EnaLandAuto", true },
            { "EnaStatics", true },
        };

        private bool configure;

        /* Configuration methods */

        // loading all settings
        private void LoadSettings() {
            var iniFile = new INIFile(Statics.fn_inifile, iniDLWizardVars, true);
            configure = !iniFile.hasSection(iniDLWizardSets);
            if (configure) {
                iniFile.initialize();
                iniFile.save();
            }

            pluginDirs = new List<string>();
            var pluginDirsTmp = new List<string>(iniFile.getSectList(iniDLWizardPlugDirs));
            pluginDirsTmp.Sort();

            string lastDir = "";
            foreach (string s in pluginDirsTmp) {
                string casefoldDir = s.ToLowerInvariant();
                if (casefoldDir != lastDir) {
                    pluginDirs.Add(s);
                }
                lastDir = casefoldDir;
            }

            pluginList = new MWPlugins(Statics.fn_dataFiles, pluginDirs);
            switch ((int)iniFile.getKeyValue("PlugSort")) {
                case 0:
                    rbPlugsName.Checked = true;
                    break;
                case 1:
                    rbPlugsType.Checked = true;
                    break;
                case 2:
                    rbPlugsLoad.Checked = true;
                    break;
            }
            pluginsSort(null, null);
            preselectedPlugins = iniFile.getSectList(iniDLWizardPlugs);
            SelectPlugins(preselectedPlugins);

            cmbTexWorldResolution.SelectedIndex = (int)iniFile.getKeyValue("TexRes");
            cmbTexWorldNormalRes.SelectedIndex = (int)iniFile.getKeyValue("NormRes");
            cmbMeshWorldDetail.SelectedIndex = (int)iniFile.getKeyValue("WorldMesh");
            udStatMinSize.Value = (int)iniFile.getKeyValue("MinStat");
            udStatGrassDensity.Value = (int)iniFile.getKeyValue("GrassDens");
            cmbStatSkipMipLevels.SelectedIndex = (int)iniFile.getKeyValue("SkipMip");
            cbStatLargeInt.Checked = (iniFile.getKeyValue("StatLargeInt") == 1);
            cbStatIntExt.Checked = (iniFile.getKeyValue("StatIntExt") == 1);
            cbStatIntWater.Checked = (iniFile.getKeyValue("StatIntWater") == 1);
            cbStatActivators.Checked = (iniFile.getKeyValue("Activators") == 1);
            cbStatIncludeMisc.Checked = (iniFile.getKeyValue("MiscObj") == 1);
            cbStatOverrideList.Checked = (iniFile.getKeyValue("UseStatOvr") == 1);
            cbStatFixMips.Checked = (iniFile.getKeyValue("FixMips") == 1);
            cbStatProcGrass.Checked = (iniFile.getKeyValue("ProcGrass") == 1);

            lbStatOverrideList.Items.Clear();
            lbStatOverrideList.BeginUpdate();
            foreach (string overrideFile in iniFile.getSectList(iniDLWizardStatOvr)) {
                lbStatOverrideList.Items.Add(new OverrideListItem(overrideFile));
            }
            lbStatOverrideList.EndUpdate();
            lStatOverrideList.Enabled = (lbStatOverrideList.Items.Count == 0);
        }

        // saving settings after plugin selection
        private void SavePlugsSettings() {
            var iniFile = new INIFile(Statics.fn_inifile, iniPlugsTab, true);
            double temp;
            if (rbPlugsName.Checked) {
                temp = 0;
            } else if (rbPlugsType.Checked) {
                temp = 1;
            } else if (rbPlugsLoad.Checked) {
                temp = 2;
            } else {
                temp = 1;
            }
            iniFile.setKey("PlugSort", temp);
            iniFile.setSectList(iniDLWizardPlugDirs, pluginDirs.ToArray());

            var tempList = new List<string>();
            foreach (string s in clbPlugsModList.CheckedItems) {
                tempList.Add(s);
            }
            iniFile.setSectList(iniDLWizardPlugs, tempList.ToArray());
            var active = ActivePlugins();
            iniFile.setSectList(iniDLWizardExtraPlugs, tempList.FindAll(s => !active.Contains(s.ToLower(Statics.Culture))).ToArray());
            iniFile.save();
        }

        // saving settings after land texture creation
        private void SaveTexSettings() {
            var iniFile = new INIFile(Statics.fn_inifile, iniTexTab, true);
            iniFile.setKey("TexRes", cmbTexWorldResolution.SelectedIndex);
            iniFile.setKey("NormRes", cmbTexWorldNormalRes.SelectedIndex);
            iniFile.save();
        }

        // saving settings after land mesh creation
        private void SaveMeshSettings() {
            var iniFile = new INIFile(Statics.fn_inifile, iniMeshTab, true);
            iniFile.setKey("WorldMesh", (cmbMeshWorldDetail_auto ? -1 : (double)cmbMeshWorldDetail.SelectedIndex));
            iniFile.save();
        }

        // saving settings after statics creation
        private void SaveStatSettings() {
            var iniFile = new INIFile(Statics.fn_inifile, iniStatTab, true);
            iniFile.setKey("MinStat", (double)udStatMinSize.Value);
            iniFile.setKey("GrassDens", (double)udStatGrassDensity.Value);
            iniFile.setKey("SkipMip", cmbStatSkipMipLevels.SelectedIndex);
            iniFile.setKey("StatLargeInt", cbStatLargeInt.Checked);
            iniFile.setKey("StatIntExt", cbStatIntExt.Checked);
            iniFile.setKey("StatIntWater", cbStatIntWater.Checked);
            iniFile.setKey("Activators", cbStatActivators.Checked);
            iniFile.setKey("MiscObj", cbStatIncludeMisc.Checked);
            iniFile.setKey("UseStatOvr", cbStatOverrideList.Checked);
            iniFile.setKey("FixMips", cbStatFixMips.Checked);
            iniFile.setKey("ProcGrass", cbStatProcGrass.Checked);

            var tempList = new List<string>();
            foreach (OverrideListItem item in lbStatOverrideList.Items) {
                tempList.Add(item.FileName);
            }
            iniFile.setSectOrderedList(iniDLWizardStatOvr, tempList.ToArray());
            iniFile.save();
        }

        /* Background workers */

        private void workerInitBSAs(object sender, System.ComponentModel.DoWorkEventArgs e) {
            try {
                File.Delete(Statics.fn_dlLog);
            } catch {
            }
            BSA.InitBSAs();
        }

        private void workerFInitBSAs(object sender, System.ComponentModel.RunWorkerCompletedEventArgs e) {
            if (e.Error != null) {
                DumpError(e.Error);
                MessageBox.Show(strings["LoadBSAError"] + "\n\n" + e.Error.ToString());
                ChangingPage = true;
                Close();
                return;
            }
            if (e.Result != null) {
                warnings = (List<string>)e.Result;
                allWarnings.AddRange(warnings);
                saveWarnings("BSAs");
                if (!SetupFlags["AutoRun"]) {
                    statusWarnings.Text = warnings.Count + " " + strings["WarningCount"];
                    statusWarnings.Enabled = true;
                }
            }
            statusText.Text = strings["LoadBSAStatus"];
            statusProgress.Style = ProgressBarStyle.Continuous;
            backgroundWorker.DoWork -= workerInitBSAs;
            backgroundWorker.RunWorkerCompleted -= workerFInitBSAs;
            bPlugsRun.Enabled = true;
            if (automatic) {
                RunAutomatic();
            }
        }

        private void workerLoadPlugins(object sender, System.ComponentModel.DoWorkEventArgs e) {
            DefaultTex = new LTEX();
            DefaultTex.FilePath = "_land_default.tga";
            DefaultTex.index = 0;
            try {
                DefaultTex.LoadTexture();
            } catch (Exception ex) {
                throw new ApplicationException("Failed to load default ground texture (" + ex.Message + ")", ex);
            }

            // Every land texture the LTEX records name, for the mip repair below.
            var landTexPaths = new List<string>();

            const int invalidCellCoord = -99999;
            int progress = 0;
            var warnings = new List<string>();

            foreach (string file in files) {
                if (DEBUG) {
                    allWarnings.Add("Loading plugin: " + file);
                }
                lastFileProcessed = file;
                var br = new BinaryReader(File.OpenRead(file), Statics.ESPEncoding);
                var rr = new RecordReader(br);
                var Textures = new Dictionary<int, LTEX>();
                Textures.Add(0, DefaultTex);

                while (rr.NextRecord()) {
                    if (rr.Tag == "LTEX") {
                        var tex = new LTEX();
                        while (rr.NextSubrecord()) {
                            if (rr.SubTag == "INTV") {
                                tex.index = br.ReadInt32() + 1;
                            } else if (rr.SubTag == "DATA") {
                                tex.FilePath = rr.ReadCString().ToLowerInvariant();
                            }
                        }
                        try {
                            tex.LoadTexture();
                        } catch (Exception ex) {
                            // Log texture errors, except for known errors in morrowind.esm
                            var fi = new FileInfo(file);
                            if (fi.Name.ToLowerInvariant() != "morrowind.esm") {
                                warnings.Add("Texture '" + tex.FilePath + "' in plugin '" + file + "' failed to load (" + ex.Message + ")");
                            }
                            tex.tex = DefaultTex.tex;
                        }
                        Textures.Add(tex.index, tex);
                        landTexPaths.Add(tex.FilePath);
                    }
                }
                br.Close();
                backgroundWorker.ReportProgress(++progress);
            }
            // Complete truncated mip chains on the LOOSE land textures. Append-only, authored mips
            // kept byte-for-byte, originals backed up under distantland_xes\\mipfix_backup, BSA-packed
            // vanilla assets never touched. The Forge host renders terrain from these directly
            // (tasks/forge-terrain.md) and buckets them into Texture2DArrays, where ONE short source
            // caps the mip chain of every texture sharing its bucket. This is the only point where
            // the whole land-texture set is known. `_land_default.tga` is added explicitly: it is
            // constructed outside the LTEX branch and is the most-drawn land texture there is.
            landTexPaths.Add(DefaultTex.FilePath);
            MGEgui.DirectX.LandMipFixer.Reset();
            if (cbStatFixMips.Checked) {   // it rewrites the user's own texture files: only when they asked for it
                MGEgui.DirectX.LandMipFixer.Run(landTexPaths);
            }
            if (MGEgui.DirectX.LandMipFixer.Fixed > 0 || MGEgui.DirectX.LandMipFixer.SkippedBsa > 0) {
                warnings.Add("Land texture mipmaps: completed " + MGEgui.DirectX.LandMipFixer.Fixed
                    + " incomplete chain(s) (originals backed up to "
                    + MGEgui.DirectX.StaticTexCreator.MipFixBackupDir + "), skipped "
                    + MGEgui.DirectX.LandMipFixer.SkippedBsa + " BSA-packed.");
                foreach (string mp in MGEgui.DirectX.LandMipFixer.FixedPaths) {
                    warnings.Add("  mip-fixed land texture: " + mp);
                }
                foreach (string mp in MGEgui.DirectX.LandMipFixer.BsaSkippedPaths) {
                    warnings.Add("  incomplete mips, BSA-packed (not modified): " + mp);
                }
            }

            if (warnings.Count > 0) {
                e.Result = warnings;
            }
        }

        private void workerFLoadPlugins(object sender, System.ComponentModel.RunWorkerCompletedEventArgs e) {
            if (e.Error != null) {
                DumpError(e.Error);
                MessageBox.Show(strings["LoadLandError"] + "\n<" + lastFileProcessed + ">\n\n" + e.Error.ToString());
                ChangingPage = true;
                Close();
                return;
            }
            statusProgress.Value = 0;
            if (e.Result != null) {
                warnings = (List<string>)e.Result;
                allWarnings.AddRange(warnings);
                saveWarnings("Plugins");
                if (!SetupFlags["AutoRun"]) {
                    statusWarnings.Text = warnings.Count + " " + strings["WarningCount"];
                    statusWarnings.Enabled = true;
                }
            }
            if (DEBUG) {
                allWarnings.Add("Plugin land data loaded");
            }
            statusText.Text = strings["LoadLandStatus"];
            backgroundWorker.DoWork -= workerLoadPlugins;
            backgroundWorker.RunWorkerCompleted -= workerFLoadPlugins;
            SavePlugsSettings();
            // T4 (tasks/forge-terrain.md): the world-texture and world-mesh stages are GONE. The Forge
            // host reads the LAND records itself at launch and draws the real heightfield, so there is
            // nothing left here to bake - and the OOM that used to end this wizard was 32-bit address
            // space in exactly those two stages. Plugins now hand straight to statics.
            LTEX.ReleaseCache();
            if (SetupFlags["AutoRun"]) {
                setFinishDesc(3);
                if (SetupFlags["ChkStatics"]) {
                    bStatRun_Click(null, null);
                } else {
                    bStatSkip_Click(null, null);
                }
            } else {
                if (lbStatOverrideList.Items.Count == 0) {
                    lStatOverrideList.Visible = true;
                }
                ChangingPage = true;
                tabControl.SelectedTab = tabStat;
                statusWarnings.Text = strings["NoWarnings"];
                statusWarnings.Enabled = false;
                bStatExportStatics.Enabled = true;
                bStatRun.Enabled = true;
                bStatSkip.Enabled = true;
            }
        }

        private struct CreateStaticsArgs {
            public float MinSize;
            public int MipSkip;
            public List<string> OverrideFiles;
            public bool UseOverrideList;
            public bool Activators;
            public bool Misc;
            public bool FixMips;
            public bool ProcGrass;
        }

        private void GrassDensityThreshold(float GrassDensity, KeyValuePair<string, Dictionary<string, StaticReference>> cellStatics, KeyValuePair<string, StaticReference> pair, Random rnd, List<StaticToRemove> UsedStaticsToRemove) {
            if (GrassDensity < 1.0f) {
                // remove some of the grass to improve performance
                if (rnd.NextDouble() >= GrassDensity) {
                    UsedStaticsToRemove.Add(new StaticToRemove(cellStatics.Key, pair.Key));
                }
            } else if (GrassDensity == 0.0f) {
                // Remove all grass
                UsedStaticsToRemove.Add(new StaticToRemove(cellStatics.Key, pair.Key));
            }
        }

        enum OverrideFileSection {
            Default, Names, Interiors, DynamicVis
        }

        private void ParseOverrideFiles(List<string> overrideFiles, Dictionary<string, StaticOverride> overrideList, Dictionary<string, bool> namedObjectDisables, Dictionary<string, bool> interiorEnables, DynamicVisDataSet dynamicVisDataSet, List<string> staticsWarnings) {
            foreach (string filename in overrideFiles) {
                if (DEBUG) {
                    allWarnings.Add("Loading override: " + filename);
                }

                try {
                    using (var sr = new StreamReader(filename)) {
                        OverrideFileSection section = OverrideFileSection.Default;
                        string line, key, value;
                        int index;

                        while (!sr.EndOfStream) {
                            // Read line, trim and remove comment
                            line = sr.ReadLine().ToLower(Statics.Culture);

                            index = 0;
                            while (index != -1) {
                                index = line.IndexOf(':', index);
                                if (index == -1) { break; }

                                // Check for escaped comment character
                                if (index > 0 && line[index-1] == '\\') {
                                    ++index;
                                }
                                else {
                                    line = line.Substring(0, index);
                                    break;
                                }
                            }
                            line = line.Trim();

                            // Skip blank lines
                            if (line.Length == 0) { continue; }

                            // Check for section change
                            if (line.StartsWith("[") && line.EndsWith("]") && !line.EndsWith("\\]")) {
                                string section_name = line.Substring(1, line.Length - 2);

                                if (section_name == "names") { section = OverrideFileSection.Names; }
                                else if (section_name == "interiors") { section = OverrideFileSection.Interiors; }
                                else if (section_name == "dynamic_vis") { section = OverrideFileSection.DynamicVis; }

                                continue;
                            }

                            // Key-value parse
                            index = line.LastIndexOf('=');
                            if (index != -1) {
                                key = line.Substring(0, index).Trim();
                                value = line.Substring(index + 1).Trim();
                            }
                            else {
                                key = null;
                                value = null;
                            }

                            switch (section) {
                                case OverrideFileSection.Default:
                                    if (key != null) {
                                        overrideList[key] = new StaticOverride(value);
                                    } else {
                                        staticsWarnings.Add("Warning: Failed to parse line in override list '" + filename + "': '" + line + "'");
                                    }
                                    break;
                                case OverrideFileSection.Names:
                                    if (key != null) {
                                        switch (value) {
                                            case "enable":
                                                namedObjectDisables[key] = false;
                                                break;
                                            case "disable":
                                                namedObjectDisables[key] = true;
                                                break;
                                            default:
                                                staticsWarnings.Add("Warning: Invalid keyword in override names '" + filename + "': '" + line + "'");
                                                break;
                                        }
                                    }
                                    else {
                                        // Object name only, disable object by default
                                        namedObjectDisables[line] = true;
                                    }
                                    break;
                                case OverrideFileSection.Interiors:
                                    if (key != null) {
                                        switch (value) {
                                            case "enable":
                                                interiorEnables[key] = true;
                                                break;
                                            case "disable":
                                                interiorEnables[key] = false;
                                                break;
                                            default:
                                                staticsWarnings.Add("Warning: Invalid keyword in override cells '" + filename + "': '" + line + "'");
                                                break;
                                        }
                                    }
                                    else {
                                        // Cell name only, enable interior by default
                                        interiorEnables[line] = true;
                                    }
                                    break;
                                case OverrideFileSection.DynamicVis:
                                    bool valid = false;

                                    if (key != null) {
                                        var dvg = new DynamicVisGroup(key, value);
                                        if (dvg.Valid) {
                                            // Add new / re-use existing vis group
                                            dvg = dynamicVisDataSet.AddMerge(dvg);
                                            // Assign to objects
                                            dynamicVisDataSet.Assign(key, dvg);
                                            valid = true;
                                        }
                                    }
                                    if (!valid) {
                                        staticsWarnings.Add("Warning: Failed to parse line in dynamic vis '" + filename + "': '" + line + "'");
                                    }
                                    break;
                            }
                        }
                    }
                } catch (Exception ex) {
                    staticsWarnings.Add("Error: Could not import statics override list '" + filename + "'\r\n" + ex.Message);
                }
            }

            // Assign unique indexes to dynamic vis groups, starting at 1
            int i = 1;
            foreach (var v in dynamicVisDataSet.visGroups) {
                v.Index = i++;
            }
        }

        void workerCreateStatics(object sender, System.ComponentModel.DoWorkEventArgs e) {
            var args = (CreateStaticsArgs)e.Argument;
            var staticsWarnings = new List<string>();
            var overrideList = new Dictionary<string, StaticOverride>();
            var namedObjectDisables = new Dictionary<string, bool>();
            var interiorEnables = new Dictionary<string, bool>();
            var dynamicVisDataSet = new DynamicVisDataSet();

            StaticsList.Clear();
            UsedStaticsList.Clear();
            StaticMap.Clear();
            LightDefs.Clear();
            UsedLightsList.Clear();
            lightsSkippedFlagged = 0;
            GrassObjectIds.Clear();
            GrassModelsUsed.Clear();
            grassRefsDiverted = 0;

            if (args.UseOverrideList && args.OverrideFiles.Count > 0) {
                ParseOverrideFiles(args.OverrideFiles, overrideList, namedObjectDisables, interiorEnables, dynamicVisDataSet, staticsWarnings);
            }

            Directory.CreateDirectory(Statics.fn_statics);
            foreach (string file in files) {
                if (DEBUG) {
                    allWarnings.Add("Parsing for statics definitions: " + file);
                }
                var br = new BinaryReader(File.OpenRead(file), Statics.ESPEncoding);
                try {
                    ParseFileForStatics(br, overrideList, args.Activators, args.Misc, namedObjectDisables, null, dynamicVisDataSet);
                } catch (Exception ex) {
                    staticsWarnings.Add("Parse statics failed on \"" + file + "\"\n\n" + ex.ToString());
                }
                br.Close();
            }

            // Match the modded near lights: apply LetThereBeDarkness's per-light-name radius/colour
            // override + global radius scaling to the collected LIGH defs (its editLights() edits every
            // base light record globally by name; the DL baker operates on the same base records). This
            // runs before the cell parse, so the placements copy the already-transformed values.
            ApplyLtbdMods(staticsWarnings);
            dlLtbdModded = ltbdTransformed; dlLtbdActive = ltbdActive; dlLtbdScale = ltbdScale;

            // Classify grass BEFORE the cell parse. It has to happen here, not after: the whole
            // point is that grass references never enter UsedStaticsList, and by the time the parse
            // has finished the memory has already been spent -- 12M placements at ~190 bytes each is
            // what exhausted the 32-bit heap in the first place.
            // The rule mirrors mgeBake64's exactly (see mgeBake64/grassbake.cpp): a model under
            // grass\ is grass unless an override says otherwise, and an override naming any other
            // explicit type is the modder's opt-out for grass that must sit exactly where it was
            // placed.
            if (args.ProcGrass) {
                foreach (var pair in StaticsList) {
                    string model = pair.Value.Model;
                    bool isGrass;
                    StaticOverride so;
                    if (overrideList.TryGetValue(model, out so)) {
                        if (so.Ignore) {
                            continue;   // dropped by the NIF pass anyway; leave it on the old path
                        }
                        if (so.Type == StaticType.Grass) {
                            isGrass = true;
                        } else if (so.Type != StaticType.Auto) {
                            isGrass = false;    // precision placement opt-out
                        } else {
                            isGrass = model.StartsWith("grass\\");
                        }
                    } else {
                        isGrass = model.StartsWith("grass\\");
                    }
                    if (isGrass) {
                        GrassObjectIds.Add(pair.Key);
                    }
                }
            }

            backgroundWorker.ReportProgress(1, strings["StaticsGenerate1"]);
            UsedStaticsList.Add("", new Dictionary<string, StaticReference>());
            foreach (string file in files) {
                if (DEBUG) {
                    allWarnings.Add("Parsing for used statics: " + file);
                }
                var br = new BinaryReader(File.OpenRead(file), Statics.ESPEncoding);
                var fi = new FileInfo(file);
                try {
                    ParseFileForInteriors(br, interiorEnables);
                    br.BaseStream.Position = 0;
                    ParseFileForCells(br, fi.Name, namedObjectDisables, interiorEnables);
                } catch (Exception ex) {
                    staticsWarnings.Add("Parsing cells failed on \"" + file + "\"\n\n" + ex.ToString());
                }
                br.Close();
            }

            // Generate a list of the NIF files we need to load
            backgroundWorker.ReportProgress(2, strings["StaticsGenerate2"]);
            var UsedNifList = new List<string>();
            foreach (KeyValuePair<string, Dictionary<string, StaticReference>> cellStatics in UsedStaticsList) {
                foreach (KeyValuePair<string, StaticReference> pair in cellStatics.Value) {
                    string nif_name = StaticsList[pair.Value.Name].Model;
                    if (!UsedNifList.Contains(nif_name)) {
                        UsedNifList.Add(nif_name);
                    }
                }
            }
            // Grass placements were diverted to the density field, so no entry in UsedStaticsList
            // names their meshes any more -- fold them back in explicitly or static_meshes ships
            // without a single grass mesh and the host has nothing to scatter.
            // Sorted, not HashSet order: the library's ordinals are what nifmap.txt publishes, and a
            // re-bake that shuffles them for no reason makes every diff between two bakes unreadable.
            var grassModelsSorted = new List<string>(GrassModelsUsed);
            grassModelsSorted.Sort(StringComparer.Ordinal);
            foreach (string nif_name in grassModelsSorted) {
                if (!UsedNifList.Contains(nif_name)) {
                    UsedNifList.Add(nif_name);
                }
            }

            backgroundWorker.ReportProgress(3, strings["StaticsGenerate3"]);
            unsafe {
                NativeMethods.BeginStaticCreation((IntPtr)DXMain.device.ComPointer, Statics.fn_statmesh);
            }
            // Hero distant-statics animation side file (MGE XE mod: ghostfence + lava). Joins to the
            // static_meshes library by record index, so it must bracket the SAME ProcessNif run.
            NativeMethods.BeginHeroAnim(Statics.fn_heroanim);
            var rnd = new Random();
            try {
                // Try to load the NIFs and remove any from the list that fail or are too small
                for (int i = 0; i < UsedNifList.Count; i++) {
                    string name = UsedNifList[i];
                    byte[] data;

                    // Set default simplification level to None until the simplifier code is fixed.
                    float simplify = 1.0f;

                    // Try to load a version of the file that ends with '_dist' first.
                    // This allows people to supply a different version of the NIF to be
                    // rendered by distant land.  For example, a low poly nif.
                    string file_name = name;
                    string extension = "";
                    int dot_pos = file_name.LastIndexOf('.');
                    if (dot_pos != -1) {
                        extension = file_name.Substring(dot_pos, file_name.Length - dot_pos);
                        file_name = file_name.Substring(0, dot_pos);
                    }
                    string dist_name = file_name + "_dist" + extension;
                    string hero_name = file_name + "_herodist" + extension;
                    bool heroThisNif = false;
                    try {
                        // Highest priority: a <model>_herodist.nif hero copy - the REAL multi-layer mesh
                        // whose per-subset UV keys + alpha blending we capture (MGE XE mod). Its mere
                        // presence is the opt-in, so only ghostfence/lava (which ship such a copy) qualify.
                        data = BSA.GetNif(hero_name);
                        heroThisNif = true;
                        simplify = 1.0f;
                    } catch {
                        // No hero copy; fall back to the '_dist' low-poly stand-in, then the real NIF.
                        try {
                            data = BSA.GetNif(dist_name);
                            // Do not simplify '_dist' NIFs.
                            simplify = 1.0f;
                        } catch {
                            // We didn't find a NIF file with '_dist' in its name,
                            // so search for the normal NIF file now.
                            try {
                                data = BSA.GetNif(name);
                            } catch {
                                data = null;
                            }
                        }
                    }

                    if (data == null) {
                        // Remove entry if loading failed
                        UsedNifList.RemoveAt(i--);
                    } else {
                        try {
                            backgroundWorker.ReportProgress(3, strings["StaticsGenerate3Nif"] + name);
                            if (DEBUG) {
                                allWarnings.Add("Processing NIF: " + name);
                            }

                            // Capture real UV keys + alpha only for the hero copy; every other NIF bakes
                            // exactly as before (self-corrects each iteration, so a throw can't leak it).
                            NativeMethods.SetHeroMode(heroThisNif ? 1 : 0);

                            float size = -1;
                            if (overrideList.ContainsKey(name)) {
                                StaticOverride so = overrideList[name];
                                if (!so.Ignore || so.NamesNoIgnore) {
                                    //simplify = so.Simplify.HasValue ? so.Simplify.Value : simplify;
                                    size = NativeMethods.ProcessNif(data, data.Length, simplify, args.MinSize, (byte)so.Type);
                                }
                            } else {
                                // Set static classification based on the file path
                                StaticType classifier = StaticType.Auto;
                                if (name.StartsWith("grass\\")) {
                                    classifier = StaticType.Grass;
                                } else if (name.StartsWith("trees\\")) {
                                    classifier = StaticType.Tree;
                                } else if (name.StartsWith("x\\")) {
                                    classifier = StaticType.Building;
                                }

                                size = NativeMethods.ProcessNif(data, data.Length, simplify, args.MinSize, (byte)classifier);
                            }

                            if (size < 0) {
                                // Remove entry if processing failed
                                UsedNifList.RemoveAt(i--);
                            }
                        } catch (Exception ex) {
                            staticsWarnings.Add("Failed to process NIF " + name + "\n    " + ex.ToString());
                            UsedNifList.RemoveAt(i--);
                        }
                    }
                }
            } finally {
                NativeMethods.SetHeroMode(0);
                NativeMethods.EndStaticCreation();
                NativeMethods.EndHeroAnim();
            }

            // Reset used distant static ID numbers to match NIF list order
            var NifMap = new Dictionary<string, uint>();
            uint count = 0;
            foreach (string name in UsedNifList) {
                NifMap[name] = count++;
            }

            // static_meshes is written in exactly this order and stores no model names, so its
            // ordinals are only meaningful next to this list. The Forge host needs it to resolve
            // grass.bin's mesh paths; anything else keyed by ordinal can use it too.
            try {
                using (var nm = new StreamWriter(File.Create(Statics.fn_nifmap), Statics.ESPEncoding)) {
                    foreach (string name in UsedNifList) {
                        nm.WriteLine(name);
                    }
                }
            } catch (Exception ex) {
                staticsWarnings.Add("Could not write " + Statics.fn_nifmap + "\n    " + ex.ToString());
            }

            // Determine floating point grass density
            var UsedStaticsToRemove = new List<StaticToRemove>();
            float GrassDensity = (float)udStatGrassDensity.Value / 100.0f;

            foreach (var cellStatics in UsedStaticsList) {
                foreach (var pair in cellStatics.Value) {
                    string nif_name = StaticsList[pair.Value.Name].Model;
                    if (NifMap.ContainsKey(nif_name)) {
                        pair.Value.StaticID = NifMap[nif_name];
                    } else {
                        UsedStaticsToRemove.Add(new StaticToRemove(cellStatics.Key, pair.Key));
                    }
                    if (nif_name.StartsWith("grass\\") || (overrideList.ContainsKey(nif_name) && overrideList[nif_name].Type == StaticType.Grass)) {
                        if (overrideList.ContainsKey(nif_name)) {
                            if (overrideList[nif_name].Density >= 0) {
                                GrassDensityThreshold(overrideList[nif_name].Density, cellStatics, pair, rnd, UsedStaticsToRemove);
                            } else {
                                GrassDensityThreshold(GrassDensity, cellStatics, pair, rnd, UsedStaticsToRemove);
                            }
                        } else {
                            GrassDensityThreshold(GrassDensity, cellStatics, pair, rnd, UsedStaticsToRemove);
                        }
                    }
                }
            }
            foreach (StaticToRemove key in UsedStaticsToRemove) {
                UsedStaticsList[key.Worldspace].Remove(key.Reference);
            }

            backgroundWorker.ReportProgress(4, strings["StaticsGenerate4"]);
            using (var bw = new BinaryWriter(File.Create(Statics.fn_usagedata), Statics.ESPEncoding)) {
                bw.Write(UsedNifList.Count);

                // Write dynamic vis data
                bw.Write(dynamicVisDataSet.visGroups.Count);
                foreach (var vis in dynamicVisDataSet.visGroups) {
                    vis.Write(bw);
                }

                // Write main worldspace statics usage
                var mainWorldspace = UsedStaticsList[""];
                bw.Write(mainWorldspace.Count);
                foreach (KeyValuePair<string, StaticReference> pair in mainWorldspace) {
                    pair.Value.Write(bw);
                }

                mainWorldspace.Clear();
                UsedStaticsList.Remove("");

                // Write cells' statics usage
                foreach (var cellStatics in UsedStaticsList) {
                    int cellStaticsCount = cellStatics.Value.Count;
                    // Don't write cells with zero distant statics, as it would be confused with the terminator
                    if (cellStaticsCount == 0) {
                        continue;
                    }

                    bw.Write(cellStaticsCount);
                    bw.Write(cellStatics.Key.PadRight(64, '\0').ToCharArray());
                    foreach (var pair in cellStatics.Value) {
                        pair.Value.Write(bw);
                    }
                }

                // Write terminator
                bw.Write((int)0);
                bw.Write((float)Convert.ToSingle(udStatMinSize.Value));
            }

            // Baked static point lights for the Forge deferred distant lightmap. Main worldspace
            // ("") only -- distant lighting is an exterior concern. Record layout per light:
            //   float posX,posY,posZ; float radius; byte r,g,b; byte flags(bit0=hasMesh);
            //   ushort visIndex   (v2; 0 = ungated, else the dynamic-vis group that gates it)
            //   ushort fixtureIndex; short quat[4]   (v3; fixture gobos -- see BuildFixtureLibrary.
            //   v3 also moves the position from the reference origin to the AttachLight node.)
            // Negative + OffByDefault lights were already dropped at parse (never enter LightDefs).
            // Radius is the base LHDT radius (vanilla does not scale light range by ref XSCL).
            Dictionary<string, LightReference> mainLights;
            if (!UsedLightsList.TryGetValue("", out mainLights)) {
                mainLights = new Dictionary<string, LightReference>();
            }
            int lightsMeshless = 0, lightsAttached = 0, lightsFixture = 0;
            dlFixtures = BuildFixtureLibrary(mainLights, staticsWarnings);
            using (var lbw = new BinaryWriter(File.Create(Statics.fn_lightsdata), Statics.ESPEncoding)) {
                lbw.Write((int)3);              // version (v3 = + fixtureIndex + quat, AttachLight position)
                lbw.Write(mainLights.Count);
                foreach (var lp in mainLights) {
                    if (!lp.Value.HasMesh) { lightsMeshless++; }
                    if (lp.Value.Attached) { lightsAttached++; }
                    if (lp.Value.FixtureIndex != 0xFFFF) { lightsFixture++; }
                    lp.Value.Write(lbw);
                }
            }
            dlLightsAttached = lightsAttached;
            dlLightsFixture = lightsFixture;
            dlLightsBaked = mainLights.Count;
            dlLightsMeshless = lightsMeshless;
            dlLightsSkipped = lightsSkippedFlagged;
            dlProcGrass = args.ProcGrass;
            dlGrassDiverted = grassRefsDiverted;
            dlGrassModels = GrassModelsUsed.Count;

            if (!File.Exists(Statics.fn_statmesh)) {
                return;
            }

            setFinishDesc(4);
            backgroundWorker.ReportProgress(5, strings["StaticsGenerate5"]);
            {
                // Size each distant-statics texture to the object's projected screen size at the
                // near->distant LOD switch (bbox-driven), one mip above for safety.
                // See tasks/forge-dl-lod-textures.md.
                float switchDist = 4.8f * 8192.0f;      // where the host leaves a static's own textures at the latest
                float hFov = Statics.pictureFov * (float)System.Math.PI / 180.0f;
                int renderWidth = Statics.pictureWidth;
                float pixelsPerWorld = renderWidth / (2.0f * switchDist * (float)System.Math.Tan(hFov * 0.5));

                var stc = new StaticTexCreator(pixelsPerWorld, 64, args.FixMips);
                int vert_size = NativeMethods.GetCompressedVertSize(), face_size = 6;

                // Per-NIF LARGEST INSTANCE SCALE. The node radius below is the BASE MESH's, so a rock
                // the world places at 3x used to be sized as if it were 1x, and it is exactly the big
                // statics that the sizing exists for (user, 2026-09-20: "big statics ... DL is not
                // picking the right texel density for them"). The deferred refinement in
                // tasks/forge-dl-lod-textures.md; the references are still in memory here.
                var nifMaxScale = new Dictionary<string, float>();
                foreach (var cellStatics in UsedStaticsList) {
                    foreach (var pair in cellStatics.Value) {
                        string nifName = StaticsList[pair.Value.Name].Model;
                        float refScale = pair.Value.Scale > 0.0f ? pair.Value.Scale : 1.0f;
                        float prevScale;
                        if (!nifMaxScale.TryGetValue(nifName, out prevScale) || refScale > prevScale) {
                            nifMaxScale[nifName] = refScale;
                        }
                    }
                }

                // Phase 1: walk the mesh library, record the largest bounding size per texture.
                var texMaxExtent = new Dictionary<string, float>();
                var texFirstName = new Dictionary<string, string>();
                using (var br = new BinaryReader(File.OpenRead(Statics.fn_statmesh), Statics.ESPEncoding)) {
                    foreach (var name in UsedNifList) {
                        float nifScale;
                        if (!nifMaxScale.TryGetValue(name, out nifScale) || nifScale <= 0.0f) {
                            nifScale = 1.0f;
                        }
                        int nodes = br.ReadInt32();
                        br.BaseStream.Position += 16; // Byte count: 4 - radius, 12 - center
                        int type = br.BaseStream.ReadByte();
                        for (int j = 0; j < nodes; j++) {
                            float radius = br.ReadSingle();
                            br.BaseStream.Position += 36; // Byte count: 12 - center, 12 - AABB min, 12 - AABB max
                            int verts = br.ReadInt32();
                            int faces = br.ReadInt32();
                            br.BaseStream.Position += verts * vert_size + faces * face_size;
                            br.BaseStream.Position += 2; // Byte count: 2 - flags
                            short chars = br.ReadInt16();
                            string path = new string(br.ReadChars(chars - 1));
                            br.BaseStream.Position += 1;

                            if (type != (int)StaticType.Grass && type != (int)StaticType.Tree) {
                                float extent = 2.0f * radius * nifScale;
                                float prev;
                                if (!texMaxExtent.TryGetValue(path, out prev) || extent > prev) {
                                    texMaxExtent[path] = extent;
                                    texFirstName[path] = name;
                                }
                            }
                        }
                    }
                }

                // Fixture gobo meshes cut out their alpha on the host as well, and most light
                // textures live in BSAs the host cannot read, so they need LOD copies here too. Sized
                // by the fixture's own bound; a texture a real static already uses keeps its size.
                if (File.Exists(Statics.fn_fixturemesh)) {
                    using (var br = new BinaryReader(File.OpenRead(Statics.fn_fixturemesh), Statics.ESPEncoding)) {
                        while (br.BaseStream.Position < br.BaseStream.Length) {
                            int nodes = br.ReadInt32();
                            br.BaseStream.Position += 17; // Byte count: 4 - radius, 12 - center, 1 - type
                            for (int j = 0; j < nodes; j++) {
                                float radius = br.ReadSingle();
                                br.BaseStream.Position += 36;
                                int verts = br.ReadInt32();
                                int faces = br.ReadInt32();
                                br.BaseStream.Position += verts * vert_size + faces * face_size;
                                br.BaseStream.Position += 2;
                                short chars = br.ReadInt16();
                                string path = new string(br.ReadChars(chars - 1));
                                br.BaseStream.Position += 1;
                                if (path.Length > 0 && !texMaxExtent.ContainsKey(path)) {
                                    texMaxExtent[path] = 2.0f * radius;
                                    texFirstName[path] = "light fixture";
                                }
                            }
                        }
                    }
                }

                // Phase 2: create one LOD texture per unique path, sized by its largest user.
                var texStopwatch = System.Diagnostics.Stopwatch.StartNew();
                foreach (var kv in texMaxExtent) {
                    try {
                        bool ok = stc.LoadTexture(kv.Key, kv.Value);
                        if (!ok) {
                            staticsWarnings.Add(String.Format(strings["MissingTexture"], kv.Key, texFirstName[kv.Key]));
                        }
                    } catch (ArgumentException) {
                    }
                }
                texStopwatch.Stop();

                dlStaticsTexMs = texStopwatch.ElapsedMilliseconds;
                dlSliced = stc.Sliced;
                dlResampled = stc.Resampled;
                dlMagenta = stc.Magenta;
                dlParamMaps = stc.ParamMaps;
                dlMagentaPaths = stc.MagentaPaths;
                dlResampledPaths = stc.ResampledPaths;
                dlMipFixed = stc.MipFixed;
                dlMipFixSkippedBsa = stc.MipFixSkippedBsa;
                dlMipFixedPaths = stc.MipFixedPaths;
                dlBsaSkippedPaths = stc.BsaSkippedPaths;

                stc.Dispose();
            }

            if (args.ProcGrass) {
                BakeGrass(args, staticsWarnings);
            }

            if (staticsWarnings.Count > 0) {
                e.Result = staticsWarnings;
            }
        }

        // The grass field: mgeBake64 reads the ticked plugins from our ini (saved when the plugins were chosen).
        private void BakeGrass(CreateStaticsArgs args, List<string> warnings) {
            string cmd = "--grass --mw . --no-ini-ovr";
            if (args.UseOverrideList) {
                foreach (string f in args.OverrideFiles) {
                    cmd += " --ovr \"" + f + "\"";
                }
            }
            try {
                var info = new System.Diagnostics.ProcessStartInfo(Path.Combine(Statics.dir, "mgeBake64.exe"), cmd) {
                    UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true
                };
                using (var p = System.Diagnostics.Process.Start(info)) {
                    string said = p.StandardOutput.ReadToEnd();
                    p.WaitForExit();
                    File.AppendAllText(Statics.fn_dlLog, said + "\r\n");
                    if (p.ExitCode != 0) {
                        warnings.Add("The grass could not be made (mgeBake64 returned " + p.ExitCode + "):\r\n" + said);
                    }
                }
            } catch (Exception ex) {
                warnings.Add("The grass could not be made: " + ex.Message);
            }
        }

        // Distant-statics LOD-texture report (populated by workerCreateStatics)
        private long dlStaticsTexMs;
        private int dlSliced, dlResampled, dlMagenta, dlParamMaps;
        private List<string> dlMagentaPaths;
        private List<string> dlResampledPaths;
        private int dlMipFixed, dlMipFixSkippedBsa;
        private List<string> dlMipFixedPaths;
        private List<string> dlBsaSkippedPaths;
        private int dlLightsBaked, dlLightsMeshless, dlLightsSkipped;
        private int dlFixtures, dlLightsAttached, dlLightsFixture;
        private long dlGrassDiverted; private int dlGrassModels; private bool dlProcGrass;
        private int dlLtbdModded; private bool dlLtbdActive; private float dlLtbdScale;

        void workerFCreateStatics(object sender, System.ComponentModel.RunWorkerCompletedEventArgs e) {
            if (e != null) {
                if (e.Error != null) {
                    DumpError(e.Error);
                    MessageBox.Show(strings["StaticsError"] + "\n\n" + e.Error.ToString());
                    ChangingPage = true;
                    Close();
                    return;
                }
                statusProgress.Value = 0;
                if (e.Result != null) {
                    warnings = (List<string>)e.Result;
                    allWarnings.AddRange(warnings);
                    saveWarnings("Statics");
                    if (!SetupFlags["AutoRun"]) {
                        statusWarnings.Text = warnings.Count + " " + strings["WarningCount"];
                        statusWarnings.Enabled = true;
                    }
                }
                if (DEBUG) {
                    allWarnings.Add("Distant statics created");
                }
                statusText.Text = strings["StaticsStatus"];
                backgroundWorker.DoWork -= workerCreateStatics;
                backgroundWorker.RunWorkerCompleted -= workerFCreateStatics;
                SaveStatSettings();
            }
            if (!DEBUG && SetupFlags["AutoRun"] && allWarnings.Count > 0) {
                warnings.Clear();
                warnings.AddRange(allWarnings);
                statusWarnings.Text = warnings.Count + " " + strings["WarningCount"];
                statusWarnings.Enabled = true;
            }
            if (DEBUG) {
                warnings = new List<string>(allWarnings);
                statusWarnings.Text = warnings.Count + " " + strings["WarningCount"];
                statusWarnings.Enabled = true;
                File.AppendAllText(Statics.fn_dlLog, "### DEBUG ###\r\n\r\n" + string.Join("\r\n", warnings.ToArray()) + "\r\n\r\n");
                // File.AppendAllText(Statics.fn_dllog, SlimDX.ObjectTable.ReportLeaks());
            }
            var di = new DirectoryInfo(Statics.fn_dl);
            long fileSize = 0;
            int filecount = di.GetFiles().Length;
            int cells = ((filecount - 2) / 2);
            int statics;
            foreach (FileInfo fi in di.GetFiles()) {
                fileSize += fi.Length;
            }
            di = new DirectoryInfo(Statics.fn_statics);
            if (di.Exists) {
                statics = di.GetFiles().Length;
                foreach (FileInfo fi in di.GetFiles()) {
                    fileSize += fi.Length;
                }
                filecount += statics;
            } else {
                statics = 2;
            }
            di = new DirectoryInfo(Statics.fn_stattex);
            if (di.Exists) {
                filecount += di.GetFiles().Length;
                foreach (FileInfo fi in di.GetFiles()) {
                    fileSize += fi.Length;
                }
            }
            string summary = strings["Complete"] + "\r\n"
                             + strings["TotalFiles"] + filecount + "\r\n"
                             + strings["TotalSize"] + (fileSize / (1024 * 1024)) + " MB";/* + "\r\n"
                + "Total processed cells: " + cells + "\r\n"
                + "Total unique statics: " + (statics - 2);*/
            summary += "\r\n\r\nDistant statics textures: " + dlSliced + " sliced, " + dlResampled + " resampled, " + dlMagenta + " magenta (non-DDS), " + dlMipFixed + " mip-fixed"
                     + "\r\n  of those, " + dlParamMaps + " PBR companion maps (_paramh)"
                     + "\r\nDistant textures stage: " + dlStaticsTexMs + " ms";
            summary += "\r\nBaked distant lights: " + dlLightsBaked + " (" + dlLightsMeshless + " meshless, " + dlLightsSkipped + " skipped negative/off-by-default)";
            summary += "\r\nLight fixtures: " + dlFixtures + " meshes, " + dlLightsAttached + " lights moved to AttachLight, " + dlLightsFixture + " with a gobo";
            if (dlProcGrass) {
                // This count must equal mgeBake64 --grass's blade total for the same plugin list;
                // if it does not, the two halves disagree about what grass is and the field will
                // not line up with the library.
                summary += "\r\nProcedural grass: " + dlGrassDiverted + " placements diverted to grass.bin, "
                         + dlGrassModels + " meshes kept in the library";
            }
            if (dlLtbdActive) {
                summary += "\r\nLetThereBeDarkness: " + dlLtbdModded + " light types adjusted (radius scale " + dlLtbdScale + "%)";
            }
            // Concise counts stay in the finish window; the (potentially long) per-texture lists go
            // only to the log, opened via the "View report" button, so the window stays readable.
            string detail = summary;
            if (dlMagenta > 0 && dlMagentaPaths != null) {
                detail += "\r\nNon-DDS (magenta) textures to optimize:";
                foreach (string mp in dlMagentaPaths) {
                    detail += "\r\n  " + mp;
                }
            }
            if (dlResampled > 0 && dlResampledPaths != null) {
                detail += "\r\nMissing/incomplete mips (resampled):";
                foreach (string rp in dlResampledPaths) {
                    detail += "\r\n  " + rp;
                }
            }
            if (dlMipFixed > 0 && dlMipFixedPaths != null) {
                detail += "\r\nSource mipmaps completed (originals backed up in " + StaticTexCreator.MipFixBackupDir + "):";
                foreach (string fp in dlMipFixedPaths) {
                    detail += "\r\n  " + fp;
                }
            }
            if (dlMipFixSkippedBsa > 0 && dlBsaSkippedPaths != null) {
                detail += "\r\nIncomplete mips in BSA (left untouched -- cannot fix packed vanilla assets):";
                foreach (string bp in dlBsaSkippedPaths) {
                    detail += "\r\n  " + bp;
                }
            }
            if (detail.Length != summary.Length) {
                summary += "\r\n\r\nClick 'View report' for the full per-texture list.";
            }
            if (SetupFlags["AutoRun"]) {
                setFinishDesc(5);
                lFinishDesc.Text += "________________________________________\r\n" + summary;
            } else {
                lFinishDesc.Text = summary;
            }
            try {
                File.AppendAllText(Statics.fn_dlLog, "########################################\r\n" + detail);
            } catch {
            }
            bFinish.Enabled = true;
            bStatReport.Enabled = true;
            if (closeWhenDone) {
                bFinish_Click(null, null);
            }
        }

        private struct ExportStaticsArgs {
            public string Filename;
            public float MinSize;
            public bool Activators;
            public bool Misc;
        }

        void workerExportStatics(object sender, System.ComponentModel.DoWorkEventArgs e) {
            var args = (ExportStaticsArgs)e.Argument;
            var interiorEnables = new Dictionary<string, bool>();
            var noScriptList = new Dictionary<string, string>();

            StaticsList.Clear();
            UsedStaticsList.Clear();
            StaticMap.Clear();

            foreach (string file in files) {
                lastFileProcessed = file;
                var br = new BinaryReader(File.OpenRead(file), Statics.ESPEncoding);
                ParseFileForStatics(br, null, args.Activators, args.Misc, null, noScriptList, null);
                br.BaseStream.Position = 0;
                ParseFileForInteriors(br, interiorEnables);
                br.Close();
            }
            unsafe {
                NativeMethods.BeginStaticCreation((IntPtr)DXMain.device.ComPointer, null);
            }
            var refsToRemove = new List<string>();
            foreach (var pair in StaticsList) {
                byte[] data;
                try {
                    data = BSA.GetNif(pair.Value.Model);
                } catch {
                    data = null;
                }
                if (data == null) {
                    refsToRemove.Add(pair.Key);
                } else {
                    try {
                        float size = NativeMethods.ProcessNif(data, data.Length, 1, 1, 1);
                        if (size < 0) {
                            refsToRemove.Add(pair.Key);
                        } else {
                            pair.Value.Size = size;
                        }
                    } catch (Exception) {
                        refsToRemove.Add(pair.Key);
                    }
                }
            }
            foreach (string s in refsToRemove) {
                StaticsList.Remove(s);
            }
            foreach (string file in files) {
                var br = new BinaryReader(File.OpenRead(file));
                try {
                    ParseFileForCellsExport(br, interiorEnables, noScriptList);
                } catch {
                }
                br.Close();
            }
            var sw = new StreamWriter(args.Filename, false);
            sw.WriteLine(": MGE distant statics list (for MGE 3.8.1 SVN rev.120 or later)\r\n"
            + "\r\n"
            + ": Syntax is <nif file name>=<keywords>\r\n"
            + ": Use 'ignore', 'auto', 'near', 'far' or 'very_far', to override the normal cutoff rules\r\n"
            + ": Use 'grass', 'grass_xxx' or 'tree' to force a mesh to render using the grass shader.  Meshes marked 'grass' and 'grass_xxx' will only render close by, and meshes marked with 'grass_xxx', where xxx is percentage of grass density, will be created with forced density, overriding global setting for this mesh during statics creation.  Note this will not keep Morrowind from drawing the mesh.  To do so, you will need to disable plugin using this grass or tree mesh in Morrowind Launcher.\r\n"
            + ": Use 'building' to cause a mesh to be treated as being twice as large as it really is for the purpose of classifying it as a near, far, or very far static, and determining whether it meets the minimum size criteria to be generated.\r\n"
            + ": Use 'no_script' to cause the disable script of objects using this mesh to be ignored\r\n"
            + ": Use 'use_old_reduction' to use the old mesh simplification algorithm\r\n"
            + ": Use 'reduction_xx' where xx is the desired percentage to override static simplification amount\r\n"
            + ": e.g. 'x\\ex_vivec_ps_01.nif=very_far reduction_50' will cause the mesh 'x\\ex_vivec_ps_01.nif' to always be visible and be reduced by 50%\r\n"
            + "\r\n"
            + ": Colon character (':') is treated as an inline comment. It can be used on any position of line and is delimited by the end of line\r\n"
            + ": Using old comment character '#' at the beginning of line is deprecated. Parser will try to process those lines, and eventually give warnings about deprecated use of comment\r\n"
            + ": All comments and blank lines will be completely ignored by MGE\r\n"
            + "\r\n"
            + ": If the same mesh is specified multiple times, the entry closest towards the end of this file will be used\r\n"
            + ": If a mesh is not specified at all, that static will obey the normal cutoff rules\r\n"
            + "\r\n"
            + ": Where multiple objects share the same mesh, individual objects can be enabled or disabled by adding the [names] section, followed by a list of edid's, one per line\r\n"
            + ":     <object edid>[=<keyword>]\r\n"
            + ": Use 'enable' to make distant static of this object rendered even if its mesh is set to be ignored or it has disable script attached\r\n"
            + ": You may use 'disable' keyword or leave only the object edid alone (without '=') in line to disable creation of its distant static\r\n"
            + "\r\n"
            + ": There is possibility of adding (or removing) distant statics to interiors through exception list\r\n"
            + ": To do it you need to add only cell name (for enabling) or cell name followed by keyword to [interiors] section\r\n"
            + ":     <cell name>[=<keyword>]\r\n"
            + ": Where keyword can be either 'enable' for enabling generation of distant statics for specified interior, or 'disable' for disabling generation of distant statics for previously enabled interior (also behaving like exterior)\r\n"
            + "\r\n"
            + ": Distant land can support dynamic visibility of distant objects by matching either a journal index, script id or persistent unique object edid\r\n"
            + ": Visibility is updated on cell change\r\n"
            + ": See the file mgexes/MGE XES Default Statics Classifiers for examples\r\n"
            + ": In the [dynamic_vis] section you can use these for dynamic visibility of scripted objects:\r\n"
            + ": All objects with the script id will have dynamic visibility. Ranges indicate when the object is visible. For ranges, the end value is not included in the range. Note that journal entries can have multiple end states >= 100.\r\n"
            + ":     <script id> = journal <journal id> start1(-end1)? [ start2(-end2)? .... start8(-end8)? ]\r\n"
            + ":     <script id> = global <global var> start1(-end1)? [ start2(-end2)? .... start8(-end8)? ]\r\n"
            + ": For dynamic visibility of unique objects with refs persist, the order is different. The unique persistent object goes first, and the dynamic visibility is read from its reference\r\n"
            + ": The right side optionally adds other objects that inherit that visibility.\r\n"
            + ":     <unique object edid> = unique_object [ 0 - 8 additional object edids ]\r\n"
            + "\r\n"
            + ": The '\\' (backslash) character is treated specially. A character directly following it will have no special meaning, and won't be converted by MGE distant statics list parser\r\n"
            + ": To use a ':' (colon) character as a part of object edid, and not a comment, you must precede it by '\\'. Then to use also a '\\' character in edid, you must precede it by another '\\' (this only applies to other than main sections)\r\n"
            + "\r\n"
            + ": NOTE: This file needs UTF-8 character encoding for non-ASCII characters that can be used in name of file or entity or interior\r\n"
            + ": If you don't see here '«»' something like '<<>>' then your text editor's current character encoding is not set to UTF-8\r\n");
            sw.Write(": This list was generated with 'min. static size' = ");
            sw.WriteLine(args.MinSize);
            sw.WriteLine();

            // Filter statics in use, merge duplicates and sort NIF paths
            var meshList = new SortedDictionary<string, Static>();
            foreach (var pair in StaticsList) {
                if (StaticMap.ContainsKey(pair.Key)) {
                    meshList[pair.Value.Model] = pair.Value;
                }
            }
            foreach (var pair in meshList) {
                sw.Write(pair.Key);
                if (pair.Key.StartsWith("grass\\")) {
                    sw.Write("=grass\t\t: size: ");
                } else if (pair.Key.StartsWith("trees\\")) {
                    sw.Write("=tree\t\t: size: ");
                } else if (pair.Key.StartsWith("x\\")) {
                    if (pair.Value.Size * 2.0f >= args.MinSize) {
                        sw.Write("=building\t\t: size: ");
                    } else {
                        sw.Write("=ignore\t\t: size: ");
                    }
                } else {
                    if (pair.Value.Size >= args.MinSize) {
                        if (pair.Key == "f\\active_blight_large.nif") {
                            sw.Write("=ignore\t\t: exception, size: ");
                        } else {
                            sw.Write("=auto\t\t: size: ");
                        }
                    } else {
                        sw.Write("=ignore\t\t: size: ");
                    }
                }
                sw.WriteLine(pair.Value.Size);
            }

            // Filter no-script statics in use, merge duplicates and sort NIF paths
            var noScriptLines = new SortedSet<string>();
            foreach (var pair in noScriptList) {
                if (StaticMap.ContainsKey(pair.Key)) {
                    noScriptLines.Add(pair.Value);
                }
            }
            foreach (var key in noScriptLines) {
                sw.WriteLine(":" + key + "=no_script\t\t: script contains disable, uncomment to ignore script");
            }

            sw.WriteLine("\r\n[names]\r\nchargen boat\r\nchargen_plank");

            sw.WriteLine("\r\n[interiors]");
            foreach (var interior in interiorEnables) {
                // Escape comment character
                sw.WriteLine(interior.Key.Replace(":", "\\:"));
            }

            sw.Close();
        }

        void workerFExportStatics(object sender, System.ComponentModel.RunWorkerCompletedEventArgs e) {
            if (e.Error != null) {
                DumpError(e.Error);
                MessageBox.Show(strings["ExportListError"] + "\n<" + lastFileProcessed + ">\n\n" + e.Error.ToString());
            }
            statusProgress.Value = 0;
            statusProgress.Style = ProgressBarStyle.Continuous;
            if (e.Result != null) {
                warnings = (List<string>)e.Result;
                saveWarnings("Export Statics");
                statusWarnings.Text = warnings.Count + " " + strings["WarningCount"];
                statusWarnings.Enabled = true;
            }
            statusText.Text = strings["ExportListStatus"];
            backgroundWorker.DoWork -= workerExportStatics;
            backgroundWorker.RunWorkerCompleted -= workerFExportStatics;
            bStatExportStatics.Enabled = true;
            bStatRun.Enabled = true;
            bStatSkip.Enabled = true;
        }

        /* Plugins tab properties */

        private static string datafiles;
        private List<string> pluginDirs;
        private MWPlugins pluginList;
        private string[] preselectedPlugins;
        private bool pluginListChanged = false;

        /* Plugins tab definitions */

        private class MWPlugin {

            public string Name;
            public string ShortName;
            public string FullName;
            public bool ESM;
            public DateTime LoadOrder;
            public CheckState Checked;
            public string Dir;

            public MWPlugin(FileInfo file) {
                ShortName = file.Name;
                Name = file.Name;
                FullName = file.FullName.ToLowerInvariant();
                ESM = file.Extension.ToLowerInvariant() == ".esm";
                LoadOrder = file.LastWriteTimeUtc;
                Checked = CheckState.Unchecked;
            }

            public MWPlugin(FileInfo file, string dir) {
                ShortName = file.Name;
                Name = file.Name + " > " + dir;
                FullName = file.FullName.ToLowerInvariant();
                Dir = dir;
                ESM = file.Extension.ToLowerInvariant() == ".esm";
                LoadOrder = file.LastWriteTimeUtc;
                Checked = CheckState.Unchecked;
            }

            public MWPlugin(FileInfo file, bool ESM) {
                ShortName = file.Name;
                Name = file.Name;
                FullName = file.FullName.ToLowerInvariant();
                this.ESM = ESM;
                LoadOrder = file.LastWriteTimeUtc;
                Checked = CheckState.Unchecked;
            }

            public MWPlugin(FileInfo file, string dir, bool ESM) {
                ShortName = file.Name;
                Name = file.Name + " > " + dir;
                FullName = file.FullName.ToLowerInvariant();
                Dir = dir;
                this.ESM = ESM;
                LoadOrder = file.LastWriteTimeUtc;
                Checked = CheckState.Unchecked;
            }

        }

        private class MWPlugins {

            public Dictionary<string, MWPlugin> Plugins;
            public List<string> Dirs;

            public MWPlugins(string main, List<string> dirs) {
                var dir = new DirectoryInfo(main);
                datafiles = dir.FullName.ToLowerInvariant();
                while (dirs.IndexOf(datafiles) != -1) {
                    dirs.Remove(datafiles);
                }

                Plugins = new Dictionary<string, MWPlugin>();
                Dirs = new List<string>(dirs);
                FileInfo[] files = dir.GetFiles("*.esm");
                foreach (FileInfo file in files) {
                    Plugins.Add(file.Name.ToLowerInvariant(), new MWPlugin(file, true));
                }
                files = dir.GetFiles("*.esp");
                foreach (FileInfo file in files) {
                    Plugins.Add(file.Name.ToLowerInvariant(), new MWPlugin(file, false));
                }
                var removeDirs = new List<string>();
                foreach (string dirName in Dirs) {
                    if (!addPluginsFromDir(dirName)) {
                        removeDirs.Add(dirName);
                    }
                }
                foreach (string dirName in removeDirs) {
                    dirs.Remove(dirName);
                }
            }

            public void SetDirs(List<string> dirs) {
                foreach (string dirName in Dirs) {
                    if (dirs.IndexOf(dirName) == -1) {
                        var entries = new List<string>();
                        foreach (KeyValuePair<string, MWPlugin> entry in Plugins) {
                            if (entry.Value.Dir != null && string.Equals(dirName, entry.Value.Dir, StringComparison.OrdinalIgnoreCase)) {
                                entries.Add(entry.Key);
                            }
                        }
                        foreach (string entry in entries) {
                            Plugins.Remove(entry);
                        }
                    }
                }
                var removeDirs = new List<string>();
                foreach (string dirName in dirs) {
                    if (Dirs.IndexOf(dirName) == -1) {
                        if (!addPluginsFromDir(dirName)) {
                            removeDirs.Add(dirName);
                        }
                    }
                }
                foreach (string dirName in removeDirs) {
                    dirs.Remove(dirName);
                }
                Dirs.Clear();
                Dirs.AddRange(dirs);
            }

            private bool addPluginsFromDir(string srcDir) {
                var dir = new DirectoryInfo(srcDir);
                string casefoldDir = srcDir.ToLowerInvariant();
                if (dir.Exists) {
                    FileInfo[] files = dir.GetFiles("*.esm");
                    foreach (FileInfo file in files) {
                        Plugins.Add(file.Name.ToLowerInvariant() + " > " + casefoldDir, new MWPlugin(file, srcDir, true));
                    }
                    files = dir.GetFiles("*.esp");
                    foreach (FileInfo file in files) {
                        Plugins.Add(file.Name.ToLowerInvariant() + " > " + casefoldDir, new MWPlugin(file, srcDir, false));
                    }
                    return true;
                }
                return false;
            }

            public KeyValuePair<string, MWPlugin>[] ByName {
                get {
                    var temp = new List<KeyValuePair<string, MWPlugin>>(Plugins);
                    temp.Sort(delegate(KeyValuePair<string, MWPlugin> firstPair, KeyValuePair<string, MWPlugin> nextPair) {
                        return string.Compare(firstPair.Value.ShortName, nextPair.Value.ShortName, StringComparison.CurrentCulture);
                    });
                    return temp.ToArray();
                }
            }

            public KeyValuePair<string, MWPlugin>[] ByType {
                get {
                    var temp = new List<KeyValuePair<string, MWPlugin>>(Plugins);
                    temp.Sort(delegate(KeyValuePair<string, MWPlugin> firstPair, KeyValuePair<string, MWPlugin> nextPair) {
                        if (firstPair.Value.ESM != nextPair.Value.ESM) {
                            return firstPair.Value.ESM ? -1 : 1;
                        }
                        if (firstPair.Value.Dir != nextPair.Value.Dir) {
                            return string.Compare(firstPair.Value.FullName, nextPair.Value.FullName, StringComparison.CurrentCulture);
                        }
                        return string.Compare(firstPair.Value.ShortName, nextPair.Value.ShortName, StringComparison.CurrentCulture);
                    });
                    return temp.ToArray();
                }
            }

            public KeyValuePair<string, MWPlugin>[] ByLoadOrder {
                get {
                    var temp = new List<KeyValuePair<string, MWPlugin>>(Plugins);
                    temp.Sort(delegate(KeyValuePair<string, MWPlugin> firstPair, KeyValuePair<string, MWPlugin> nextPair) {
                        if (firstPair.Value.ESM != nextPair.Value.ESM) {
                            return firstPair.Value.ESM ? -1 : 1;
                        }
                        return firstPair.Value.LoadOrder.CompareTo(nextPair.Value.LoadOrder);
                    });
                    return temp.ToArray();
                }
            }

            public string[] getSelected() {
                var s = new List<string>();
                foreach (KeyValuePair<string, MWPlugin> temp in Plugins) {
                    if (temp.Value.Checked == CheckState.Checked) {
                        s.Add(temp.Key);
                    }
                }
                return s.ToArray();
            }
        }

        /* Plugins tab handlers */

        private void bPlugsFromINI_Click(object sender, EventArgs e) {
            bPlugsClear_Click(sender, e);
            SelectPlugins(ActivePlugins().ToArray());
        }

        // The mods that are switched on in Morrowind, in small letters.
        private static List<string> ActivePlugins() {
            // morrowind.ini uses system codepage
            var sr = new StreamReader(Statics.fn_mwini, System.Text.Encoding.Default);

            bool InModList = false;
            var active = new List<string>();
            while (!sr.EndOfStream) {
                string s = sr.ReadLine().Trim().ToLower(Statics.Culture);
                if (s.Length == 0) {
                    continue;
                }
                if (!InModList) {
                    if (s == "[game files]") {
                        InModList = true;
                    }
                } else {
                    if (s[0] == '[' && s.EndsWith("]")) {
                        InModList = false;
                        continue;
                    }
                    if (s.StartsWith("gamefile")) {
                        int index = s.IndexOf(';');
                        if (index != -1) {
                            s = s.Remove(index, s.Length - index);
                        }
                        index = s.IndexOf('=');
                        if (index != -1) {
                            s = s.Remove(0, index + 1).Trim();
                            active.Add(s);
                        }
                    }
                }
            }
            sr.Close();
            return active;
        }

        // Everything at once, with the mods that are switched on and those the player ticked here besides (grass mods
        // are not switched on in the game).
        private void RunAutomatic() {
            var plugins = ActivePlugins();
            bool chosen = File.Exists(Statics.fn_inifile) && File.ReadAllText(Statics.fn_inifile).Contains("[" + iniDLWizardExtraPlugs + "]");
            if (chosen || !File.Exists(SettingsForm.fn_oldIni)) {
                plugins.AddRange(new INIFile(Statics.fn_inifile, iniPlugsTab, true).getSectList(iniDLWizardExtraPlugs));
            } else {
                // Nothing chosen in this program yet: the grass mods and others that were ticked in an older MGE XE.
                var old = new List<string>(new INIFile(SettingsForm.fn_oldIni, iniPlugsTab, true).getSectList(iniDLWizardPlugs));
                plugins.AddRange(old.FindAll(s => !plugins.Contains(s.ToLower(Statics.Culture))));
            }
            bPlugsClear_Click(null, null);
            SelectPlugins(plugins.ToArray());
            preselectedPlugins = new string[0];
            foreach (string step in new[] { "ChkLandTex", "ChkLandMesh", "ChkLandAuto", "ChkStatics", "AutoRun", "RunSetup" }) {
                SetupFlags[step] = true;
            }
            bPlugsRun_Click(null, null);
        }

        private void bPlugsRun_Click(object sender, EventArgs e) {
            // Check that at least one mod is selected
            if (clbPlugsModList.CheckedItems.Count == 0) {
                MessageBox.Show(strings["NoPluginsSelected"], Statics.strings["Error"]);
                return;
            }

            // Create list of files
            files = new string[clbPlugsModList.CheckedItems.Count];
            if (files.Length != preselectedPlugins.Length) {
                pluginListChanged = true;
            } else {
                var tmp1 = new List<string>(pluginList.getSelected());
                var tmp2 = new List<string>(preselectedPlugins);
                tmp1.Sort();
                tmp2.Sort();
                for (int i = 0; i < tmp1.Count; i++) {
                    if (!string.Equals(tmp1[i], tmp2[i], StringComparison.OrdinalIgnoreCase)) {
                        pluginListChanged = true;
                        break;
                    }
                }
            }

            KeyValuePair<string, MWPlugin>[] list = pluginList.ByLoadOrder;
            int j = 0;
            foreach (KeyValuePair<string, MWPlugin> item in list) {
                if (item.Value.Checked == CheckState.Checked) {
                    files[j++] = item.Value.FullName;
                }
            }

            startSetup();
        }

        private void clbPlugsModList_ItemCheck(object sender, System.Windows.Forms.ItemCheckEventArgs e) {
            string s = clbPlugsModList.Items[e.Index].ToString();
            pluginList.Plugins[s.ToLowerInvariant()].Checked = e.NewValue;
        }

        private void bPlugsClear_Click(object sender, EventArgs e) {
            if (clbPlugsModList.Items.Count > 0) {
                for (int i = 0; i < clbPlugsModList.Items.Count; i++) {
                    clbPlugsModList.SetItemChecked(i, false);
                }
            }
        }

        private void bPlugsAll_Click(object sender, EventArgs e) {
            if (clbPlugsModList.Items.Count > 0) {
                for (int i = 0; i < clbPlugsModList.Items.Count; i++) {
                    clbPlugsModList.SetItemChecked(i, true);
                }
            }
        }

        private void bPlugsDirs_Click(object sender, EventArgs e) {
            var dirsForm = new DirectoriesForm(datafiles, pluginDirs);
            dirsForm.FormClosed += new FormClosedEventHandler(dirsForm_FormClosed);
            dirsForm.ShowDialog();
        }

        private void dirsForm_FormClosed(object sender, EventArgs e) {
            pluginList.SetDirs(pluginDirs);
            pluginsSort(sender, e);
        }

        private bool DEBUG = false;

        private void pluginsSort(object sender, EventArgs e) {
            if (pluginList == null) {
                return;
            }
            KeyValuePair<string, MWPlugin>[] list;
            if (rbPlugsName.Checked) {
                list = pluginList.ByName;
            } else if (rbPlugsType.Checked) {
                list = pluginList.ByType;
            } else {
                list = pluginList.ByLoadOrder;
            }
            clbPlugsModList.Items.Clear();
            foreach (var item in list) {
                int index = clbPlugsModList.Items.Count;
                clbPlugsModList.Items.Add(item.Value.Name);
                clbPlugsModList.SetItemCheckState(index, item.Value.Checked);
            }
        }

        private void SelectPlugins(string[] plugins) {
            foreach (string s in plugins) {
                if (!pluginList.Plugins.ContainsKey(s.ToLowerInvariant())) {
                    continue;
                }
                int index = clbPlugsModList.Items.IndexOf(pluginList.Plugins[s.ToLowerInvariant()].Name);
                if (index != -1) {
                    clbPlugsModList.SetItemChecked(index, true);
                }
            }
        }

        private void startSetup() {
            ChangingPage = true;
            if (SetupFlags["AutoRun"]) {
                setFinishDesc(0);
                tabControl.SelectedTab = tabFinish;
            } else {
            }
            if (DEBUG) {
                allWarnings.Add("Loading plugin land data");
            }
            statusText.Text = strings["LoadLandData"];
            statusProgress.Maximum = clbPlugsModList.Items.Count;
            backgroundWorker.WorkerReportsProgress = true;
            backgroundWorker.DoWork += workerLoadPlugins;
            backgroundWorker.RunWorkerCompleted += workerFLoadPlugins;
            statusWarnings.Text = strings["NoWarnings"]; 
            statusWarnings.Enabled = false;
            backgroundWorker.RunWorkerAsync();
        }

        /* Land texture tab handlers */

        private void bTexSkip_Click(object sender, EventArgs e) {
            if (!Exists) {
                MessageBox.Show(strings["CantSkipLand"], Statics.strings["Error"]);
                return;
            }
            if (cmbMeshWorldDetail.SelectedIndex == -1) {
                cmbMeshWorldDetail_auto = true;
                cmbMeshWorldDetail.SelectedIndex = 2;
                cmbMeshWorldDetail.SelectedIndexChanged += new EventHandler(cmbMeshWorldDetail_SelectedIndexChanged);
                lMeshAutoInfo.Visible = true;
                if (DEBUG) {
                    allWarnings.Add("World mesh auto-set to " + cmbMeshWorldDetail.Text);
                }
            } else {
                lMeshAutoInfo.Visible = false;
            }
            LTEX.ReleaseCache();
            statusText.Text = strings["LandTextureSkip"];
            statusWarnings.Text = strings["NoWarnings"];
            statusWarnings.Enabled = false;
            if (SetupFlags["AutoRun"]) {
                setFinishDesc(2);
                if (SetupFlags["ChkLandMesh"]) {
                    bMeshRun_Click(null, null);
                } else {
                    bMeshSkip_Click(null, null);
                }
            } else {
                ChangingPage = true;
                bMeshRun.Enabled = true;
                bMeshSkip.Enabled = true;
            }
        }

        // T4: the world texture/mesh pages are bypassed (workerFLoadPlugins goes straight to
        // statics), so these two Run handlers can no longer be reached from the wizard. They stay as
        // methods only because the designer wires the buttons to them; if one is somehow clicked, do
        // the one sane thing and move on to statics rather than silently no-op.
        private void bTexRun_Click(object sender, EventArgs e) {
            bTexSkip_Click(sender, e);
        }

        /* Land mesh tab properties */

        private bool cmbMeshWorldDetail_auto = false;

        /* Land mesh tab handlers */

        private void cmbMeshWorldDetail_SelectedIndexChanged(object sender, EventArgs e) {
            cmbMeshWorldDetail_auto = false;
            cmbMeshWorldDetail.SelectedIndexChanged -= cmbMeshWorldDetail_SelectedIndexChanged;
        }

        private void bMeshRun_Click(object sender, EventArgs e) {
            bMeshSkip_Click(sender, e);
        }

        private void bMeshSkip_Click(object sender, EventArgs e) {
            if (!Exists) {
                MessageBox.Show(strings["CantSkipMesh"], Statics.strings["Error"]);
                return;
            }
            LTEX.ReleaseCache();
            statusText.Text = strings["LandMeshSkip"];
            if (SetupFlags["AutoRun"]) {
                setFinishDesc(3);
                if (SetupFlags["ChkStatics"]) {
                    bStatRun_Click(null, null);
                } else {
                    bStatSkip_Click(null, null);
                }
            } else {
                if (lbStatOverrideList.Items.Count == 0) {
                    lStatOverrideList.Visible = true;
                }
                ChangingPage = true;
                tabControl.SelectedTab = tabStat;
                statusWarnings.Text = strings["NoWarnings"];
                statusWarnings.Enabled = false;
                bStatExportStatics.Enabled = true;
                bStatRun.Enabled = true;
                bStatSkip.Enabled = true;
            }
        }

        private static void GenerateMesh(LAND land, string path) {
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            var bw = new BinaryWriter(File.Create(path));

            for (int x = 0; x < 65; x++) {
                for (int y = 0; y < 65; y++) {
                    bw.Write((float)(x * 128));
                    bw.Write((float)(y * 128));
                    bw.Write((float)(land.Heights[x, y] * 8));
                    bw.Write(land.Normals[x, y].X);
                    bw.Write(land.Normals[x, y].Y);
                    bw.Write(land.Normals[x, y].Z);
                    // Need to offset the border texcoords slightly to avoid lines between meshes
                    if (x == 0) {
                        bw.Write(0.005f);
                    } else if (x == 64) {
                        bw.Write(0.997f);
                    } else {
                        bw.Write((float)x / 64.0f);
                    }
                    if (y == 0) {
                        bw.Write(0.005f);
                    } else if (y == 64) {
                        bw.Write(0.997f);
                    } else {
                        bw.Write((float)y / 64.0f);
                    }
                }
            }
            bw.Close();
        }

        /* Statics tab properties */

        private readonly Dictionary<string, Static> StaticsList = new Dictionary<string, Static>();
        private readonly Dictionary<string, Dictionary<string, StaticReference>> UsedStaticsList = new Dictionary<string,Dictionary<string,StaticReference>>();
        private readonly Dictionary<string, uint> StaticMap = new Dictionary<string, uint>();
        private readonly Dictionary<string, LightDef> LightDefs = new Dictionary<string, LightDef>();
        private readonly Dictionary<string, Dictionary<string, LightReference>> UsedLightsList = new Dictionary<string, Dictionary<string, LightReference>>();
        private int lightsSkippedFlagged = 0;
        private readonly Dictionary<string, bool> DisableScripts = new Dictionary<string, bool>();

        /* Procedural grass (tasks/dl-gen-ownership.md).
           Object ids whose placements are NOT stored in usage.data because mgeBake64 --grass has
           already reduced them to a per-cell density field. Their MESHES still have to reach
           static_meshes, so the models they use are collected here and folded into UsedNifList --
           without that the library would lose every grass mesh and the host would have nothing to
           scatter. Populated only when the wizard's "Procedural grass" box is ticked; empty
           otherwise, so the old path is untouched byte for byte. */
        private readonly HashSet<string> GrassObjectIds = new HashSet<string>();
        private readonly HashSet<string> GrassModelsUsed = new HashSet<string>();
        private long grassRefsDiverted = 0;

        /* Statics tab definitions */

        public enum StaticType {
            Auto = 0,
            Near = 1,
            Far = 2,
            VeryFar = 3,
            Grass = 4,
            Tree = 5,
            Building = 6
        }

        private class StaticToRemove {

            public readonly string Worldspace;
            public readonly string Reference;

            public StaticToRemove(string worldspace, string reference) {
                Worldspace = worldspace;
                Reference = reference;
            }

        }

        private class Static {

            public readonly string Name;
            public readonly string Model;
            public float Size;
            public int VisIndex;

            public Static(string name, string model) {
                Name = name.ToLower(Statics.Culture);
                Model = model.ToLower(Statics.Culture);
                Size = 0;
                VisIndex = 0;
            }

        }

        private class StaticReference {

            public string Name;
            public float X, Y, Z;
            public float Yaw, Pitch, Roll;
            public float Scale;
            public uint StaticID;
            public int VisIndex;

            public void SetID(Static s, Dictionary<string, uint> staticMap) {
                string file = s.Model;

                if (staticMap.ContainsKey(file)) {
                    StaticID = staticMap[file];
                } else {
                    StaticID = (uint)staticMap.Count;
                    staticMap[file] = StaticID;
                }

                VisIndex = s.VisIndex;
            }

            public void Write(BinaryWriter bw) {
                bw.Write(StaticID);
                bw.Write((ushort)VisIndex);
                bw.Write(X);
                bw.Write(Y);
                bw.Write(Z);
                bw.Write(Yaw);
                bw.Write(Pitch);
                bw.Write(Roll);
                bw.Write(Scale);
            }

        }

        private class LightDef {
            public float Radius;
            public byte R, G, B;
            public int Flags;
            public bool HasMesh;
            public int VisIndex;
            public string Model;    // null when meshless; the fixture-gobo key
        }

        private class LightReference {
            public float X, Y, Z;
            public float Yaw, Pitch, Roll;
            public float Scale;
            public float Radius;
            public byte R, G, B;
            public bool HasMesh;
            public int VisIndex;
            public string Model;                        // null when meshless
            // v3 (fixture gobos), filled by BuildFixtureLibrary:
            public bool Attached;                       // position moved to the AttachLight node
            public ushort FixtureIndex = 0xFFFF;        // fixture_meshes record, 0xFFFF = none
            public short[] Quat = { 0, 0, 0, 32767 };   // model->world rotation, int16 snorm x,y,z,w

            public void Write(BinaryWriter bw) {
                bw.Write(X);
                bw.Write(Y);
                bw.Write(Z);
                bw.Write(Radius);
                bw.Write(R);
                bw.Write(G);
                bw.Write(B);
                bw.Write((byte)(HasMesh ? 1 : 0));
                bw.Write((ushort)VisIndex);
                bw.Write(FixtureIndex);
                bw.Write(Quat[0]);
                bw.Write(Quat[1]);
                bw.Write(Quat[2]);
                bw.Write(Quat[3]);
            }
        }

        // The host's DL-statics placement rotation, transcribed element for element from
        // forgerender.cpp buildStaticsScope: Scale * RotZ(-roll) * RotY(-pitch) * RotX(-yaw) *
        // Translate, D3DX row vectors. 3x3 row-major; world_row = model_row * M. Keep the two in
        // lockstep: a baked light and the mesh it hangs on must agree on which way the mesh faces.
        private static float[] RefRotationRowMajor(float yaw, float pitch, float roll) {
            double cz = Math.Cos(-roll),  sz = Math.Sin(-roll);
            double cy = Math.Cos(-pitch), sy = Math.Sin(-pitch);
            double cx = Math.Cos(-yaw),   sx = Math.Sin(-yaw);
            double[] rz = { cz, sz, 0, -sz, cz, 0, 0, 0, 1 };
            double[] ry = { cy, 0, -sy, 0, 1, 0, sy, 0, cy };
            double[] rx = { 1, 0, 0, 0, cx, sx, 0, -sx, cx };
            double[] m = Mul3(Mul3(rz, ry), rx);
            var f = new float[9];
            for (int i = 0; i < 9; ++i) { f[i] = (float)m[i]; }
            return f;
        }

        private static double[] Mul3(double[] a, double[] b) {
            var r = new double[9];
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
                }
            }
            return r;
        }

        // Unit quaternion (x,y,z,w) rotating a MODEL-space vector into world, world = q v q*, i.e.
        // the same rotation as world_row = model_row * M. Canonical w >= 0, stored int16 snorm.
        private static short[] RowMatrixToQuatSnorm(float[] M) {
            // Column-vector form C = M^T (C[r][c] = M[c*3+r]), then the standard trace branch.
            double c00 = M[0], c01 = M[3], c02 = M[6];
            double c10 = M[1], c11 = M[4], c12 = M[7];
            double c20 = M[2], c21 = M[5], c22 = M[8];
            double x, y, z, w, s;
            double tr = c00 + c11 + c22;
            if (tr > 0.0) {
                s = Math.Sqrt(tr + 1.0) * 2.0;
                w = 0.25 * s; x = (c21 - c12) / s; y = (c02 - c20) / s; z = (c10 - c01) / s;
            } else if (c00 > c11 && c00 > c22) {
                s = Math.Sqrt(1.0 + c00 - c11 - c22) * 2.0;
                w = (c21 - c12) / s; x = 0.25 * s; y = (c01 + c10) / s; z = (c02 + c20) / s;
            } else if (c11 > c22) {
                s = Math.Sqrt(1.0 + c11 - c00 - c22) * 2.0;
                w = (c02 - c20) / s; x = (c01 + c10) / s; y = 0.25 * s; z = (c12 + c21) / s;
            } else {
                s = Math.Sqrt(1.0 + c22 - c00 - c11) * 2.0;
                w = (c10 - c01) / s; x = (c02 + c20) / s; y = (c12 + c21) / s; z = 0.25 * s;
            }
            double n = Math.Sqrt(x * x + y * y + z * z + w * w);
            if (w < 0.0) { n = -n; }
            return new short[] { Snorm16(x / n), Snorm16(y / n), Snorm16(z / n), Snorm16(w / n) };
        }

        private static short Snorm16(double v) {
            return (short)Math.Round(Math.Max(-1.0, Math.Min(1.0, v)) * 32767.0);
        }

        // 32-bit FNV-1a over the lowercase object id -- the fixtures.data key for near lights (G3).
        private static uint FixtureIdHash(string id) {
            uint h = 2166136261u;
            foreach (byte b in Statics.ESPEncoding.GetBytes(id)) {
                h ^= b;
                h *= 16777619u;
            }
            return h;
        }

        // Fixture gobos (tasks/forge-light-gobo.md). For every LIGH model a baked light uses:
        //  1. read its AttachLight offset and move each light there, ref + R*(S*attach) with R from
        //     RefRotationRowMajor -- the near light sits at that node, not at the reference origin;
        //  2. export the model ONCE at full detail (MinSize 0, no simplify) into fixture_meshes, in the
        //     static_meshes format so the host reuses its loader; record N there = fixture index N;
        //  3. write fixtures.data: magic MGFX, int version 2, int fixtureCount, int idCount; per
        //     fixture float attach[3], float boundRadius, ushort len + model path bytes; then per LIGH
        //     object id: uint FNV-1a(lowercase id), ushort fixtureIndex, ushort 0.
        // Returns the number of fixtures exported.
        private int BuildFixtureLibrary(Dictionary<string, LightReference> lights, List<string> warnings) {
            var models = new List<string>();
            var seen = new HashSet<string>();
            foreach (var lp in lights) {
                string m = lp.Value.Model;
                if (m != null && seen.Add(m)) { models.Add(m); }
            }
            models.Sort(StringComparer.Ordinal);

            var attach = new Dictionary<string, float[]>();
            var fixtureIndex = new Dictionary<string, int>();
            var fixtureModels = new List<string>();
            var fixtureRadius = new List<float>();
            unsafe {
                NativeMethods.BeginStaticCreation((IntPtr)DXMain.device.ComPointer, Statics.fn_fixturemesh);
            }
            try {
                NativeMethods.SetHeroMode(0);
                NativeMethods.SetFixtureMode(1);   // alpha bits, no texture merge, nearest LOD
                foreach (string model in models) {
                    if (fixtureModels.Count >= 0xFFFF) { break; }
                    byte[] data;
                    try { data = BSA.GetNif(model); } catch { data = null; }
                    if (data == null) {
                        warnings.Add("Light fixture mesh not found: " + model);
                        continue;
                    }
                    var a = new float[3];
                    try {
                        if (NativeMethods.GetNifAttachLight(data, data.Length, a) != 0) { attach[model] = a; }
                    } catch (Exception ex) {
                        warnings.Add("AttachLight read failed on " + model + "\n    " + ex.Message);
                    }
                    float radius = -1.0f;
                    try {
                        radius = NativeMethods.ProcessNif(data, data.Length, 1.0f, 0.0f, (byte)StaticType.Auto);
                    } catch (Exception ex) {
                        warnings.Add("Light fixture export failed on " + model + "\n    " + ex.Message);
                    }
                    if (radius >= 0.0f) {
                        fixtureIndex[model] = fixtureModels.Count;
                        fixtureModels.Add(model);
                        fixtureRadius.Add(radius);
                    }
                }
            } finally {
                NativeMethods.SetFixtureMode(0);
                NativeMethods.EndStaticCreation();
            }

            foreach (var lp in lights) {
                LightReference lr = lp.Value;
                float[] M = RefRotationRowMajor(lr.Yaw, lr.Pitch, lr.Roll);
                float[] a;
                if (lr.Model != null && attach.TryGetValue(lr.Model, out a)) {
                    float sc = lr.Scale > 0.0f ? lr.Scale : 1.0f;
                    float ax = a[0] * sc, ay = a[1] * sc, az = a[2] * sc;
                    lr.X += ax * M[0] + ay * M[3] + az * M[6];
                    lr.Y += ax * M[1] + ay * M[4] + az * M[7];
                    lr.Z += ax * M[2] + ay * M[5] + az * M[8];
                    lr.Attached = true;
                }
                int fi;
                lr.FixtureIndex = (lr.Model != null && fixtureIndex.TryGetValue(lr.Model, out fi)) ? (ushort)fi : (ushort)0xFFFF;
                lr.Quat = RowMatrixToQuatSnorm(M);
            }

            // Every LIGH definition whose model made it in, not only the ones placed in the exterior:
            // a near light indoors or a carried lantern is keyed the same way.
            var ids = new List<KeyValuePair<uint, int>>();
            foreach (var kv in LightDefs) {
                int fi;
                if (kv.Value.Model != null && fixtureIndex.TryGetValue(kv.Value.Model, out fi)) {
                    ids.Add(new KeyValuePair<uint, int>(FixtureIdHash(kv.Key), fi));
                }
            }
            using (var fw = new BinaryWriter(File.Create(Statics.fn_fixturedata), Statics.ESPEncoding)) {
                fw.Write(new byte[] { (byte)'M', (byte)'G', (byte)'F', (byte)'X' });
                fw.Write((int)2);   // v2: fixture_meshes carries flags[1] alpha bits 5-7 (SetFixtureMode)
                fw.Write(fixtureModels.Count);
                fw.Write(ids.Count);
                for (int i = 0; i < fixtureModels.Count; ++i) {
                    float[] a;
                    if (!attach.TryGetValue(fixtureModels[i], out a)) { a = new float[3]; }
                    fw.Write(a[0]); fw.Write(a[1]); fw.Write(a[2]);
                    fw.Write(fixtureRadius[i]);
                    byte[] nm = Statics.ESPEncoding.GetBytes(fixtureModels[i]);
                    fw.Write((ushort)nm.Length);
                    fw.Write(nm);
                }
                foreach (var id in ids) {
                    fw.Write(id.Key);
                    fw.Write((ushort)id.Value);
                    fw.Write((ushort)0);
                }
            }
            return fixtureModels.Count;
        }

        // --- LetThereBeDarkness (RFD) light-mod bake ---------------------------------------------
        // The mod's editLights() rewrites every base LIGH record at runtime (by name): an optional
        // per-name radius+colour override (overrideLightTLaD / overrideLightTST), then a global
        // radius *= scaleLightRadius% for radius <= scaleCutoff. That is exactly the near-light state
        // the Forge distant path must match, and it is pure data (MWSE config JSON + overrides.lua),
        // so the DL baker reproduces it offline. Absent files => raw LHDT radii (mod not installed).
        private class LtbdLightMod {
            public bool  HasColor, HasRadius;
            public byte  R, G, B;
            public float Radius;
        }
        private readonly Dictionary<string, LtbdLightMod> ltbdTLaD = new Dictionary<string, LtbdLightMod>();
        private readonly Dictionary<string, LtbdLightMod> ltbdTST  = new Dictionary<string, LtbdLightMod>();
        private float ltbdScale = 100.0f, ltbdCutoff = 1024.0f;
        private bool  ltbdLightOverride = false, ltbdTorchOverride = false, ltbdActive = false;
        private int   ltbdTransformed = 0;

        private static float LtbdJsonNumber(string j, string key, float dflt) {
            var m = System.Text.RegularExpressions.Regex.Match(j, "\"" + key + "\"\\s*:\\s*(-?[0-9.]+)");
            return m.Success ? float.Parse(m.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture) : dflt;
        }
        private static bool LtbdJsonBool(string j, string key, bool dflt) {
            var m = System.Text.RegularExpressions.Regex.Match(j, "\"" + key + "\"\\s*:\\s*(true|false)");
            return m.Success ? (m.Groups[1].Value == "true") : dflt;
        }

        // Extract the brace block of a named Lua table, then parse its ["name"] = { radius=, color= }
        // entries. Entries have no nested braces (colour uses tes3vector3.new(...) parens), so a flat
        // [^}] body match is exact.
        private static void LtbdParseTable(string lua, string tableName,
                                           Dictionary<string, LtbdLightMod> dict, bool withColor) {
            int start = lua.IndexOf(tableName);
            if (start < 0) { return; }
            int open = lua.IndexOf('{', start);
            if (open < 0) { return; }
            int depth = 0, end = -1;
            for (int i = open; i < lua.Length; i++) {
                char c = lua[i];
                if (c == '{') { depth++; }
                else if (c == '}') { depth--; if (depth == 0) { end = i; break; } }
            }
            if (end < 0) { return; }
            string block = lua.Substring(open + 1, end - open - 1);

            var entry = new System.Text.RegularExpressions.Regex(
                "\\[\"([^\"]+)\"\\]\\s*=\\s*\\{([^}]*)\\}");
            foreach (System.Text.RegularExpressions.Match m in entry.Matches(block)) {
                string name = m.Groups[1].Value.ToLowerInvariant();
                string body = m.Groups[2].Value;
                var lm = new LtbdLightMod();
                var rm = System.Text.RegularExpressions.Regex.Match(body, "radius\\s*=\\s*(-?[0-9.]+)");
                if (rm.Success) {
                    lm.Radius = float.Parse(rm.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture);
                    lm.HasRadius = true;
                }
                if (withColor) {
                    var cm = System.Text.RegularExpressions.Regex.Match(body,
                        "tes3vector3\\.new\\(\\s*([0-9]+)\\s*,\\s*([0-9]+)\\s*,\\s*([0-9]+)\\s*\\)");
                    if (cm.Success) {
                        lm.HasColor = true;
                        lm.R = (byte)Math.Min(255, int.Parse(cm.Groups[1].Value));
                        lm.G = (byte)Math.Min(255, int.Parse(cm.Groups[2].Value));
                        lm.B = (byte)Math.Min(255, int.Parse(cm.Groups[3].Value));
                    }
                }
                dict[name] = lm;
            }
        }

        private void LoadLtbdMods(List<string> warnings) {
            ltbdTLaD.Clear(); ltbdTST.Clear();
            ltbdScale = 100.0f; ltbdCutoff = 1024.0f;
            ltbdLightOverride = ltbdTorchOverride = ltbdActive = false;

            string cfg = Path.Combine(Statics.fn_dataFiles, @"MWSE\config\Let There Be Darkness.json");
            string ovr = Path.Combine(Statics.fn_dataFiles, @"MWSE\mods\RFD\LetThereBeDarkness\overrides.lua");
            if (!File.Exists(cfg) || !File.Exists(ovr)) { return; }   // mod not installed -> raw radii

            try {
                string j = File.ReadAllText(cfg);
                ltbdScale         = LtbdJsonNumber(j, "scaleLightRadius", 100.0f);
                ltbdCutoff        = LtbdJsonNumber(j, "scaleCutoff", 1024.0f);
                ltbdLightOverride = LtbdJsonBool(j, "lightOverride", false);
                ltbdTorchOverride = LtbdJsonBool(j, "torchOverride", false);

                string lua = File.ReadAllText(ovr);
                if (ltbdLightOverride) { LtbdParseTable(lua, "overrideLightTLaD", ltbdTLaD, true); }
                if (ltbdTorchOverride) { LtbdParseTable(lua, "overrideLightTST", ltbdTST, false); }
                ltbdActive = true;
            } catch (Exception ex) {
                warnings.Add("Let There Be Darkness light-mod read failed: " + ex.Message);
                ltbdActive = false;
            }
        }

        // Transform every collected LIGH def in place (TLaD colour+radius, then TST radius, then the
        // global scale), mirroring the mod's editLights() order exactly. Runs before placements are
        // built, so LightReference copies the modded values.
        private void ApplyLtbdMods(List<string> warnings) {
            LoadLtbdMods(warnings);
            ltbdTransformed = 0;
            if (!ltbdActive) { return; }

            foreach (var kv in LightDefs) {
                LightDef ld = kv.Value;
                bool changed = false;
                LtbdLightMod m;
                if (ltbdLightOverride && ltbdTLaD.TryGetValue(kv.Key, out m)) {
                    if (m.HasColor)  { ld.R = m.R; ld.G = m.G; ld.B = m.B; }
                    if (m.HasRadius) { ld.Radius = m.Radius; }
                    changed = true;
                }
                if (ltbdTorchOverride && ltbdTST.TryGetValue(kv.Key, out m)) {
                    if (m.HasRadius) { ld.Radius = m.Radius; }
                    changed = true;
                }
                if (ltbdScale != 100.0f && ld.Radius <= ltbdCutoff) {
                    ld.Radius = ld.Radius * ltbdScale * 0.01f;
                    changed = true;
                }
                if (changed) { ltbdTransformed++; }
            }
        }

        private class StaticOverride {

            public bool Ignore;
            public StaticType Type;
            public float? Simplify;
            public float Density;
            public bool NoScript;
            public bool NamesNoIgnore;

            public StaticOverride(string value) {
                Ignore = false;
                Type = StaticType.Auto;
                Simplify = null;
                Density = -1;
                NoScript = false;
                NamesNoIgnore = false;

                string[] keys = value.ToLowerInvariant().Split(new char[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);

                foreach (string s in keys) {
                    if (s == "ignore") {
                        Ignore = true;
                    } else if (s == "near") {
                        Type = StaticType.Near;
                    } else if (s == "auto") {
                        Type = StaticType.Auto;
                    } else if (s == "far") {
                        Type = StaticType.Far;
                    } else if (s == "very_far") {
                        Type = StaticType.VeryFar;
                    } else if (s.StartsWith("grass")) {
                        float percent;
                        Type = StaticType.Grass;
                        if (s.Length > 6 && float.TryParse(s.Remove(0, 6), out percent) && percent >= 0) {
                            if (percent > 100) {
                                Density = 1.0f;
                            } else {
                                Density = percent / 100.0f;
                            }
                        }
                    } else if (s == "tree") {
                        Type = StaticType.Tree;
                    } else if (s == "building") {
                        Type = StaticType.Building;
                    } else if (s == "no_script") {
                        NoScript = true;
                    } else if (s.StartsWith("reduction_")) {
                        float percent;
                        if (float.TryParse(s.Remove(0, 10), out percent) && percent >= 0 && percent <= 100) {
                            Simplify = percent / 100.0f;
                        }
                    }
                }
            }

            public StaticOverride(StaticOverride value, bool enabledInNames) {
                Ignore = value.Ignore;
                Type = value.Type;
                Simplify = value.Simplify;
                Density = value.Density;
                NoScript = value.NoScript;
                NamesNoIgnore = enabledInNames;
            }

        }

        private class DynamicVisGroup {
            
            public int Index;
            public bool Valid;
            public readonly string JournalId, GlobalId, UniqueObjId;
            public readonly List<Tuple<int, int>> EnabledRanges;
            public readonly List<string> LinkedObjIds;

            public DynamicVisGroup(string key, string value) {
                Index = -1;
                Valid = false;
                JournalId = null;
                GlobalId = null;
                UniqueObjId = null;
                EnabledRanges = new List<Tuple<int, int>>();
                LinkedObjIds = new List<string>();

                string[] tokens = value.ToLowerInvariant().Split(new char[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);

                if (tokens[0] == "journal" && tokens.Length >= 2) {
                    JournalId = tokens[1];
                }
                else if (tokens[0] == "global" && tokens.Length >= 2) {
                    GlobalId = tokens[1];
                }
                else if (tokens[0] == "unique_object") {
                    UniqueObjId = key;
                }
                else {
                    return;
                }

                if (JournalId != null || GlobalId != null) {
                    // Parse up to 8 range parameters of the format (int | int-int)
                    for (int i = 2; i < tokens.Length; ++i) {
                        string s = tokens[i];
                        int index = s.IndexOf('-');
                        int start = 0, end = 0;
                        bool ok;
    
                        if (index != -1) {
                            ok = Int32.TryParse(s.Substring(0, index), out start);
                            ok = ok && Int32.TryParse(s.Substring(index+1), out end);
                        }
                        else {
                            ok = Int32.TryParse(s, out start);
                            end = start + 1;
                        }
                        if (ok && EnabledRanges.Count < 8) {
                            EnabledRanges.Add(new Tuple<int,int>(start, end));
                        }
                    }
                    Valid = true;
                }
                else if (UniqueObjId != null) {
                    // Enabled objects have state 1
                    EnabledRanges.Add(new Tuple<int, int>(1, 2));

                    // Take list of object names, replace "unique_object" with vis source object name
                    LinkedObjIds = new List<string>(tokens);
                    LinkedObjIds[0] = key;
                    Valid = true;
                }
            }
            
            public override bool Equals(object obj) {
                DynamicVisGroup other = obj as DynamicVisGroup;
                if (other == null) { return false; }
                
                return JournalId == other.JournalId
                    && GlobalId == other.GlobalId
                    && UniqueObjId == other.UniqueObjId
                    && System.Linq.Enumerable.SequenceEqual(EnabledRanges, other.EnabledRanges)
                    && System.Linq.Enumerable.SequenceEqual(LinkedObjIds, other.LinkedObjIds);
            }
            
            public override int GetHashCode() {
                return 17*JournalId.GetHashCode() + 53*GlobalId.GetHashCode() + 109*UniqueObjId.GetHashCode();
            }

            private enum DataSource {
                Journal = 1,
                Global = 2,
                UniqueObject = 3
            }

            public void Write(BinaryWriter bw) {
                if (JournalId != null) {
                    bw.Write((byte)DataSource.Journal);
                    bw.Write(JournalId.PadRight(64, '\0').ToCharArray());
                }
                else if (GlobalId != null) {
                    bw.Write((byte)DataSource.Global);
                    bw.Write(GlobalId.PadRight(64, '\0').ToCharArray());
                }
                else if (UniqueObjId != null) {
                    bw.Write((byte)DataSource.UniqueObject);
                    bw.Write(UniqueObjId.PadRight(64, '\0').ToCharArray());
                }
                else {
                    throw new InvalidOperationException("Invalid DynamicVisGroup state");
                }

                bw.Write((byte)EnabledRanges.Count);
                foreach (var range in EnabledRanges) {
                    bw.Write(range.Item1);
                    bw.Write(range.Item2);
                }
                for (int filler = 8 - EnabledRanges.Count; filler > 0; filler--) {
                    bw.Write((Int64)0);
                }
            }
        }
        
        class DynamicVisDataSet {
            public List<DynamicVisGroup> visGroups;
            public Dictionary<string, DynamicVisGroup> scripts;
            public Dictionary<string, DynamicVisGroup> uniqueObjects;
            
            public DynamicVisDataSet() {
                visGroups = new List<DynamicVisGroup>();
                scripts = new Dictionary<string, DynamicVisGroup>();
                uniqueObjects = new Dictionary<string, DynamicVisGroup>();
            }
            
            public DynamicVisGroup AddMerge(DynamicVisGroup visGroup) {
                // Return existing vis group if there is a match, else add it to the collection.
                foreach (var v in visGroups) {
                    if (v.Equals(visGroup)) {
                        return v;
                    }
                }
                visGroups.Add(visGroup);
                return visGroup;
            }
            
            public void Assign(string key, DynamicVisGroup visGroup) {
                if (visGroup.JournalId != null || visGroup.GlobalId != null) {
                   scripts[key] = visGroup;
                }
                else if (visGroup.UniqueObjId != null) {
                    foreach (var o in visGroup.LinkedObjIds) {
                        uniqueObjects[o] = visGroup;
                    }
                }
            }
        }

        /* Statics tab handlers */

        private void bStatExportStatics_Click(object sender, EventArgs e) {
            if (saveStaticListDialog.ShowDialog() != DialogResult.OK) {
                return;
            }
            bStatExportStatics.Enabled = false;
            bStatSkip.Enabled = false;
            bStatRun.Enabled = false;

            var args = new ExportStaticsArgs();
            args.Filename = saveStaticListDialog.FileName;
            args.Activators = cbStatActivators.Checked;
            args.Misc = cbStatIncludeMisc.Checked;
            args.MinSize = (ushort)udStatMinSize.Value;

            statusText.Text = "Exporting list of statics";
            statusProgress.Style = ProgressBarStyle.Marquee;
            backgroundWorker.WorkerReportsProgress = false;
            backgroundWorker.DoWork += workerExportStatics;
            backgroundWorker.RunWorkerCompleted += workerFExportStatics;
            backgroundWorker.RunWorkerAsync(args);
        }

        private void bStatSkip_Click(object sender, EventArgs e) {
            if (!SetupFlags["AutoRun"]) {
                if (!StaticsExist && MessageBox.Show(strings["ConfirmSkipStatics"], Statics.strings["Warning"], MessageBoxButtons.YesNo) != DialogResult.Yes) {
                    return;
                }
                ChangingPage = true;
                tabControl.SelectedTab = tabFinish;
            }
            statusText.Text = strings["StaticsSkip"];
            statusWarnings.Text = strings["NoWarnings"];
            statusWarnings.Enabled = false;
            workerFCreateStatics(null, null);
        }

        private void bStatRun_Click(object sender, EventArgs e) {
            if (StaticsExist) {
                // !! Everything in this folder is ours EXCEPT grass.bin, which mgeBake64 --grass
                // writes. A recursive delete took it with it, and the failure was silent: the bake
                // succeeds, the host logs "grass.bin missing", and the world simply has no grass.
                string keep = Path.GetFullPath(Statics.fn_grassbin);
                foreach (string f in Directory.GetFiles(Statics.fn_statics)) {
                    if (String.Equals(Path.GetFullPath(f), keep, StringComparison.OrdinalIgnoreCase)) {
                        continue;
                    }
                    File.Delete(f);
                }
                foreach (string d in Directory.GetDirectories(Statics.fn_statics)) {
                    Directory.Delete(d, true);
                }
            }
            ushort temp = (ushort)udStatMinSize.Value;
            var csa = new CreateStaticsArgs();
            csa.MinSize = temp;
            csa.MipSkip = cmbStatSkipMipLevels.SelectedIndex;
            csa.Activators = cbStatActivators.Checked;
            csa.Misc = cbStatIncludeMisc.Checked;
            csa.UseOverrideList = cbStatOverrideList.Checked;
            csa.FixMips = cbStatFixMips.Checked;
            csa.ProcGrass = cbStatProcGrass.Checked;
            csa.OverrideFiles = new List<string>();
            csa.OverrideFiles.Add(Statics.fn_dlDefaultOverride);
            foreach (OverrideListItem item in lbStatOverrideList.Items) {
                csa.OverrideFiles.Add(item.FileName);
            }
            if (!SetupFlags["AutoRun"]) {
                ChangingPage = true;
                tabControl.SelectedTab = tabFinish;
            }
            if (DEBUG) {
                allWarnings.Add("Parsing plugins for possible statics");
            }
            statusText.Text = strings["StaticsGenerate1"];
            statusProgress.Style = ProgressBarStyle.Continuous;
            statusProgress.Maximum = 6;
            backgroundWorker.WorkerReportsProgress = true;
            backgroundWorker.DoWork += workerCreateStatics;
            backgroundWorker.RunWorkerCompleted += workerFCreateStatics;
            statusWarnings.Text = strings["NoWarnings"];
            statusWarnings.Enabled = false;
            backgroundWorker.RunWorkerAsync(csa);
        }

        private void bStatOverrideList_Click(object sender, EventArgs e) {
            (new OverrideListForm(lbStatOverrideList, lStatOverrideList)).ShowDialog();
        }

        /* Statics tab methods */

        private void ParseFileForDisableScripts(BinaryReader br) {
            var rr = new RecordReader(br);
            while (rr.NextRecord()) {
                if (rr.Tag == "SCPT") {
                    string text = null;
                    string name = null;
                    while (rr.NextSubrecord()) {
                        switch (rr.SubTag) {
                            case "SCHD":
                                name = rr.ReadCString().ToLower(Statics.Culture);
                                break;
                            case "SCTX":
                                text = new string(br.ReadChars((int)rr.SubrecordSize)).ToLower(Statics.Culture);
                                break;
                        }
                    }
                    if (name != null && text != null) {
                        if (text.Contains("disable")) {
                            DisableScripts[name] = true;
                        }
                    }
                }
            }
        }

        private void ParseFileForStatics(BinaryReader br, Dictionary<string, StaticOverride> overrideList, bool includeActivators, bool includeMisc, Dictionary<string, bool> namedObjectDisables, Dictionary<string, string> noScriptList, DynamicVisDataSet dynamicVisDataSet) {
            int DEBUG_statics = 0;
            int DEBUG_ignored = 0;

            // Look for any scripts that might be disabling activators
            if (includeActivators) {
                ParseFileForDisableScripts(br);
                // Reset file position
                br.BaseStream.Position = 0;
            }

            var rr = new RecordReader(br);
            while (rr.NextRecord()) {
                bool staticTag = rr.Tag == "STAT" || rr.Tag == "GCVR"; // GCVR extension in OpenCS
                bool activatorTag = rr.Tag == "ACTI";
                bool miscTag = rr.Tag == "DOOR" || rr.Tag == "CONT" || rr.Tag == "LIGH";
                
                if (staticTag || activatorTag || miscTag) {
                    string name = null;
                    string model = null;
                    string script = null;
                    int lightRadius = 0, lightFlags = 0;
                    byte lightR = 0, lightG = 0, lightB = 0;
                    bool hasLHDT = false;

                    while (rr.NextSubrecord()) {
                        switch (rr.SubTag) {
                            case "NAME":
                                name = rr.ReadCString().ToLower(Statics.Culture);
                                break;
                            case "MODL":
                                model = rr.ReadCString().ToLower(Statics.Culture);
                                break;
                            case "SCRI":
                                script = rr.ReadCString().ToLowerInvariant();
                                break;
                            case "LHDT":
                                br.ReadSingle();            // Weight
                                br.ReadInt32();             // Value
                                br.ReadInt32();             // Time
                                lightRadius = br.ReadInt32();
                                lightR = br.ReadByte();
                                lightG = br.ReadByte();
                                lightB = br.ReadByte();
                                br.ReadByte();              // color padding
                                lightFlags = br.ReadInt32();
                                hasLHDT = true;
                                break;
                        }
                    }

                    // Collect LIGH definitions (incl. meshless) for the Forge deferred distant
                    // lightmap. Skip Negative (0x0004) + OffByDefault (0x0020) -- never baked.
                    if (rr.Tag == "LIGH" && name != null && hasLHDT) {
                        if ((lightFlags & 0x0004) == 0 && (lightFlags & 0x0020) == 0) {
                            LightDef ld = new LightDef();
                            ld.Radius = lightRadius;
                            ld.R = lightR; ld.G = lightG; ld.B = lightB;
                            ld.Flags = lightFlags;
                            ld.HasMesh = (model != null && model.Trim() != string.Empty);
                            ld.Model = ld.HasMesh ? model : null;
                            // Dynamic vis, matched on script or object ID -- the same two lookups
                            // the statics block runs just below. Repeated here (not shared) because
                            // that block requires a model, so a MESHLESS light never reaches it,
                            // and because a lantern belonging to an unbuilt stronghold must go dark
                            // with the building instead of hanging in the air lighting bare ground.
                            if (dynamicVisDataSet != null) {
                                DynamicVisGroup lightDvg = null;
                                if (script != null) {
                                    dynamicVisDataSet.scripts.TryGetValue(script, out lightDvg);
                                }
                                if (lightDvg == null) {
                                    dynamicVisDataSet.uniqueObjects.TryGetValue(name, out lightDvg);
                                }
                                ld.VisIndex = (lightDvg != null) ? lightDvg.Index : 0;
                            }
                            // A script that can disable the light, and no vis group that says when: left out, by the
                            // rule (and with the exceptions) of the statics below. Else it shines from afar over a
                            // place where the game has it switched off (Bloodmoon's burning lake, 2026-12-28).
                            bool scriptHides = ld.VisIndex == 0 && script != null && DisableScripts.ContainsKey(script)
                                && !(ld.HasMesh && overrideList != null && overrideList.ContainsKey(model) && overrideList[model].NoScript)
                                && !(namedObjectDisables != null && namedObjectDisables.ContainsKey(name) && !namedObjectDisables[name]);
                            if (scriptHides) {
                                LightDefs.Remove(name);     // (an earlier plugin's definition may have had no such script)
                                lightsSkippedFlagged++;
                            } else {
                                LightDefs[name] = ld;
                            }
                        } else {
                            lightsSkippedFlagged++;
                        }
                    }

                    if (name != null && model != null && model.Trim() != string.Empty) {
                        // Dynamic vis, match on script or object ID
                        if (dynamicVisDataSet != null) {
                            DynamicVisGroup dvg = null;

                            if (script != null) {
                                dynamicVisDataSet.scripts.TryGetValue(script, out dvg);
                            }
                            if (dvg == null) {
                                dynamicVisDataSet.uniqueObjects.TryGetValue(name, out dvg);
                            }

                            if (dvg != null) {
                                // Set object with vis group
                                var s = new Static(name, model);
                                s.VisIndex = dvg.Index;
                                StaticsList[name] = s;
    
                                DEBUG_statics++;
                                continue;
                            }
                        }

                        // no_script override
                        if (script != null && overrideList != null && overrideList.ContainsKey(model) && overrideList[model].NoScript) {
                            script = null;
                        }

                        // Named exceptions
                        if (namedObjectDisables != null && namedObjectDisables.ContainsKey(name)) {
                            if (!namedObjectDisables[name]) {
                                // Object set to enabled, bypassing nif ignore and disable script
                                StaticsList[name] = new Static(name, model);

                                // Flag that the nif is used despite the ignore flag
                                if (overrideList != null && overrideList.ContainsKey(model) && overrideList[model].Ignore) {
                                    overrideList[model] = new StaticOverride(overrideList[model], true);
                                }
                                DEBUG_statics++;
                                continue;
                            }
                            DEBUG_ignored++;
                            continue;
                        }

                        bool ignore;
                        if (overrideList != null && overrideList.ContainsKey(model)) {
                            ignore = overrideList[model].Ignore;
                        } else {
                            ignore = (miscTag && !includeMisc) || (activatorTag && !includeActivators);
                        }

                        if (!ignore && script != null && DisableScripts != null && DisableScripts.ContainsKey(script) && DisableScripts[script]) {
                            // no_script detection for static list exporter
                            if (noScriptList != null) {
                                noScriptList[name] = model;
                            }
                            ignore = true;
                        }

                        if (!ignore) {
                            StaticsList[name] = new Static(name, model);
                            DEBUG_statics++;
                        }
                        else {
                            DEBUG_ignored++;
                        }
                    }
                }
            }
            if (DEBUG) {
                allWarnings.Add("Static definitions: " + DEBUG_statics + "; Ignored definitions: " + DEBUG_ignored);
            }
        }

        // Emit a baked distant-light placement when a cell reference points at a collected LIGH.
        // Mirrors the statics reference path: honours DELE deletes and the .ovr [names] disable
        // list (the interim ghost-light removal), keyed the same way so both stay in sync.
        private void AddLightReference(StaticReference sr, bool referenceDeleted, bool isInterior,
                                       string cellName, int cellX, int cellY, List<string> masters,
                                       int mastID, uint refID, Dictionary<string, bool> namedObjectDisables) {
            LightDef ld;
            if (!LightDefs.TryGetValue(sr.Name, out ld)) {
                return;
            }
            if (namedObjectDisables.ContainsKey(sr.Name) && namedObjectDisables[sr.Name]) {
                return;
            }
            string worldspace = isInterior ? cellName : "";
            string refKey = masters[mastID] + "\u0001" + (isInterior ? "" : cellX + "\u0002" + cellY + "\u0001") + refID;
            if (referenceDeleted) {
                if (UsedLightsList.ContainsKey(worldspace) && UsedLightsList[worldspace].ContainsKey(refKey)) {
                    UsedLightsList[worldspace].Remove(refKey);
                }
                return;
            }
            if (!UsedLightsList.ContainsKey(worldspace)) {
                UsedLightsList.Add(worldspace, new Dictionary<string, LightReference>());
            }
            LightReference lr = new LightReference();
            lr.X = sr.X; lr.Y = sr.Y; lr.Z = sr.Z;
            lr.Yaw = sr.Yaw; lr.Pitch = sr.Pitch; lr.Roll = sr.Roll;
            lr.Scale = sr.Scale;
            lr.Model = ld.Model;
            lr.Radius = ld.Radius;
            lr.R = ld.R; lr.G = ld.G; lr.B = ld.B;
            lr.HasMesh = ld.HasMesh;
            lr.VisIndex = ld.VisIndex;
            UsedLightsList[worldspace][refKey] = lr;
        }

        private void ParseFileForCells(BinaryReader br, string pluginName, Dictionary<string, bool> namedObjectDisables, Dictionary<string, bool> interiorEnables) {
            var masters = new List<string>() { pluginName.ToLower(Statics.Culture) };

            if (DEBUG) {
                allWarnings.Add("PLUGIN=" + masters[0]);
            }
            int DEBUG_cells = 0;
            int DEBUG_refs = 0;
            int DEBUG_added = 0;
            int DEBUG_moved = 0;
            int DEBUG_deleted = 0;

            var rr = new RecordReader(br);
            while (rr.NextRecord()) {
                switch (rr.Tag) {
                    case "TES3":
                        while (rr.NextSubrecord()) {
                            if (rr.SubTag == "MAST") {
                                masters.Add(rr.ReadSubrecordString().ToLower(Statics.Culture));
                                if (DEBUG) {
                                    allWarnings.Add("MASTER[" + (masters.Count - 1) + "]=" + masters[masters.Count - 1]);
                                }
                            }
                        }
                        break;
                    case "CELL":
                        if (DEBUG) {
                            DEBUG_cells++;
                        }
                        string cellName = "";
                        bool isValidCell = false;
                        bool inReference = false;
                        bool referenceHasScale = false;
                        bool referenceDeleted = false;
                        bool readData = false;
                        bool isInterior = false;
                        uint refID = 0;
                        int mastID = 0;
                        int cellX = 0;
                        int cellY = 0;

                        var sr = new StaticReference();
                        while (rr.NextSubrecord()) {
                            switch (rr.SubTag) {
                                case "DATA":
                                    if (!inReference) {
                                        if (readData) {
                                            break;
                                        }
                                        uint flags = br.ReadUInt32();
                                        bool isInteriorExterior = (flags & 0x81) == 0x81;
                                        bool isInteriorWater = (flags & 0x83) == 0x03;
                                        isInterior = (flags & 0x1) == 0x1;
                                        if (!isInterior || (cbStatIntExt.Checked && isInteriorExterior) || (cbStatIntWater.Checked && isInteriorWater)) {
                                            isValidCell = true;
                                        }
                                        if (isInterior && interiorEnables.ContainsKey(cellName.ToLower(Statics.Culture))) {
                                            isValidCell = interiorEnables[cellName.ToLower(Statics.Culture)];
                                        }
                                        cellX = br.ReadInt32();
                                        cellY = br.ReadInt32();
                                        readData = true;
                                    } else {
                                        sr.X = br.ReadSingle();
                                        sr.Y = br.ReadSingle();
                                        sr.Z = br.ReadSingle();
                                        sr.Yaw = br.ReadSingle();
                                        sr.Pitch = br.ReadSingle();
                                        sr.Roll = br.ReadSingle();
                                    }
                                    break;
                                case "FRMR":
                                    if (DEBUG) {
                                        DEBUG_refs++;
                                    }
                                    if (!isValidCell) {
                                        break;
                                    }
                                    if (inReference) {
                                        if (!referenceHasScale) {
                                            sr.Scale = 1;
                                        }

                                        AddLightReference(sr, referenceDeleted, isInterior, cellName, cellX, cellY, masters, mastID, refID, namedObjectDisables);
                                        Static stat;
                                        StaticsList.TryGetValue(sr.Name, out stat);
                                        // Procedural grass: record the mesh, drop the placement. Exteriors only --
                                        // mgeBake64 --grass bakes exterior cells, so interior grass must stay on the
                                        // placement path or it would be lost by both halves.
                                        bool divertGrass = !isInterior && GrassObjectIds.Count > 0 && GrassObjectIds.Contains(sr.Name);
                                        if (divertGrass && stat != null && !referenceDeleted) {
                                            GrassModelsUsed.Add(stat.Model);
                                            ++grassRefsDiverted;
                                        }
                                        if (!divertGrass && stat != null && (stat.VisIndex > 0 || !namedObjectDisables.ContainsKey(sr.Name) || !namedObjectDisables[sr.Name])) {
                                            sr.SetID(stat, StaticMap);
                                            string worldspace = isInterior ? cellName : "";
                                            string referenceFullyQualified = masters[mastID] + "\u0001" + (isInterior ? "" : cellX + "\u0002" + cellY + "\u0001") + refID;
                                            if (referenceDeleted) {
                                                if (UsedStaticsList.ContainsKey(worldspace) && UsedStaticsList[worldspace].ContainsKey(referenceFullyQualified)) {
                                                    UsedStaticsList[worldspace].Remove(referenceFullyQualified);
                                                }
                                            } else {
                                                if (!UsedStaticsList.ContainsKey(worldspace)) {
                                                    UsedStaticsList.Add(worldspace, new Dictionary<string, StaticReference>());
                                                }
                                                UsedStaticsList[worldspace][referenceFullyQualified] = sr;
                                            }
                                            if (DEBUG) {
                                                if (referenceDeleted) {
                                                    ++DEBUG_deleted;
                                                } else if (mastID > 0) {
                                                    ++DEBUG_moved;
                                                } else {
                                                    ++DEBUG_added;
                                                }
                                            }
                                        }
                                    }
                                    refID = br.ReadUInt32();
                                    mastID = (int)(refID >> 24);
                                    refID &= 0x00FFFFFF;
                                    sr = new StaticReference();
                                    inReference = true;
                                    referenceHasScale = false;
                                    referenceDeleted = false;
                                    break;
                                case "DELE":
                                    referenceDeleted = true;
                                    break;
                                case "NAME":
                                    if (inReference) {
                                        sr.Name = rr.ReadSubrecordString().ToLower(Statics.Culture);
                                    } else {
                                        cellName = rr.ReadSubrecordString();
                                    }
                                    break;
                                case "XSCL":
                                    if (!inReference) {
                                        break;
                                    }
                                    sr.Scale = br.ReadSingle();
                                    if (sr.Scale == 0) { sr.Scale = 1.0f; }
                                    referenceHasScale = true;
                                    break;
                            }
                        }
                        if (inReference) {
                            if (!referenceHasScale) {
                                sr.Scale = 1;
                            }

                            AddLightReference(sr, referenceDeleted, isInterior, cellName, cellX, cellY, masters, mastID, refID, namedObjectDisables);
                            Static stat;
                            StaticsList.TryGetValue(sr.Name, out stat);
                            // Procedural grass -- see the matching diversion in the FRMR case above.
                            bool divertGrass = !isInterior && GrassObjectIds.Count > 0 && GrassObjectIds.Contains(sr.Name);
                            if (divertGrass && stat != null && !referenceDeleted) {
                                GrassModelsUsed.Add(stat.Model);
                                ++grassRefsDiverted;
                            }
                            if (!divertGrass && stat != null && (stat.VisIndex > 0 || !namedObjectDisables.ContainsKey(sr.Name) || !namedObjectDisables[sr.Name])) {
                                sr.SetID(stat, StaticMap);
                                string worldspace = isInterior ? cellName : "";
                                string referenceFullyQualified = masters[mastID] + "\u0001" + (isInterior ? "" : cellX + "\u0002" + cellY + "\u0001") + refID;

                                if (referenceDeleted) {
                                    if (UsedStaticsList.ContainsKey(worldspace) && UsedStaticsList[worldspace].ContainsKey(referenceFullyQualified)) {
                                        UsedStaticsList[worldspace].Remove(referenceFullyQualified);
                                    }
                                } else {
                                    if (!UsedStaticsList.ContainsKey(worldspace)) {
                                        UsedStaticsList.Add(worldspace, new Dictionary<string, StaticReference>());
                                    }
                                    UsedStaticsList[worldspace][referenceFullyQualified] = sr;
                                }
                                if (DEBUG) {
                                    if (referenceDeleted) {
                                        ++DEBUG_deleted;
                                    } else if (mastID > 0) {
                                        ++DEBUG_moved;
                                    } else {
                                        ++DEBUG_added;
                                    }
                                }
                            }
                        }
                        break;
                }
            }
            if (DEBUG) {
                allWarnings.Add("Scanning summary for: " + pluginName + " : " + DEBUG_cells + " cells : " + DEBUG_refs + " refs : " + DEBUG_added + " added : " + DEBUG_moved + " moved : " + DEBUG_deleted + " deleted");
            }
        }

        private void ParseFileForCellsExport(BinaryReader br, Dictionary<string, bool> interiorEnables, Dictionary<string, string> noScriptList) {
            var rr = new RecordReader(br);
            while (rr.NextRecord()) {
                if (rr.Tag == "CELL") {
                    string cellName = "";
                    bool isValidCell = false;
                    bool isInterior = false;
                    bool inReference = false;
                    bool readData = false;

                    while (rr.NextSubrecord()) {
                        switch (rr.SubTag) {
                            case "DATA":
                                if (!inReference && !readData) {
                                    uint flags = br.ReadUInt32();
                                    isInterior = (flags & 0x1) == 0x1;
                                    readData = true;
                                }
                                break;
                            case "FRMR":
                                isValidCell = !isInterior || interiorEnables.ContainsKey(cellName.ToLower(Statics.Culture));
                                inReference = true;
                                break;
                            case "NAME":
                                if (inReference) {
                                    string sname = rr.ReadCString().ToLower(Statics.Culture);
                                    if (StaticsList.ContainsKey(sname) || noScriptList.ContainsKey(sname)) {
                                        StaticMap[sname] = 1;
                                    }
                                } else {
                                    cellName = rr.ReadSubrecordString();
                                }
                                break;
                        }
                        if (inReference && !isValidCell) {
                            break;
                        }
                    }
                }
            }
        }

        private void ParseFileForInteriors(BinaryReader br, Dictionary<string, bool> interiorEnables) {
            var rr = new RecordReader(br);
            while (rr.NextRecord()) {
                if (rr.Tag == "CELL") {
                    string cellName = "";
                    bool inReference = false;
                    bool readData = false;
                    bool isInterior = false;
                    uint cellFlags = 0;
                    float cellMinX = float.MaxValue, cellMinY = float.MaxValue, cellMinZ = float.MaxValue;
                    float cellMaxX = float.MinValue, cellMaxY = float.MinValue, cellMaxZ = float.MinValue;

                    while (rr.NextSubrecord()) {
                        switch (rr.SubTag) {
                            case "DATA":
                                if (!inReference && !readData) {
                                    cellFlags = br.ReadUInt32();
                                    readData = true;
                                    isInterior = (cellFlags & 0x1) == 0x1;
                                } else if (inReference) {
                                    float x = br.ReadSingle();
                                    float y = br.ReadSingle();
                                    float z = br.ReadSingle();
                                    cellMinX = Math.Min(cellMinX, x);
                                    cellMinY = Math.Min(cellMinY, y);
                                    cellMinZ = Math.Min(cellMinZ, z);
                                    cellMaxX = Math.Max(cellMaxX, x);
                                    cellMaxY = Math.Max(cellMaxY, y);
                                    cellMaxZ = Math.Max(cellMaxZ, z);
                                }
                                break;
                            case "FRMR":
                                inReference = true;
                                break;
                            case "NAME":
                                if (!inReference) {
                                    cellName = rr.ReadSubrecordString();
                                }
                                break;
                        }

                        if (readData && !isInterior) {
                            break;
                        }
                    }

                    if (isInterior) {
                        const float largeCellSpan = 10000.0f;
                        bool isInteriorExterior = (cellFlags & 0x81) == 0x81;
                        bool isInteriorWater = (cellFlags & 0x83) == 0x03;
                        float span = cellMaxX - cellMinX;
                        span = Math.Max(span, cellMaxY - cellMinY);
                        span = Math.Max(span, cellMaxZ - cellMinZ);

                        if ((cbStatIntExt.Checked && isInteriorExterior)
                            || (cbStatIntWater.Checked && isInteriorWater)
                            || (cbStatLargeInt.Checked && span >= largeCellSpan)) {
                            interiorEnables[cellName.ToLower(Statics.Culture)] = true;
                        }
                    }
                }
            }
        }

        /* Finish tab handlers */

        private void bFinish_Click(object sender, EventArgs e) {
            File.WriteAllBytes(Statics.fn_dlver, new byte[] { Statics.DistantLandVersion });
            ChangingPage = true;
            Close();
        }

        private void bStatReport_Click(object sender, EventArgs e) {
            try {
                if (File.Exists(Statics.fn_dlLog)) {
                    System.Diagnostics.Process.Start(Statics.fn_dlLog);
                }
            } catch {
            }
        }

        /* Finish tab methods */

        private void setFinishDesc(int stage) {
            const string spc = "   ";
            const string mark = "» ";
            var text = new StringBuilder();

            if (SetupFlags["ChkStatics"]) {
                text.AppendLine((stage == 3 ? mark : spc) + (stage > 3 ? strings["SummaryStage3Complete"] : strings["SummaryStage3Working"]));
            } else {
                text.AppendLine((stage == 3 ? mark : spc) + strings["SummaryStage3Skip"]);
            }

            if (SetupFlags["ChkStatics"]) {
                text.AppendLine((stage == 4 ? mark : spc) + (stage > 4 ? strings["SummaryStage4Complete"] : strings["SummaryStage4Working"]));
            } else {
                text.AppendLine((stage == 4 ? mark : spc) + strings["SummaryStage4Skip"]);
            }

            Action update = () => lFinishDesc.Text = text.ToString();
            lFinishDesc.BeginInvoke(update);
        }

        void cmbTexWorldResolution_SelectedIndexChanged(object sender, EventArgs e) {
            // Calcuate usage for DXT1 texture with mip-maps
            Int64 extent = 128 << cmbTexWorldResolution.SelectedIndex;
            extent = (extent * extent * 1333 / 1000 + 1048576) / 2097152;

            lTexWorldMemUse.Text = strings["VideoMemUse"] + extent.ToString() + "MB";
        }

        void cmbTexWorldNormalRes_SelectedIndexChanged(object sender, EventArgs e) {
            // Calcuate usage for uncompressed texture with mip-maps
            Int64 extent = 128 << cmbTexWorldNormalRes.SelectedIndex;
            extent = (extent * extent * 1333 / 1000 + 131072) / 262144;

            lTexNormalMemUse.Text = strings["VideoMemUse"] + extent.ToString() + "MB";
        }
    }
}
