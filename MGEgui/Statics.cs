using System;
using FileVersionInfo = System.Diagnostics.FileVersionInfo;
using Process = System.Diagnostics.Process;
using File = System.IO.File;
using Directory = System.IO.Directory;
using Serializer = System.Runtime.Serialization.Formatters.Binary.BinaryFormatter;
using Application = System.Windows.Forms.Application;
using MessageBox = System.Windows.Forms.MessageBox;
using MessageBoxButtons = System.Windows.Forms.MessageBoxButtons;
using DialogResult = System.Windows.Forms.DialogResult;
using Registry = Microsoft.Win32.Registry;
using RegistryKey = Microsoft.Win32.RegistryKey;
using System.Windows.Forms;
using System.Collections;
using System.Collections.Generic;
using System.Threading;
using MGEgui.DirectX;
using MGEgui.Localization;
using MGEgui.INI;


namespace MGEgui {

    [Serializable]
    public class Technique {
        public string Description;
        public string Name;
        public string[] Lines;

        public Technique() {
            Description = "Description";
            Name = "Unnamed";
            Lines = new string[0];
        }
    }

    /// <summary>
    /// The list of different macro types
    /// </summary>
    /// <remarks>
    /// Copied from input.h
    /// Make sure that this is always up to date (Needs Console3, Console4, Offhammer)
    /// </remarks>
    public enum MacroType : byte {
        Unused = 0,
        // This key isn't assigned to anything
        // FD_Console
        Console1 = 1,
        // Enter console command, exit console
        Console2 = 2,
        // Dont open or close console
        // FD_Press
        Hammer1 = 3,
        // Hammer a key while pressed
        Hammer2 = 4,
        // Start hammering a key
        Unhammer = 5,
        // Stop hammering a key
        AHammer1 = 6,
        // As Hammer except hammers in alternate frames
        AHammer2 = 7,
        AUnhammer = 8,
        Press1 = 9,
        // Other keys pressed while this is pressed
        Press2 = 10,
        // Press keys when this is pressed, but dont depress
        Unpress = 11,
        // Depress any pressed keys
        // FD_Timer
        BeginTimer = 12,
        // Start a timer trigger
        EndTimer = 13,
        // End a timer trigger
        // FD_Graphics
        Graphics = 14
        // Perform a graphics function
    }

    /// <summary>
    /// What a particular MacroEditerForm is being used for
    /// </summary>
    public enum MacroFormType {
        Unknown,
        Editor,
        Console,
        Press,
        Function,
        Timer,
        Trigger

    }

    [Serializable]
    public struct KeyPress {
        public bool Down;
        public byte Code;

        public KeyPress(byte code, bool down) {
            Down = down;
            Code = code;
        }
    }

    [Serializable]
    public class FD_Console {
        public byte Length;
        // The size of the string
        public KeyPress[] KeyCodes;
        // A list of keycodes
        public string Description;
        // A description of the command
        public FD_Console() {
            Length = 0;
            KeyCodes = new KeyPress[Statics.MACROS];
            Description = "";
        }
    }
    [Serializable]
    public class FD_Press {
        public bool[] KeyStates;
        // Last 8 for mouse
        public FD_Press() {
            KeyStates = new bool[Statics.MACROS];
        }
    }
    [Serializable]
    public class FD_Timer {
        public byte TimerID;
        // The timer to activate/deactivate
        public FD_Timer() {
            TimerID = 0;
        }
    }
    [Serializable]
    public class FD_Graphics {
        public byte function;
        // The GraphicsFuncs to call in the fake d3d dll
    }

    [Serializable]
    public class Macro {
        public MacroType Type;
        public FD_Console Console;
        public FD_Press Press;
        public FD_Timer Timer;
        public FD_Graphics Graphics;

        public Macro() {
            Console = new FD_Console();
            Press = new FD_Press();
            Timer = new FD_Timer();
            Graphics = new FD_Graphics();
        }
    }
    [Serializable]
    public class Trigger {
        public uint TimeInterval;
        public bool Active;
        public FD_Press data;

        public Trigger() {
            TimeInterval = 0;
            Active = false;
            data = new FD_Press();
        }
    }

    public static class MutexCheck {
        private const string MutexName = "MGEXESguiMutex";
        private static System.Threading.Mutex mutex;

        internal static bool PerformCheck() {
            bool n;
            mutex = new System.Threading.Mutex(true, MutexName, out n);
            return n;
        }
    }

    /// <summary>
    /// Contains some constant variables, misc static functions and the program entry point
    /// </summary>
    public partial class Statics {
        /// <summary>
        /// Used to ensure that created options files match the dll versions
        /// </summary>
        public const string programName = "MGE XES";
        public const string versionString = "v" + versionNumber + " beta";
        public const byte SaveVersion = 47;
        public const byte DistantLandVersion = 7;

        public const int MACROS = 266;
        public const int TRIGGERS = 4;

        /* names of used files: ours only, the same as src/support/xespaths.h */
        public const string dir = "mgexes";
        public const string fn_nul = "NUL";
        public const string fn_mwini = "Morrowind.ini";
        public const string fn_runtimelog = dir + @"\mgexes.log";
        public const string fn_inifile = dir + @"\MGEXES.ini";
        public const string fn_dlOverridesPath = dir;
        public const string fn_dlDefaultOverride = dir + @"\MGE XES Default Statics Classifiers.ovr";
        public const string fn_dlLog = dir + @"\DistantLand.log";
        public const string fn_dataFiles = @"Data Files";
        public const string fn_meshes = fn_dataFiles + @"\meshes";
        public const string fn_ownMeshes = dir + @"\meshes";      // our low-poly stand-ins (_dist), after the user's own
        public const string fn_textures = fn_dataFiles + @"\textures";
        public const string fn_dl = fn_dataFiles + @"\distantland_xes";
        public const string fn_dlver = fn_dl + @"\version";
        public const string fn_statics = fn_dl + @"\statics";
        public const string fn_usagedata = fn_dl + @"\statics\usage.data";
        public const string fn_statmesh = fn_dl + @"\statics\static_meshes";
        // Model path per line, line N = distant static id N -- the join key between grass.bin (which
        // names meshes by path, so a re-bake that reorders the library cannot silently repaint the
        // world) and static_meshes (which is indexed by ordinal and stores no names at all).
        public const string fn_nifmap = fn_dl + @"\statics\nifmap.txt";
        // Written by mgeBake64 --grass, NOT by this tool. Named here only so the statics wipe can
        // step around it.
        public const string fn_grassbin = fn_dl + @"\statics\grass.bin";
        public const string fn_heroanim = fn_dl + @"\statics\hero_anim.data";
        public const string fn_lightsdata = fn_dl + @"\lights.data";
        // Fixture gobos (tasks/forge-light-gobo.md): every LIGH model a baked light uses, exported at
        // full detail (no MinSize cut) in the static_meshes format, record N = fixture index N; and
        // the table that goes with it (attach offsets, radii, LIGH object id -> fixture index).
        public const string fn_fixturemesh = fn_dl + @"\statics\fixture_meshes";
        public const string fn_fixturedata = fn_dl + @"\statics\fixtures.data";
        public const string fn_stattex = fn_dl + @"\statics\textures";
        /* registry keys */
        public const string reg_mw = @"Software\Bethesda Softworks\Morrowind";

        public static string runDir;

        public static int tipReadSpeed;

        public static LocalizationInterface Localizations;
        public static Dictionary<string, string> strings = new Dictionary<string, string>();

        // What the pictures of far things are sized for (DistantLandForm): the settings window fills them in.
        public static int pictureWidth = 1920;
        public static float pictureFov = 75;

        public static Macro[] Macros = new Macro[MACROS];
        public static Trigger[] Triggers = new Trigger[TRIGGERS];
        public static byte[] Remapper = new byte[256];

        public static readonly Serializer formatter = new Serializer();

        public static readonly System.Globalization.CultureInfo Culture = new System.Globalization.CultureInfo("en-US", false);
        public static readonly System.Globalization.NumberFormatInfo NumFormat = Culture.NumberFormat;
        public static readonly System.Text.Encoding UTF8NoPreamble = new System.Text.UTF8Encoding(false);
        public static readonly System.Text.Encoding ESPEncoding = System.Text.Encoding.GetEncoding(1252);

        private struct CommandArgs {
            public readonly bool styles;
            public readonly bool mutex;
            public readonly bool bakeSky;
            public readonly bool firstRun;
            public readonly bool makeDistantLand;
            public readonly string shoot;       // --shoot <png>: draw the window into a file (development)

            public CommandArgs(string[] args) {
                styles = true;
                mutex = true;
                bakeSky = false;
                firstRun = false;
                makeDistantLand = false;
                shoot = null;
                string last = "";
                foreach (string s in args) {
                    if (last == "--shoot") {
                        shoot = s;
                    }
                    last = s;
                    switch (s) {
                        case "--make-distant-land":
                            makeDistantLand = true;
                            break;
                        case "--first-run":
                            firstRun = true;
                            break;
                        case "-nostyles":
                            styles = false;
                            break;
                        case "-nomutex":
                            mutex = false;
                            break;
                        case "-bake-sky":
                        case "--bake-sky":
                            bakeSky = true;
                            break;
                    }
                }
            }
        }

        public static Control [] GetChildControls(Control ctrl) {
            ArrayList controls = new ArrayList();
            foreach (Control c in ctrl.Controls) {
                controls.Add(c);
                controls.AddRange(GetChildControls(c));
            }
            return (Control[])controls.ToArray(typeof(Control));
        }

        /// <summary>
        /// Entry point for this program
        /// </summary>
        [STAThread]
        public static void Main(string[] sargs) {
            // SlimDX lies in our own folder. Set up before anything that uses it is compiled, so the program itself is in Run.
            AppDomain.CurrentDomain.AssemblyResolve += (sender, e) => {
                string file = System.IO.Path.Combine(AppDomain.CurrentDomain.BaseDirectory, dir, new System.Reflection.AssemblyName(e.Name).Name + ".dll");
                return File.Exists(file) ? System.Reflection.Assembly.LoadFrom(file) : null;
            };
            Run(sargs);
        }

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        private static void Run(string[] sargs) {
            Thread.CurrentThread.CurrentUICulture = Culture;
            CommandArgs args = new CommandArgs(sargs);

            if (args.styles) {
                Application.EnableVisualStyles();
            }

            // Damn .NET text rendering
            Application.SetCompatibleTextRenderingDefault(false);

            Directory.SetCurrentDirectory(System.IO.Path.GetDirectoryName(Application.ExecutablePath));

            Localizations = new LocalizationInterface();
            try {
                string[] langfiles = Directory.GetFiles(dir, "*.lng");
                foreach (string langfile in langfiles) {
                    Localizations.Add(langfile);
                }
            } catch {
            }

            // The first start writes the settings file, with the player's choices from an older MGE XE.
            // The installer asks for just that (--first-run).
            if (Directory.Exists(dir)) {
                try {
                    SettingsForm.FirstRun();
                } catch (Exception ex) {
                    if (!args.firstRun) {
                        MessageBox.Show(fn_inifile + "\n\n" + ex.Message, programName);
                    }
                }
            }
            if (args.firstRun) {
                return;
            }

            string language = "English (default)";
            bool autoLanguage = true;
            try {
                INIFile MGEini = new INIFile(fn_inifile, new INIFile.INIVariableDef [] {
                    INIFile.iniDefEmpty,
                    SettingsForm.iniLanguage,
                    SettingsForm.iniAutoLang
                });
                language = MGEini.getKeyString("Language");
                autoLanguage = (MGEini.getKeyValue("AutoLang") == 1);
            } catch {
            }
            if (autoLanguage) {
                language = Array.Find(Localizations.Languages, l => l.StartsWith(LocalizationInterface.SysLangOrg, StringComparison.OrdinalIgnoreCase)
                    || l.IndexOf(LocalizationInterface.SysLangEng, StringComparison.OrdinalIgnoreCase) >= 0);
            }
            Localizations.Current = language;
            Localizations.ApplyStrings("", strings);

            if (args.mutex && !MutexCheck.PerformCheck()) {
                MessageBox.Show(strings["MGEguiRunning"], strings["Error"]);
                return;
            }
            Process[] morrowind = Process.GetProcessesByName("Morrowind");
            foreach (Process p in morrowind) {
                MessageBox.Show(strings["MWRunning"], strings["Error"]);
                return;
            }

            if (!File.Exists("./morrowind.exe") || !File.Exists("./morrowind.ini") || !Directory.Exists("data files")) {
                MessageBox.Show(strings["NotMWDir"], strings["Error"]);
                return;
            }
            string[] missing = Array.FindAll(new[] { "mgexes\\mgexes.dll", "mgexes\\MGEfuncs.dll", "d3d8.dll", "dinput8.dll" }, f => !File.Exists(f));
            if (missing.Length > 0) {
                MessageBox.Show(strings["MGEMissing"] + "\n\n" + string.Join("\n", missing), strings["Error"]);
                return;
            }
            // Morrowind version info
            try {
                FileVersionInfo MorrowVersion = FileVersionInfo.GetVersionInfo("Morrowind.exe");
                if (MorrowVersion.FileMajorPart != 1 || MorrowVersion.FileMinorPart < 6) {
                    MessageBox.Show(strings["MWIncompat"], strings["Error"]);
                    return;
                }
            } catch {
                MessageBox.Show(strings["MWCorrupt"], strings["Error"]);
                return;
            }

            // DirectX init
            try {
                if (!DXMain.CheckAdapter()) {
                    System.Windows.Forms.MessageBox.Show(strings["MWAdapterNotPresent"], "Warning");
                    DXMain.ResetAdapter();
                }
                DXMain.GetDeviceCaps();
            } catch (Exception ex) {
                // Display full error to help diagnose issues
                MessageBox.Show(ex.ToString(), strings["Error"]);
            }
            
            // Initialize members
            runDir = System.Windows.Forms.Application.StartupPath;

            for (int i = 0; i < MACROS; i++) {
                Macros[i] = new Macro();
            }
            for (int i = 0; i < TRIGGERS; i++) {
                Triggers[i] = new Trigger();
            }
            
            // Dev-only offline sky bake (SK-1): bake MW sky meshes + clear-day textures into the
            // host-loadable distantland_xes\sky blob, then exit without opening the main GUI.
            if (args.bakeSky) {
                try {
                    SkyBake.Run();
                } catch (Exception ex) {
                    MessageBox.Show(ex.ToString(), strings["Error"]);
                }
                return;
            }

            // The whole distant land without a question, then out: for scripts and tests.
            if (args.makeDistantLand) {
                Application.Run(new DistantLand.DistantLandForm(File.Exists(fn_dlver), true) { closeWhenDone = true });
                return;
            }

            var form = new SettingsForm();
            if (args.shoot != null) {
                form.Shoot(args.shoot);
                return;
            }
            Application.Run(form);
        }

    }
}