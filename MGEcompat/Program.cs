// MWSE turns its MGE functions on by reading the version of a file called MGEXEgui.exe in the game folder (MWSE/MGEApi.cpp).
// This is that file for a player who has no MGE XE: it carries our version and opens our own program. The installer puts it
// there only when there is none, and never touches one that is there.
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("MGE XES")]
[assembly: AssemblyProduct("MGE XES")]
[assembly: AssemblyDescription("Tells MWSE the version of MGE XES, and opens MGEXESgui.exe")]
[assembly: AssemblyVersion(MGEgui.Statics.versionNumber)]
[assembly: AssemblyFileVersion(MGEgui.Statics.versionNumber)]

static class Program {
    [STAThread]
    static void Main() {
        string dir = AppDomain.CurrentDomain.BaseDirectory, exe = Path.Combine(dir, "MGEXESgui.exe");
        if (File.Exists(exe)) {
            Process.Start(new ProcessStartInfo(exe) { WorkingDirectory = dir });
        } else {
            MessageBox.Show("MGEXESgui.exe was not found next to this file. Please install MGE XES again.", "MGE XES");
        }
    }
}
