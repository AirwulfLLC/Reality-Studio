// Aertak Reality Studio.exe: starts the start window with the Python beside it.
using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;

static class Launcher
{
    [STAThread]
    static int Main(string[] args)
    {
        string root = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
        string python = Path.Combine(root, @"runtime\python\pythonw.exe");
        if (!File.Exists(python))
        {
            MessageBox.Show("This copy of Aertak Reality Studio is incomplete. Install it again.",
                            "Aertak Reality Studio", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        StringBuilder line = new StringBuilder("-m aertak.start");
        foreach (string arg in args)
            line.Append(" \"").Append(arg.Replace("\"", "\\\"")).Append('"');
        ProcessStartInfo start = new ProcessStartInfo(python, line.ToString());
        // The install folder needs admin rights to change: the app works in the user's own folder.
        string home = Environment.GetEnvironmentVariable("AERTAK_HOME");
        if (string.IsNullOrEmpty(home))
            home = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".aertak");
        Directory.CreateDirectory(home);
        start.WorkingDirectory = home;
        start.UseShellExecute = false;
        start.EnvironmentVariables["PYTHONPATH"] = Path.Combine(root, "src");
        start.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
        start.EnvironmentVariables.Remove("PYTHONHOME");
        Process.Start(start);
        return 0;
    }
}
