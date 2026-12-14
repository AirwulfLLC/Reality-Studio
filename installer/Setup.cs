// The installer: a small program with the whole app appended to it as a zip.
//
//   Setup.exe              the install window
//   Setup.exe /update      installs straight away into the existing copy, then starts it
//   Setup.exe /S [/D=dir] [/PROJECTS=dir]  no window
//   Uninstall.exe          the same program without the zip: removes the app (/S: no questions)
//
// An update with only the app's code carries needs-runtime.txt instead of runtime\: it installs only
// over a copy whose runtime\id.txt matches, and leaves that runtime in place.
//
// For all users, with admin rights: C:\Program Files\Aertak Reality Studio by default. The app writes only to
// the user's own folders (~/.aertak), never to its own.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using Microsoft.Win32;

static class Setup
{
    public const string App = "Aertak Reality Studio";
    public const string Version = "@VERSION@";
    public const string Launcher = "Aertak Reality Studio.exe";
    const string Publisher = "Miro Rava";
    const string Site = "https://github.com/MiroRavaProj/Aertak-Reality-Studio";
    const string UninstallKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\AertakRealityStudio";
    static readonly byte[] Magic = Encoding.ASCII.GetBytes("AERTAK-PAYLOAD-1");
    static readonly string[] Kept = { ".stbn" };  // downloads made after installing

    [STAThread]
    static int Main(string[] args)
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        string self = Assembly.GetExecutingAssembly().Location;
        long stub, size;
        bool payload = FindPayload(self, out stub, out size);
        bool silent = Has(args, "/S");
        if (Has(args, "/uninstall") || !payload)
            return Uninstall(self, silent);
        string dir = Arg(args, "/D=") ?? InstalledDir() ?? DefaultDir();
        if (silent)
        {
            string projects = Arg(args, "/PROJECTS=") ?? (ProjectsFolder() == null ? SuggestedProjects() : null);
            try { CloseRunning(dir, null, true); Install(self, stub, size, dir, true, projects, null); return 0; }
            catch (Exception e) { Console.Error.WriteLine(e.Message); return 1; }
        }
        Application.Run(new SetupForm(self, stub, size, dir, InstalledDir() != null, Has(args, "/update")));
        return 0;
    }

    static bool Has(string[] args, string flag)
    {
        foreach (string a in args) if (string.Equals(a, flag, StringComparison.OrdinalIgnoreCase)) return true;
        return false;
    }

    static string Arg(string[] args, string prefix)
    {
        foreach (string a in args)
            if (a.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)) return a.Substring(prefix.Length).Trim('"');
        return null;
    }

    public static string DefaultDir()
    {
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), App);
    }

    // The projects folder lives in the app's own settings, ~/.aertak/settings.json.
    static string SettingsFile()
    {
        string home = Environment.GetEnvironmentVariable("AERTAK_HOME");
        if (string.IsNullOrEmpty(home))
            home = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".aertak");
        return Path.Combine(home, "settings.json");
    }

    static Dictionary<string, object> ReadSettings()
    {
        string file = SettingsFile();
        if (!File.Exists(file)) return new Dictionary<string, object>();
        return new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(File.ReadAllText(file))
               ?? new Dictionary<string, object>();
    }

    // The chosen projects folder, or null on a first install.
    public static string ProjectsFolder()
    {
        try
        {
            object v;
            Dictionary<string, object> found = ReadSettings();
            if (found.TryGetValue("projects", out v) && v is string && ((string)v).Length > 0) return (string)v;
            return null;
        }
        catch (Exception) { return "?"; }  // unreadable settings: leave them alone
    }

    public static string SuggestedProjects()
    {
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "Aertak Projects");
    }

    static void SetProjectsFolder(string dir)
    {
        Directory.CreateDirectory(dir);
        Dictionary<string, object> found = ReadSettings();
        found["projects"] = dir;
        string file = SettingsFile();
        Directory.CreateDirectory(Path.GetDirectoryName(file));
        File.WriteAllText(file, new JavaScriptSerializer().Serialize(found));
    }

    public static string InstalledDir() { return Location(Registry.LocalMachine); }

    // The folder an install recorded under this registry root, if it is still there.
    static string Location(RegistryKey root)
    {
        using (RegistryKey key = root.OpenSubKey(UninstallKey))
        {
            string dir = key == null ? null : key.GetValue("InstallLocation") as string;
            return dir != null && File.Exists(Path.Combine(dir, Launcher)) ? dir : null;
        }
    }

    // Version 0.1.0 installed per user, in %LOCALAPPDATA%\Programs: removed once this copy is in place.
    static void RemovePerUser(string dir)
    {
        string old = Location(Registry.CurrentUser);
        if (old != null && !string.Equals(Path.GetFullPath(old).TrimEnd('\\'), dir, StringComparison.OrdinalIgnoreCase)
            && Directory.Exists(Path.Combine(old, @"src\aertak")))
        {
            CloseRunning(old, null, true);
            try { Remove(old); } catch (Exception) { }
        }
        foreach (string link in UserLinks()) if (File.Exists(link)) File.Delete(link);
        Registry.CurrentUser.DeleteSubKeyTree(UninstallKey, false);
    }

    static string[] UserLinks()
    {
        return new string[] {
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), App + ".lnk"),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), App + ".lnk") };
    }

    static string MenuLink()
    {
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.CommonPrograms), App + ".lnk");
    }

    // Starts the app as the signed-in user, not with this program's admin rights.
    public static void StartAsUser(string dir)
    {
        Process.Start(new ProcessStartInfo("explorer.exe", "\"" + Path.Combine(dir, Launcher) + "\"") { UseShellExecute = false });
    }

    // The zip sits after the program, then its offset (8 bytes) and Magic.
    static bool FindPayload(string self, out long stub, out long size)
    {
        stub = size = 0;
        using (FileStream f = File.OpenRead(self))
        {
            if (f.Length < 24) return false;
            byte[] tail = new byte[24];
            f.Seek(-24, SeekOrigin.End);
            f.Read(tail, 0, 24);
            for (int i = 0; i < 16; i++) if (tail[8 + i] != Magic[i]) return false;
            stub = BitConverter.ToInt64(tail, 0);
            size = f.Length - 24 - stub;
            return stub > 0 && size > 0;
        }
    }

    public static List<Process> Running(string dir)
    {
        List<Process> found = new List<Process>();
        string inside = Path.GetFullPath(dir).TrimEnd('\\') + "\\";
        int me = Process.GetCurrentProcess().Id;
        foreach (Process p in Process.GetProcesses())
        {
            try
            {
                if (p.Id != me && p.MainModule.FileName.StartsWith(inside, StringComparison.OrdinalIgnoreCase))
                    found.Add(p);
            }
            catch (Exception) { }  // other users' and protected processes
        }
        return found;
    }

    // Asks before closing a running copy; false when the person says no.
    public static bool CloseRunning(string dir, IWin32Window owner, bool silent)
    {
        List<Process> running = Running(dir);
        if (running.Count == 0) return true;
        if (!silent && MessageBox.Show(owner, App + " is running. Close it to continue?\n\n" +
                "Anything being processed continues the next time it starts.", App,
                MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes)
            return false;
        foreach (Process p in running)
        {
            try { p.Kill(); p.WaitForExit(10000); } catch (Exception) { }
        }
        Thread.Sleep(500);
        return true;
    }

    public static void Install(string self, long stub, long size, string dir, bool desktop, string projects,
                               Action<double, string> progress)
    {
        if (projects != null) SetProjectsFolder(Path.GetFullPath(projects));
        dir = Path.GetFullPath(dir).TrimEnd('\\');
        Directory.CreateDirectory(dir);
        using (FileStream file = new FileStream(self, FileMode.Open, FileAccess.Read, FileShare.Read))
        using (ZipArchive zip = new ZipArchive(new Part(file, stub, size), ZipArchiveMode.Read))
        {
            long total = 0;
            HashSet<string> tops = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (ZipArchiveEntry e in zip.Entries)
            {
                total += e.Length;
                tops.Add(e.FullName.Split('/')[0]);
            }
            ZipArchiveEntry needs = zip.GetEntry("needs-runtime.txt");
            if (needs != null)
            {
                string want, have = null;
                using (StreamReader read = new StreamReader(needs.Open())) want = read.ReadToEnd().Trim();
                string id = Path.Combine(dir, @"runtime\id.txt");
                if (File.Exists(id)) have = File.ReadAllText(id).Trim();
                if (have != want)
                    throw new IOException("This update needs the full installer, Aertak-Reality-Studio-Setup, " +
                                          "from the releases page: " + Site + "/releases/latest");
            }
            long free = new DriveInfo(Path.GetPathRoot(dir)).AvailableFreeSpace;
            if (free < total + (200L << 20))
                throw new IOException(string.Format("Not enough free space on {0}: {1:0.0} GB needed.",
                                                    Path.GetPathRoot(dir), (total + (200L << 20)) / 1e9));
            if (progress != null) progress(0, "Removing the previous version");
            foreach (string top in tops)
                if (Array.IndexOf(Kept, top) < 0) Remove(Path.Combine(dir, top));

            string inside = dir + "\\";
            long done = 0;
            byte[] buffer = new byte[1 << 20];
            Stopwatch clock = Stopwatch.StartNew();
            foreach (ZipArchiveEntry e in zip.Entries)
            {
                string target = Path.GetFullPath(Path.Combine(dir, e.FullName.Replace('/', '\\')));
                if (!target.StartsWith(inside, StringComparison.OrdinalIgnoreCase)) continue;
                if (e.FullName.EndsWith("/")) { Directory.CreateDirectory(target); continue; }
                Directory.CreateDirectory(Path.GetDirectoryName(target));
                using (Stream from = e.Open())
                using (FileStream to = File.Create(target))
                {
                    int n;
                    while ((n = from.Read(buffer, 0, buffer.Length)) > 0)
                    {
                        to.Write(buffer, 0, n);
                        done += n;
                    }
                }
                if (progress != null && clock.ElapsedMilliseconds > 60)
                {
                    clock.Restart();
                    progress((double)done / Math.Max(total, 1), "Installing");
                }
            }

            // The uninstaller is this program without the zip.
            using (FileStream to = File.Create(Path.Combine(dir, "Uninstall.exe")))
            {
                file.Seek(0, SeekOrigin.Begin);
                long left = stub;
                while (left > 0)
                {
                    int n = file.Read(buffer, 0, (int)Math.Min(buffer.Length, left));
                    if (n <= 0) break;
                    to.Write(buffer, 0, n);
                    left -= n;
                }
            }
            if (progress != null) progress(1, "Adding shortcuts");
            string launcher = Path.Combine(dir, Launcher);
            Shortcut(MenuLink(), launcher, dir);
            string onDesktop = DesktopLink();
            if (desktop) Shortcut(onDesktop, launcher, dir);
            else if (File.Exists(onDesktop)) File.Delete(onDesktop);

            using (RegistryKey key = Registry.LocalMachine.CreateSubKey(UninstallKey))
            {
                key.SetValue("DisplayName", App);
                key.SetValue("DisplayVersion", Version);
                key.SetValue("Publisher", Publisher);
                key.SetValue("DisplayIcon", launcher);
                key.SetValue("InstallLocation", dir);
                key.SetValue("UninstallString", "\"" + Path.Combine(dir, "Uninstall.exe") + "\" /uninstall");
                key.SetValue("QuietUninstallString", "\"" + Path.Combine(dir, "Uninstall.exe") + "\" /uninstall /S");
                key.SetValue("URLInfoAbout", Site);
                key.SetValue("HelpLink", Site);
                key.SetValue("NoModify", 1, RegistryValueKind.DWord);
                key.SetValue("NoRepair", 1, RegistryValueKind.DWord);
                key.SetValue("EstimatedSize", (int)(total >> 10), RegistryValueKind.DWord);
            }
        }
        RemovePerUser(dir);
    }

    static string DesktopLink()
    {
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.CommonDesktopDirectory), App + ".lnk");
    }

    static void Remove(string path)
    {
        for (int attempt = 0; ; attempt++)
        {
            try
            {
                if (Directory.Exists(path)) Directory.Delete(path, true);
                else if (File.Exists(path)) File.Delete(path);
                return;
            }
            catch (Exception)
            {
                if (attempt >= 8) throw new IOException("Could not replace " + path + ": a program is using it.");
                Thread.Sleep(500);
            }
        }
    }

    static void Shortcut(string link, string target, string dir)
    {
        Type shell = Type.GetTypeFromProgID("WScript.Shell");
        object sh = Activator.CreateInstance(shell);
        object lnk = shell.InvokeMember("CreateShortcut", BindingFlags.InvokeMethod, null, sh, new object[] { link });
        Type t = lnk.GetType();
        t.InvokeMember("TargetPath", BindingFlags.SetProperty, null, lnk, new object[] { target });
        t.InvokeMember("WorkingDirectory", BindingFlags.SetProperty, null, lnk, new object[] { dir });
        t.InvokeMember("IconLocation", BindingFlags.SetProperty, null, lnk, new object[] { target + ",0" });
        t.InvokeMember("Description", BindingFlags.SetProperty, null, lnk,
                       new object[] { "Drone photos to 3D models, orthophotos and surface models" });
        t.InvokeMember("Save", BindingFlags.InvokeMethod, null, lnk, null);
    }

    static int Uninstall(string self, bool silent)
    {
        string dir = Path.GetDirectoryName(Path.GetFullPath(self));
        if (!File.Exists(Path.Combine(dir, Launcher)) || !Directory.Exists(Path.Combine(dir, @"src\aertak")))
        {
            if (!silent) MessageBox.Show("This folder holds no installed copy of " + App + ".", App);
            return 1;
        }
        if (!silent && MessageBox.Show("Remove " + App + " from this PC?\n\nYour projects and settings are kept.",
                                       App, MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes)
            return 1;
        if (!CloseRunning(dir, null, silent)) return 1;
        foreach (string link in new string[] { DesktopLink(), MenuLink(), UserLinks()[0], UserLinks()[1] })
            if (File.Exists(link)) File.Delete(link);
        Registry.LocalMachine.DeleteSubKeyTree(UninstallKey, false);
        Registry.CurrentUser.DeleteSubKeyTree(UninstallKey, false);
        foreach (string entry in Directory.GetFileSystemEntries(dir))
        {
            if (string.Equals(entry, self, StringComparison.OrdinalIgnoreCase)) continue;
            try { Remove(entry); } catch (Exception) { }
        }
        // This program is the last file: a shell removes the folder once it has closed.
        ProcessStartInfo later = new ProcessStartInfo("cmd.exe",
            "/c ping -n 3 127.0.0.1 >nul & rmdir /s /q \"" + dir + "\"");
        later.CreateNoWindow = true;
        later.UseShellExecute = false;
        later.WorkingDirectory = Path.GetTempPath();
        Process.Start(later);
        if (!silent) MessageBox.Show(App + " is removed.", App, MessageBoxButtons.OK, MessageBoxIcon.Information);
        return 0;
    }
}

// A window onto part of a file: the zip inside this program.
class Part : Stream
{
    readonly Stream inner;
    readonly long start, length;
    long position;

    public Part(Stream inner, long start, long length) { this.inner = inner; this.start = start; this.length = length; }
    public override bool CanRead { get { return true; } }
    public override bool CanSeek { get { return true; } }
    public override bool CanWrite { get { return false; } }
    public override long Length { get { return length; } }
    public override long Position { get { return position; } set { position = value; } }
    public override void Flush() { }
    public override void SetLength(long value) { throw new NotSupportedException(); }
    public override void Write(byte[] buffer, int offset, int count) { throw new NotSupportedException(); }

    public override int Read(byte[] buffer, int offset, int count)
    {
        long left = length - position;
        if (left <= 0) return 0;
        inner.Seek(start + position, SeekOrigin.Begin);
        int n = inner.Read(buffer, offset, (int)Math.Min(count, left));
        position += n;
        return n;
    }

    public override long Seek(long offset, SeekOrigin origin)
    {
        position = origin == SeekOrigin.Begin ? offset : origin == SeekOrigin.Current ? position + offset : length + offset;
        return position;
    }
}

class SetupForm : Form
{
    static readonly Color Ground = Color.FromArgb(0x17, 0x19, 0x1d), Panel = Color.FromArgb(0x20, 0x23, 0x29),
        Raised = Color.FromArgb(0x2a, 0x2e, 0x36), Text_ = Color.FromArgb(0xe6, 0xe8, 0xec),
        Dim = Color.FromArgb(0x9a, 0xa2, 0xae), Blue = Color.FromArgb(0x4c, 0x8d, 0xff);

    readonly string self;
    readonly long stub, size;
    readonly bool update;
    readonly TextBox folder = new TextBox(), projects = new TextBox();
    readonly Button change = new Button(), pick = new Button(), go = new Button(), close = new Button();
    readonly bool ask;
    readonly CheckBox desktop = new CheckBox(), startAfter = new CheckBox();
    readonly ProgressBar bar = new ProgressBar();
    readonly Label status = new Label();

    public SetupForm(string self, long stub, long size, string dir, bool existing, bool update)
    {
        this.self = self; this.stub = stub; this.size = size; this.update = update;
        Text = Setup.App + " " + Setup.Version + " setup";
        Icon = Icon.ExtractAssociatedIcon(self);
        AutoScaleMode = AutoScaleMode.Dpi;
        AutoScaleDimensions = new SizeF(96F, 96F);
        ask = Setup.ProjectsFolder() == null;
        int down = ask ? 64 : 0;
        ClientSize = new Size(560, 330 + down);
        FormBorderStyle = FormBorderStyle.FixedSingle;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        BackColor = Ground;
        ForeColor = Text_;
        Font = new Font("Segoe UI", 9.75F);

        Place(new Label { Text = Setup.App, Font = new Font("Segoe UI Semibold", 17F), AutoSize = true }, 28, 22);
        Place(new Label { Text = "Version " + Setup.Version + ": drone photos to 3D models, orthophotos and surface models.",
                          ForeColor = Dim, AutoSize = true }, 30, 62);

        Place(new Label { Text = existing ? "Updates the copy in" : "Install in", ForeColor = Dim, AutoSize = true }, 30, 104);
        folder.Text = dir;
        folder.BackColor = Raised; folder.ForeColor = Text_; folder.BorderStyle = BorderStyle.FixedSingle;
        folder.Width = existing ? 500 : 400;
        folder.ReadOnly = existing;
        Place(folder, 30, 128);
        Style(change, "Change...", Raised);
        change.Click += delegate
        {
            using (FolderBrowserDialog pick = new FolderBrowserDialog())
            {
                pick.Description = "Where to install " + Setup.App + " (a folder of its own is added)";
                if (pick.ShowDialog(this) == DialogResult.OK) folder.Text = Path.Combine(pick.SelectedPath, Setup.App);
            }
        };
        change.Visible = !existing;
        Place(change, 440, 126);

        if (ask)
        {
            Place(new Label { Text = "Keep your projects in (photos stay where they are)", ForeColor = Dim, AutoSize = true }, 30, 166);
            projects.Text = Setup.SuggestedProjects();
            projects.BackColor = Raised; projects.ForeColor = Text_; projects.BorderStyle = BorderStyle.FixedSingle;
            projects.Width = 400;
            Place(projects, 30, 190);
            Style(pick, "Change...", Raised);
            pick.Click += delegate
            {
                using (FolderBrowserDialog choose = new FolderBrowserDialog())
                {
                    choose.Description = "Where Aertak keeps its projects";
                    choose.ShowNewFolderButton = true;
                    if (choose.ShowDialog(this) == DialogResult.OK) projects.Text = choose.SelectedPath;
                }
            };
            Place(pick, 440, 188);
        }
        desktop.Text = "Add a shortcut to the desktop"; desktop.Checked = true; desktop.AutoSize = true;
        startAfter.Text = "Start " + Setup.App + " when done"; startAfter.Checked = true; startAfter.AutoSize = true;
        Place(desktop, 30, 172 + down);
        Place(startAfter, 30, 200 + down);

        bar.Width = 500; bar.Height = 8; bar.Maximum = 1000; bar.Visible = false;
        Place(bar, 30, 240 + down);
        status.AutoSize = true; status.ForeColor = Dim;
        Place(status, 30, 254 + down);

        Style(go, existing ? "Update" : "Install", Blue);
        go.Width = 130;
        go.Click += delegate { Start(); };
        Place(go, 400, 282 + down);
        Style(close, "Cancel", Raised);
        close.Click += delegate { Close(); };
        Place(close, 292, 282 + down);
        AcceptButton = go;
        if (update) Shown += delegate { Start(); };
    }

    void Place(Control c, int x, int y) { c.Location = new Point(x, y); Controls.Add(c); }

    static void Style(Button b, string text, Color colour)
    {
        b.Text = text; b.BackColor = colour; b.ForeColor = Color.White; b.FlatStyle = FlatStyle.Flat;
        b.FlatAppearance.BorderSize = 0; b.Height = 32; b.Width = 100; b.Cursor = Cursors.Hand;
        b.Font = new Font("Segoe UI Semibold", 9.75F);
    }

    void Start()
    {
        string dir = folder.Text.Trim();
        if (dir.Length < 4 || !Path.IsPathRooted(dir)) { status.Text = "Choose a folder."; return; }
        string keep = ask ? projects.Text.Trim() : null;
        if (ask && (keep.Length < 4 || !Path.IsPathRooted(keep))) { status.Text = "Choose where to keep your projects."; return; }
        if (!Setup.CloseRunning(dir, this, false)) return;
        go.Enabled = change.Enabled = pick.Enabled = close.Enabled = desktop.Enabled = startAfter.Enabled = false;
        folder.ReadOnly = projects.ReadOnly = true;
        bar.Visible = true;
        bool onDesktop = desktop.Checked;
        Thread work = new Thread(delegate ()
        {
            try
            {
                Setup.Install(self, stub, size, dir, onDesktop, keep, delegate (double part, string words)
                {
                    BeginInvoke((Action)delegate
                    {
                        bar.Value = (int)(part * 1000);
                        status.Text = words + string.Format(" {0:0}%", part * 100);
                    });
                });
                BeginInvoke((Action)delegate { Done(dir); });
            }
            catch (Exception e)
            {
                BeginInvoke((Action)delegate
                {
                    status.Text = e.Message;
                    status.ForeColor = Color.FromArgb(0xff, 0x8a, 0x8a);
                    go.Enabled = close.Enabled = true;
                    go.Text = "Try again";
                });
            }
        });
        work.IsBackground = true;
        work.Start();
    }

    void Done(string dir)
    {
        bar.Value = 1000;
        if (startAfter.Checked)
        {
            Setup.StartAsUser(dir);
            Close();
            return;
        }
        status.Text = Setup.App + " is installed. Start it from the desktop or the Start menu.";
        close.Text = "Close";
        close.Enabled = true;
        go.Visible = false;
    }
}
