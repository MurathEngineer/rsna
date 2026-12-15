using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("MR4I AI & RTX GPU Motoru")]
[assembly: AssemblyDescription("SUBU YAZEM / Nitro 5 Arka Plan AI ve RTX GPU Destek Motoru")]
[assembly: AssemblyCompany("GMM Engineering / SUBU")]
[assembly: AssemblyProduct("MR4I Klinik AI Motoru")]
[assembly: AssemblyCopyright("Copyright (c) GMM Engineering / SUBU")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

namespace MR4ITray
{
    internal enum EngineVisualState
    {
        Stopped,
        Starting,
        OnlinePrimary,
        OnlineLocalFallback,
        Error
    }

    internal sealed class TrayConfig
    {
        public string Role { get; set; }
        public string RepoDir { get; set; }
        public string YazemTailscaleIp { get; set; }
        public int Port { get; set; }
        public bool EnableTunnel { get; set; }
    }

    internal sealed class ChildProcessJob : IDisposable
    {
        private IntPtr _handle;

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern IntPtr CreateJobObject(IntPtr lpJobAttributes, string lpName);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool SetInformationJobObject(
            IntPtr hJob,
            int infoType,
            IntPtr lpJobObjectInfo,
            uint cbJobObjectInfoLength);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool CloseHandle(IntPtr hObject);

        [StructLayout(LayoutKind.Sequential)]
        private struct JOBOBJECT_BASIC_LIMIT_INFORMATION
        {
            public long PerProcessUserTimeLimit;
            public long PerJobUserTimeLimit;
            public uint LimitFlags;
            public UIntPtr MinimumWorkingSetSize;
            public UIntPtr MaximumWorkingSetSize;
            public uint ActiveProcessLimit;
            public UIntPtr Affinity;
            public uint PriorityClass;
            public uint SchedulingClass;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct IO_COUNTERS
        {
            public ulong ReadOperationCount;
            public ulong WriteOperationCount;
            public ulong OtherOperationCount;
            public ulong ReadTransferCount;
            public ulong WriteTransferCount;
            public ulong OtherTransferCount;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        {
            public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
            public IO_COUNTERS IoInfo;
            public UIntPtr ProcessMemoryLimit;
            public UIntPtr JobMemoryLimit;
            public UIntPtr PeakProcessMemoryUsed;
            public UIntPtr PeakJobMemoryUsed;
        }

        private const int JobObjectExtendedLimitInformation = 9;
        private const uint JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000;

        public ChildProcessJob()
        {
            try
            {
                _handle = CreateJobObject(IntPtr.Zero, null);
                if (_handle == IntPtr.Zero) return;

                JOBOBJECT_EXTENDED_LIMIT_INFORMATION info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

                int length = Marshal.SizeOf(typeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION));
                IntPtr ptr = Marshal.AllocHGlobal(length);
                try
                {
                    Marshal.StructureToPtr(info, ptr, false);
                    SetInformationJobObject(_handle, JobObjectExtendedLimitInformation, ptr, (uint)length);
                }
                finally
                {
                    Marshal.FreeHGlobal(ptr);
                }
            }
            catch
            {
                _handle = IntPtr.Zero;
            }
        }

        public void AddProcess(Process proc)
        {
            if (_handle == IntPtr.Zero || proc == null) return;
            try
            {
                AssignProcessToJobObject(_handle, proc.Handle);
            }
            catch
            {
                // Nested job restrictions on older Windows or already exited process
            }
        }

        public void Dispose()
        {
            if (_handle != IntPtr.Zero)
            {
                try { CloseHandle(_handle); } catch { }
                _handle = IntPtr.Zero;
            }
        }
    }

    internal sealed class TrayMainForm : Form
    {
        private const string StartupRegPath = @"Software\Microsoft\Windows\CurrentVersion\Run";
        private const string StartupRegName = "MR4I_AI_Motoru";
        private const string PortalUrl = "https://gmmengineering.com/poweredby/subu/";
        private const int MaxLogLines = 650;

        [DllImport("user32.dll", CharSet = CharSet.Auto)]
        private static extern bool DestroyIcon(IntPtr handle);

        private readonly string _role;
        private readonly string _repoDir;
        private readonly string _yazemIp;
        private readonly int _port;
        private readonly bool _enableTunnel;
        private readonly bool _startMinimized;
        private readonly string _logDir;
        private readonly string _logFile;
        private readonly string _myTailscaleIp;
        private readonly EventWaitHandle _showEvent;
        private readonly ChildProcessJob _childJob;

        private NotifyIcon _trayIcon;
        private ContextMenuStrip _trayMenu;
        private ToolStripMenuItem _miStatusHeader;
        private ToolStripMenuItem _miToggleWindow;
        private ToolStripMenuItem _miOpenLocal;
        private ToolStripMenuItem _miOpenPortal;
        private ToolStripMenuItem _miOpenYazem;
        private ToolStripMenuItem _miRestart;
        private ToolStripMenuItem _miStopStart;
        private ToolStripMenuItem _miAutoStart;
        private ToolStripMenuItem _miOpenLogs;
        private ToolStripMenuItem _miTaskManager;
        private ToolStripMenuItem _miExit;

        private Label _lblTitle;
        private Label _lblBadge;
        private Label _lblMeta;
        private Label _lblHealthDetail;
        private RichTextBox _rtbLog;
        private Button _btnOpenLocal;
        private Button _btnOpenPortal;
        private Button _btnRestart;
        private Button _btnStopStart;
        private Button _btnClearLog;
        private Button _btnHideToTray;

        private Icon _iconStopped;
        private Icon _iconStarting;
        private Icon _iconGreen;
        private Icon _iconBlue;
        private Icon _iconRed;

        private readonly object _procLock = new object();
        private readonly object _logFileLock = new object();
        private Process _uvicornProc;
        private Process _tunnelProc;
        private volatile bool _exiting = false;
        private volatile bool _engineDesiredRunning = true;
        private volatile bool _balloonShown = false;
        private volatile EngineVisualState _visualState = EngineVisualState.Starting;

        private Thread _uvicornThread;
        private Thread _tunnelThread;
        private Thread _healthThread;
        private Thread _showListenerThread;

        private string _lastTunnelState = "Beklemede";
        private int _currentUvicornPid = 0;
        private bool _initialHiddenDone = false;

        public TrayMainForm(
            string role,
            string repoDir,
            string yazemIp,
            int port,
            bool enableTunnel,
            bool startMinimized,
            EventWaitHandle showEvent)
        {
            _role = role;
            _repoDir = repoDir;
            _yazemIp = yazemIp;
            _port = port;
            _enableTunnel = enableTunnel;
            _startMinimized = startMinimized;
            _showEvent = showEvent;
            _childJob = new ChildProcessJob();

            string localApp = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            _logDir = Path.Combine(Path.Combine(localApp, "MR4I"), "logs");
            try { Directory.CreateDirectory(_logDir); } catch { }
            _logFile = Path.Combine(_logDir, "mr4i_motor.log");

            _myTailscaleIp = DetectTailscaleIp();

            BuildIcons();
            BuildWindowUI();
            BuildTrayIcon();
            SyncAutoStartCheckbox();
            ApplyVisualState(EngineVisualState.Starting, "Motor baslatiliyor...", "FastAPI + PyTorch yukleniyor...");

            StartBackgroundThreads();
        }

        private bool IsYazemWorker
        {
            get { return string.Equals(_role, "YazemWorker", StringComparison.OrdinalIgnoreCase); }
        }

        private string LocalApiUrl
        {
            get { return string.Format("http://127.0.0.1:{0}", _port); }
        }

        private string YazemWorkerUrl
        {
            get { return string.Format("http://{0}:{1}", _yazemIp, _port); }
        }

        protected override void SetVisibleCore(bool value)
        {
            if (_startMinimized && !_initialHiddenDone && value)
            {
                _initialHiddenDone = true;
                base.SetVisibleCore(false);
                CreateHandle();
                return;
            }
            base.SetVisibleCore(value);
        }

        private void BuildIcons()
        {
            _iconGreen = CreateStatusIcon(Color.FromArgb(16, 185, 129), IsYazemWorker ? "G" : "M");
            _iconBlue = CreateStatusIcon(Color.FromArgb(56, 189, 248), "M");
            _iconStarting = CreateStatusIcon(Color.FromArgb(245, 158, 11), "M");
            _iconRed = CreateStatusIcon(Color.FromArgb(239, 68, 68), "!");
            _iconStopped = CreateStatusIcon(Color.FromArgb(100, 116, 139), "M");
        }

        private static Icon CreateStatusIcon(Color badgeColor, string letter)
        {
            using (Bitmap bmp = new Bitmap(32, 32))
            using (Graphics g = Graphics.FromImage(bmp))
            {
                g.SmoothingMode = SmoothingMode.AntiAlias;
                g.Clear(Color.Transparent);

                using (SolidBrush bg = new SolidBrush(Color.FromArgb(15, 23, 42)))
                {
                    g.FillEllipse(bg, 1, 1, 30, 30);
                }
                using (Pen border = new Pen(badgeColor, 2.5f))
                {
                    g.DrawEllipse(border, 2, 2, 28, 28);
                }
                using (Font f = new Font("Segoe UI", 13.5f, FontStyle.Bold, GraphicsUnit.Pixel))
                using (SolidBrush textBrush = new SolidBrush(Color.White))
                using (StringFormat sf = new StringFormat())
                {
                    sf.Alignment = StringAlignment.Center;
                    sf.LineAlignment = StringAlignment.Center;
                    g.DrawString(letter, f, textBrush, new RectangleF(0, 1, 32, 30), sf);
                }
                using (SolidBrush dot = new SolidBrush(badgeColor))
                {
                    g.FillEllipse(dot, 21, 21, 9, 9);
                }

                IntPtr hIcon = bmp.GetHicon();
                try
                {
                    using (Icon tmp = Icon.FromHandle(hIcon))
                    {
                        return (Icon)tmp.Clone();
                    }
                }
                finally
                {
                    DestroyIcon(hIcon);
                }
            }
        }

        private void BuildWindowUI()
        {
            string roleTitle = IsYazemWorker
                ? "SUBU YAZEM — Arka Plan RTX GPU Destek Motoru"
                : "Acer Nitro 5 — MR4I AI Motoru (Otomatik RTX GPU Offload)";

            Text = roleTitle;
            Icon = _iconStarting;
            Size = new Size(880, 560);
            MinimumSize = new Size(700, 420);
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Color.FromArgb(15, 23, 42);
            ForeColor = Color.FromArgb(226, 232, 240);
            Font = new Font("Segoe UI", 9.5f);

            Panel headerPanel = new Panel();
            headerPanel.Dock = DockStyle.Top;
            headerPanel.Height = 96;
            headerPanel.BackColor = Color.FromArgb(30, 41, 59);
            headerPanel.Padding = new Padding(14, 10, 14, 10);

            _lblTitle = new Label();
            _lblTitle.Text = roleTitle;
            _lblTitle.Font = new Font("Segoe UI", 12.0f, FontStyle.Bold);
            _lblTitle.ForeColor = Color.White;
            _lblTitle.AutoSize = true;
            _lblTitle.Location = new Point(14, 10);

            _lblBadge = new Label();
            _lblBadge.Text = "BASLATILIYOR";
            _lblBadge.Font = new Font("Segoe UI", 8.5f, FontStyle.Bold);
            _lblBadge.BackColor = Color.FromArgb(245, 158, 11);
            _lblBadge.ForeColor = Color.FromArgb(15, 23, 42);
            _lblBadge.AutoSize = true;
            _lblBadge.Padding = new Padding(8, 3, 8, 3);
            _lblBadge.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            _lblBadge.Location = new Point(720, 12);

            _lblMeta = new Label();
            _lblMeta.Font = new Font("Segoe UI", 8.8f);
            _lblMeta.ForeColor = Color.FromArgb(148, 163, 184);
            _lblMeta.AutoSize = true;
            _lblMeta.Location = new Point(14, 38);
            _lblMeta.Text = string.Format(
                "Rol: {0}  |  Bilgisayar: {1}  |  Tailscale: {2}  |  Port: {3}",
                _role,
                Environment.MachineName,
                string.IsNullOrEmpty(_myTailscaleIp) ? "Kapali/Yok" : _myTailscaleIp,
                _port);

            _lblHealthDetail = new Label();
            _lblHealthDetail.Font = new Font("Segoe UI", 9.0f, FontStyle.Bold);
            _lblHealthDetail.ForeColor = Color.FromArgb(125, 211, 252);
            _lblHealthDetail.AutoSize = true;
            _lblHealthDetail.Location = new Point(14, 64);
            _lblHealthDetail.Text = "Durum kontrol ediliyor...";

            headerPanel.Controls.Add(_lblTitle);
            headerPanel.Controls.Add(_lblBadge);
            headerPanel.Controls.Add(_lblMeta);
            headerPanel.Controls.Add(_lblHealthDetail);

            Panel toolbarPanel = new Panel();
            toolbarPanel.Dock = DockStyle.Bottom;
            toolbarPanel.Height = 52;
            toolbarPanel.BackColor = Color.FromArgb(30, 41, 59);
            toolbarPanel.Padding = new Padding(10, 9, 10, 9);

            FlowLayoutPanel flow = new FlowLayoutPanel();
            flow.Dock = DockStyle.Fill;
            flow.FlowDirection = FlowDirection.LeftToRight;
            flow.WrapContents = false;

            _btnOpenLocal = MakeButton("Lokal Panel (:8000)", Color.FromArgb(37, 99, 235));
            _btnOpenLocal.Click += delegate { OpenUrl(LocalApiUrl); };

            _btnOpenPortal = MakeButton("Canli Portal", Color.FromArgb(14, 116, 144));
            _btnOpenPortal.Click += delegate { OpenUrl(PortalUrl); };

            _btnRestart = MakeButton("Yeniden Baslat", Color.FromArgb(217, 119, 6));
            _btnRestart.Click += delegate { RestartEngineAsync(); };

            _btnStopStart = MakeButton("Motoru Durdur", Color.FromArgb(185, 28, 28));
            _btnStopStart.Click += delegate { ToggleStopStartAsync(); };

            _btnClearLog = MakeButton("Log Temizle", Color.FromArgb(71, 85, 105));
            _btnClearLog.Click += delegate { _rtbLog.Clear(); };

            _btnHideToTray = MakeButton("Tepsiye Kucult", Color.FromArgb(51, 65, 85));
            _btnHideToTray.Click += delegate { HideToTray(); };

            flow.Controls.Add(_btnOpenLocal);
            flow.Controls.Add(_btnOpenPortal);
            flow.Controls.Add(_btnRestart);
            flow.Controls.Add(_btnStopStart);
            flow.Controls.Add(_btnClearLog);
            flow.Controls.Add(_btnHideToTray);
            toolbarPanel.Controls.Add(flow);

            _rtbLog = new RichTextBox();
            _rtbLog.Dock = DockStyle.Fill;
            _rtbLog.ReadOnly = true;
            _rtbLog.BorderStyle = BorderStyle.None;
            _rtbLog.BackColor = Color.FromArgb(10, 15, 28);
            _rtbLog.ForeColor = Color.FromArgb(226, 232, 240);
            _rtbLog.Font = new Font("Consolas", 9.5f);
            _rtbLog.WordWrap = false;
            _rtbLog.ScrollBars = RichTextBoxScrollBars.Both;

            Controls.Add(_rtbLog);
            Controls.Add(headerPanel);
            Controls.Add(toolbarPanel);

            Resize += delegate
            {
                if (WindowState == FormWindowState.Minimized)
                {
                    HideToTray();
                }
                else
                {
                    _lblBadge.Left = Math.Max(460, ClientSize.Width - _lblBadge.Width - 16);
                }
            };

            FormClosing += delegate(object sender, FormClosingEventArgs e)
            {
                if (!_exiting && e.CloseReason == CloseReason.UserClosing)
                {
                    e.Cancel = true;
                    HideToTray();
                    return;
                }
                if (!_exiting)
                {
                    _exiting = true;
                    _engineDesiredRunning = false;
                    try { StopChildProcesses(true); } catch { }
                    try { _childJob.Dispose(); } catch { }
                    if (_trayIcon != null)
                    {
                        _trayIcon.Visible = false;
                    }
                }
            };
        }

        private static Button MakeButton(string text, Color bg)
        {
            Button b = new Button();
            b.Text = text;
            b.AutoSize = true;
            b.Height = 32;
            b.FlatStyle = FlatStyle.Flat;
            b.FlatAppearance.BorderSize = 0;
            b.BackColor = bg;
            b.ForeColor = Color.White;
            b.Font = new Font("Segoe UI", 8.8f, FontStyle.Bold);
            b.Padding = new Padding(10, 0, 10, 0);
            b.Margin = new Padding(0, 0, 8, 0);
            b.Cursor = Cursors.Hand;
            return b;
        }

        private void BuildTrayIcon()
        {
            _trayMenu = new ContextMenuStrip();

            _miStatusHeader = new ToolStripMenuItem("MR4I Motoru — Baslatiliyor...");
            _miStatusHeader.Enabled = false;
            _miStatusHeader.Font = new Font("Segoe UI", 9.0f, FontStyle.Bold);

            _miToggleWindow = new ToolStripMenuItem("Durum && Canli Log Penceresini Goster");
            _miToggleWindow.Font = new Font("Segoe UI", 9.0f, FontStyle.Bold);
            _miToggleWindow.Click += delegate { ToggleMainWindow(); };

            _miOpenLocal = new ToolStripMenuItem(string.Format("Lokal Web Panelini Ac (127.0.0.1:{0})", _port));
            _miOpenLocal.Click += delegate { OpenUrl(LocalApiUrl); };

            _miOpenPortal = new ToolStripMenuItem("Canli Portali Ac (gmmengineering.com/poweredby/subu/)");
            _miOpenPortal.Click += delegate { OpenUrl(PortalUrl); };

            _miOpenYazem = new ToolStripMenuItem(string.Format("YAZEM RTX Panelini Ac ({0}:{1})", _yazemIp, _port));
            _miOpenYazem.Click += delegate { OpenUrl(YazemWorkerUrl); };
            _miOpenYazem.Visible = !IsYazemWorker;

            _miRestart = new ToolStripMenuItem("Motoru Yeniden Baslat");
            _miRestart.Click += delegate { RestartEngineAsync(); };

            _miStopStart = new ToolStripMenuItem("Motoru Durdur");
            _miStopStart.Click += delegate { ToggleStopStartAsync(); };

            _miAutoStart = new ToolStripMenuItem("Windows Baslangicinda Otomatik Baslat");
            _miAutoStart.CheckOnClick = true;
            _miAutoStart.Click += delegate { SetAutoStart(_miAutoStart.Checked); };

            _miOpenLogs = new ToolStripMenuItem("Log Klasorunu Ac");
            _miOpenLogs.Click += delegate
            {
                try { Process.Start("explorer.exe", _logDir); } catch { }
            };

            _miTaskManager = new ToolStripMenuItem("Gorev Yoneticisini Ac (Task Manager)");
            _miTaskManager.Click += delegate
            {
                try { Process.Start("taskmgr.exe"); } catch { }
            };

            _miExit = new ToolStripMenuItem("Cikis (Motoru Kapat)");
            _miExit.Click += delegate { ExitCompletely(); };

            _trayMenu.Items.Add(_miStatusHeader);
            _trayMenu.Items.Add(new ToolStripSeparator());
            _trayMenu.Items.Add(_miToggleWindow);
            _trayMenu.Items.Add(_miOpenLocal);
            _trayMenu.Items.Add(_miOpenPortal);
            if (!IsYazemWorker)
            {
                _trayMenu.Items.Add(_miOpenYazem);
            }
            _trayMenu.Items.Add(new ToolStripSeparator());
            _trayMenu.Items.Add(_miRestart);
            _trayMenu.Items.Add(_miStopStart);
            _trayMenu.Items.Add(new ToolStripSeparator());
            _trayMenu.Items.Add(_miAutoStart);
            _trayMenu.Items.Add(_miOpenLogs);
            _trayMenu.Items.Add(_miTaskManager);
            _trayMenu.Items.Add(new ToolStripSeparator());
            _trayMenu.Items.Add(_miExit);

            _trayIcon = new NotifyIcon();
            _trayIcon.Icon = _iconStarting;
            _trayIcon.Text = SafeTooltip(IsYazemWorker
                ? "MR4I YAZEM RTX GPU — Baslatiliyor"
                : "MR4I Nitro 5 AI — Baslatiliyor");
            _trayIcon.ContextMenuStrip = _trayMenu;
            _trayIcon.Visible = true;
            _trayIcon.DoubleClick += delegate { ToggleMainWindow(); };
        }

        private static string SafeTooltip(string text)
        {
            if (string.IsNullOrEmpty(text)) return "MR4I AI Motoru";
            if (text.Length <= 63) return text;
            return text.Substring(0, 60) + "...";
        }

        private void SyncAutoStartCheckbox()
        {
            try
            {
                using (RegistryKey key = Registry.CurrentUser.OpenSubKey(StartupRegPath, false))
                {
                    object val = key != null ? key.GetValue(StartupRegName) : null;
                    _miAutoStart.Checked = (val != null && !string.IsNullOrEmpty(val.ToString()));
                }
            }
            catch
            {
                _miAutoStart.Checked = false;
            }
        }

        private void SetAutoStart(bool enabled)
        {
            try
            {
                using (RegistryKey key = Registry.CurrentUser.OpenSubKey(StartupRegPath, true))
                {
                    if (key == null) return;
                    if (enabled)
                    {
                        string exePath = Assembly.GetExecutingAssembly().Location;
                        key.SetValue(StartupRegName, string.Format("\"{0}\" --startup", exePath));
                        AppendLog("SYSTEM", "Windows otomatik baslangic AKTIF edildi (Task Manager -> Baslangic).");
                    }
                    else
                    {
                        key.DeleteValue(StartupRegName, false);
                        AppendLog("SYSTEM", "Windows otomatik baslangic kapatildi.");
                    }
                }
            }
            catch (Exception ex)
            {
                AppendLog("ERROR", "Baslangic ayari guncellenemedi: " + ex.Message);
                SyncAutoStartCheckbox();
            }
        }

        private void ShowMainWindow()
        {
            if (InvokeRequired)
            {
                try { BeginInvoke(new Action(ShowMainWindow)); } catch { }
                return;
            }
            Show();
            WindowState = FormWindowState.Normal;
            ShowInTaskbar = true;
            Activate();
            BringToFront();
            _lblBadge.Left = Math.Max(460, ClientSize.Width - _lblBadge.Width - 16);
            _miToggleWindow.Text = "Durum && Canli Log Penceresini Gizle";
        }

        private void HideToTray()
        {
            if (InvokeRequired)
            {
                try { BeginInvoke(new Action(HideToTray)); } catch { }
                return;
            }
            ShowInTaskbar = false;
            Hide();
            _miToggleWindow.Text = "Durum && Canli Log Penceresini Goster";
        }

        private void ToggleMainWindow()
        {
            if (Visible && WindowState != FormWindowState.Minimized)
            {
                HideToTray();
            }
            else
            {
                ShowMainWindow();
            }
        }

        private void ApplyVisualState(EngineVisualState state, string shortTooltip, string detailLine)
        {
            _visualState = state;
            if (InvokeRequired)
            {
                try
                {
                    BeginInvoke(new Action(delegate
                    {
                        ApplyVisualStateUI(state, shortTooltip, detailLine);
                    }));
                }
                catch { }
                return;
            }
            ApplyVisualStateUI(state, shortTooltip, detailLine);
        }

        private void ApplyVisualStateUI(EngineVisualState state, string shortTooltip, string detailLine)
        {
            Icon ic = _iconStarting;
            string badgeText = "BASLATILIYOR";
            Color badgeColor = Color.FromArgb(245, 158, 11);

            if (state == EngineVisualState.OnlinePrimary)
            {
                ic = _iconGreen;
                badgeText = IsYazemWorker ? "RTX GPU AKTIF" : "YAZEM RTX BAGLI";
                badgeColor = Color.FromArgb(16, 185, 129);
            }
            else if (state == EngineVisualState.OnlineLocalFallback)
            {
                ic = _iconBlue;
                badgeText = "YEREL CPU AKTIF";
                badgeColor = Color.FromArgb(56, 189, 248);
            }
            else if (state == EngineVisualState.Stopped)
            {
                ic = _iconStopped;
                badgeText = "DURDURULDU";
                badgeColor = Color.FromArgb(148, 163, 184);
            }
            else if (state == EngineVisualState.Error)
            {
                ic = _iconRed;
                badgeText = "HATA / BEKLEMEDE";
                badgeColor = Color.FromArgb(239, 68, 68);
            }

            if (_trayIcon != null)
            {
                _trayIcon.Icon = ic;
                _trayIcon.Text = SafeTooltip(shortTooltip);
            }
            Icon = ic;
            _lblBadge.Text = badgeText;
            _lblBadge.BackColor = badgeColor;
            _lblBadge.Left = Math.Max(460, ClientSize.Width - _lblBadge.Width - 16);
            _lblHealthDetail.Text = detailLine;
            _miStatusHeader.Text = shortTooltip;

            bool desired = _engineDesiredRunning;
            _btnStopStart.Text = desired ? "Motoru Durdur" : "Motoru Baslat";
            _btnStopStart.BackColor = desired ? Color.FromArgb(185, 28, 28) : Color.FromArgb(22, 163, 74);
            _miStopStart.Text = desired ? "Motoru Durdur" : "Motoru Baslat";
        }

        private void AppendLog(string tag, string message)
        {
            if (message == null) return;
            string line = string.Format("[{0}] [{1}] {2}", DateTime.Now.ToString("HH:mm:ss"), tag, message);

            try
            {
                lock (_logFileLock)
                {
                    if (File.Exists(_logFile))
                    {
                        FileInfo fi = new FileInfo(_logFile);
                        if (fi.Length > 3 * 1024 * 1024)
                        {
                            string bak = _logFile + ".old";
                            if (File.Exists(bak)) File.Delete(bak);
                            File.Move(_logFile, bak);
                        }
                    }
                    File.AppendAllText(_logFile, line + Environment.NewLine, Encoding.UTF8);
                }
            }
            catch { }

            if (_exiting || IsDisposed) return;

            try
            {
                if (IsHandleCreated)
                {
                    BeginInvoke(new Action(delegate
                    {
                        if (IsDisposed || _rtbLog.IsDisposed) return;

                        Color c = Color.FromArgb(226, 232, 240);
                        if (tag == "ERROR") c = Color.FromArgb(248, 113, 113);
                        else if (tag == "WARN") c = Color.FromArgb(251, 191, 36);
                        else if (tag == "SYSTEM") c = Color.FromArgb(52, 211, 153);
                        else if (tag == "TUNNEL") c = Color.FromArgb(125, 211, 252);

                        _rtbLog.SelectionStart = _rtbLog.TextLength;
                        _rtbLog.SelectionLength = 0;
                        _rtbLog.SelectionColor = c;
                        _rtbLog.AppendText(line + Environment.NewLine);

                        if (_rtbLog.Lines.Length > MaxLogLines)
                        {
                            int cutIdx = _rtbLog.GetFirstCharIndexFromLine(120);
                            if (cutIdx > 0)
                            {
                                _rtbLog.Select(0, cutIdx);
                                _rtbLog.ReadOnly = false;
                                _rtbLog.SelectedText = string.Empty;
                                _rtbLog.ReadOnly = true;
                            }
                        }
                        _rtbLog.SelectionStart = _rtbLog.TextLength;
                        _rtbLog.ScrollToCaret();
                    }));
                }
            }
            catch { }
        }

        private void StartBackgroundThreads()
        {
            AppendLog("SYSTEM", "========================================================================");
            AppendLog("SYSTEM", string.Format("MR4I Sistem Tepsisi Motoru Baslatildi | Rol: {0} | Port: {1}", _role, _port));
            AppendLog("SYSTEM", string.Format("Repo: {0} | Tailscale IP: {1}", _repoDir, string.IsNullOrEmpty(_myTailscaleIp) ? "-" : _myTailscaleIp));
            AppendLog("SYSTEM", "========================================================================");

            _uvicornThread = new Thread(UvicornSupervisorLoop);
            _uvicornThread.IsBackground = true;
            _uvicornThread.Name = "UvicornSupervisor";
            _uvicornThread.Start();

            if (_enableTunnel)
            {
                _tunnelThread = new Thread(TunnelSupervisorLoop);
                _tunnelThread.IsBackground = true;
                _tunnelThread.Name = "TunnelSupervisor";
                _tunnelThread.Start();
            }

            _healthThread = new Thread(HealthPollLoop);
            _healthThread.IsBackground = true;
            _healthThread.Name = "HealthPoller";
            _healthThread.Start();

            if (_showEvent != null)
            {
                _showListenerThread = new Thread(ShowEventListenerLoop);
                _showListenerThread.IsBackground = true;
                _showListenerThread.Name = "ShowEventListener";
                _showListenerThread.Start();
            }
        }

        private void ShowEventListenerLoop()
        {
            while (!_exiting)
            {
                try
                {
                    if (_showEvent.WaitOne(1000))
                    {
                        if (!_exiting)
                        {
                            ShowMainWindow();
                        }
                    }
                }
                catch
                {
                    Thread.Sleep(500);
                }
            }
        }

        private void UvicornSupervisorLoop()
        {
            while (!_exiting)
            {
                if (!_engineDesiredRunning)
                {
                    Thread.Sleep(500);
                    continue;
                }

                string pythonExe = FindVenvPython();
                if (string.IsNullOrEmpty(pythonExe))
                {
                    ApplyVisualState(EngineVisualState.Error, "MR4I HATA — Python venv yok", "rsna_w13_venv bulunamadi! Once 0_Kurulum_Yerel_Venv.bat calistirin.");
                    AppendLog("ERROR", "rsna_w13_venv bulunamadi! 15 saniye sonra tekrar kontrol edilecek...");
                    SleepInterruptible(15000);
                    continue;
                }

                string srcDir = Path.Combine(_repoDir, "src");
                if (!Directory.Exists(srcDir))
                {
                    ApplyVisualState(EngineVisualState.Error, "MR4I HATA — Repo bulunamadi", "RSNA src klasoru bulunamadi: " + srcDir);
                    AppendLog("ERROR", "Repo src dizini bulunamadi: " + srcDir);
                    SleepInterruptible(15000);
                    continue;
                }

                KillPortListeners(_port);

                string bindHost = IsYazemWorker ? "0.0.0.0" : "127.0.0.1";
                string args = string.Format("-m uvicorn rsna_w13.deploy.app:app --host {0} --port {1}", bindHost, _port);

                AppendLog("SYSTEM", string.Format("Uvicorn baslatiliyor -> http://{0}:{1} ({2})", bindHost, _port, pythonExe));
                ApplyVisualState(EngineVisualState.Starting,
                    IsYazemWorker ? "MR4I YAZEM — Baslatiliyor..." : "MR4I Nitro 5 — Baslatiliyor...",
                    string.Format("FastAPI + PyTorch baslatiliyor (http://{0}:{1})...", bindHost, _port));

                Process proc = null;
                try
                {
                    ProcessStartInfo psi = new ProcessStartInfo();
                    psi.FileName = pythonExe;
                    psi.Arguments = args;
                    psi.WorkingDirectory = _repoDir;
                    psi.UseShellExecute = false;
                    psi.CreateNoWindow = true;
                    psi.RedirectStandardOutput = true;
                    psi.RedirectStandardError = true;
                    psi.StandardOutputEncoding = Encoding.UTF8;
                    psi.StandardErrorEncoding = Encoding.UTF8;

                    psi.EnvironmentVariables["PYTHONPATH"] = srcDir;
                    psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
                    psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
                    psi.EnvironmentVariables["RSNA_BIND_HOST"] = bindHost;

                    if (IsYazemWorker)
                    {
                        psi.EnvironmentVariables["RSNA_GPU_WORKER_URL"] = "";
                    }
                    else
                    {
                        string existingWorker = Environment.GetEnvironmentVariable("RSNA_GPU_WORKER_URL", EnvironmentVariableTarget.User);
                        if (string.IsNullOrEmpty(existingWorker))
                        {
                            existingWorker = YazemWorkerUrl;
                        }
                        psi.EnvironmentVariables["RSNA_GPU_WORKER_URL"] = existingWorker;
                        psi.EnvironmentVariables["OPENBLAS_NUM_THREADS"] = "2";
                        psi.EnvironmentVariables["OMP_NUM_THREADS"] = "2";
                        psi.EnvironmentVariables["MKL_NUM_THREADS"] = "2";
                    }

                    proc = new Process();
                    proc.StartInfo = psi;
                    proc.EnableRaisingEvents = true;
                    proc.OutputDataReceived += delegate(object s, DataReceivedEventArgs e)
                    {
                        if (!string.IsNullOrEmpty(e.Data)) AppendLog("API", e.Data);
                    };
                    proc.ErrorDataReceived += delegate(object s, DataReceivedEventArgs e)
                    {
                        if (!string.IsNullOrEmpty(e.Data))
                        {
                            string tag = e.Data.IndexOf("ERROR", StringComparison.OrdinalIgnoreCase) >= 0 ? "ERROR" : "API";
                            AppendLog(tag, e.Data);
                        }
                    };

                    proc.Start();
                    _childJob.AddProcess(proc);
                    proc.BeginOutputReadLine();
                    proc.BeginErrorReadLine();

                    lock (_procLock)
                    {
                        _uvicornProc = proc;
                        _currentUvicornPid = proc.Id;
                    }

                    proc.WaitForExit();
                    int code = proc.ExitCode;

                    lock (_procLock)
                    {
                        if (_uvicornProc == proc) _uvicornProc = null;
                        _currentUvicornPid = 0;
                    }

                    if (!_exiting && _engineDesiredRunning)
                    {
                        AppendLog("WARN", string.Format("Uvicorn durdu (exit={0}). 5 saniye sonra otomatik yeniden baslatilacak...", code));
                        ApplyVisualState(EngineVisualState.Starting, "MR4I — Yeniden baslatiliyor...", "Uvicorn yeniden baslatiliyor (5 sn)...");
                        SleepInterruptible(5000);
                    }
                }
                catch (Exception ex)
                {
                    AppendLog("ERROR", "Uvicorn baslatma hatasi: " + ex.Message);
                    ApplyVisualState(EngineVisualState.Error, "MR4I HATA — Uvicorn", "Hata: " + ex.Message);
                    SleepInterruptible(8000);
                }
                finally
                {
                    if (proc != null)
                    {
                        try { proc.Dispose(); } catch { }
                    }
                }
            }
        }

        private void TunnelSupervisorLoop()
        {
            while (!_exiting)
            {
                if (!_engineDesiredRunning)
                {
                    _lastTunnelState = "Durduruldu";
                    Thread.Sleep(1000);
                    continue;
                }

                string tokenFile = FindTunnelTokenFile();
                string cfExe = FindCloudflaredExe();

                if (string.IsNullOrEmpty(tokenFile) || string.IsNullOrEmpty(cfExe))
                {
                    _lastTunnelState = string.IsNullOrEmpty(tokenFile) ? "Token yok (Opsiyonel)" : "cloudflared yok";
                    SleepInterruptible(30000);
                    continue;
                }

                if (IsExternalProcessRunning("cloudflared"))
                {
                    _lastTunnelState = "Aktif (Harici)";
                    SleepInterruptible(15000);
                    continue;
                }

                if (!HasInternetConnectivity())
                {
                    _lastTunnelState = "Cevrimdisi (Bekleniyor)";
                    SleepInterruptible(10000);
                    continue;
                }

                string token = "";
                try
                {
                    string[] lines = File.ReadAllLines(tokenFile, Encoding.UTF8);
                    if (lines.Length > 0) token = lines[0].Trim();
                }
                catch { }

                if (string.IsNullOrEmpty(token))
                {
                    _lastTunnelState = "Token bos";
                    SleepInterruptible(30000);
                    continue;
                }

                AppendLog("TUNNEL", "Cloudflare Tunnel baglaniyor (subu-api.gmmengineering.com)...");
                _lastTunnelState = "Baglaniyor...";

                Process proc = null;
                try
                {
                    ProcessStartInfo psi = new ProcessStartInfo();
                    psi.FileName = cfExe;
                    psi.Arguments = string.Format("tunnel run --token \"{0}\"", token);
                    psi.WorkingDirectory = _repoDir;
                    psi.UseShellExecute = false;
                    psi.CreateNoWindow = true;
                    psi.RedirectStandardOutput = true;
                    psi.RedirectStandardError = true;
                    psi.StandardOutputEncoding = Encoding.UTF8;
                    psi.StandardErrorEncoding = Encoding.UTF8;

                    proc = new Process();
                    proc.StartInfo = psi;
                    proc.OutputDataReceived += delegate(object s, DataReceivedEventArgs e)
                    {
                        if (!string.IsNullOrEmpty(e.Data)) HandleTunnelLine(e.Data);
                    };
                    proc.ErrorDataReceived += delegate(object s, DataReceivedEventArgs e)
                    {
                        if (!string.IsNullOrEmpty(e.Data)) HandleTunnelLine(e.Data);
                    };

                    proc.Start();
                    _childJob.AddProcess(proc);
                    proc.BeginOutputReadLine();
                    proc.BeginErrorReadLine();

                    lock (_procLock) { _tunnelProc = proc; }
                    _lastTunnelState = "Aktif";

                    proc.WaitForExit();

                    lock (_procLock)
                    {
                        if (_tunnelProc == proc) _tunnelProc = null;
                    }

                    if (!_exiting && _engineDesiredRunning)
                    {
                        _lastTunnelState = "Yeniden baglaniyor...";
                        AppendLog("WARN", "Cloudflare Tunnel durdu. 10 saniye sonra yeniden baglanilacak...");
                        SleepInterruptible(10000);
                    }
                }
                catch (Exception ex)
                {
                    _lastTunnelState = "Hata";
                    AppendLog("ERROR", "Tunnel hatasi: " + ex.Message);
                    SleepInterruptible(15000);
                }
                finally
                {
                    if (proc != null)
                    {
                        try { proc.Dispose(); } catch { }
                    }
                }
            }
        }

        private void HandleTunnelLine(string line)
        {
            if (line.IndexOf("Registered tunnel connection", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                _lastTunnelState = "Bagli (subu-api)";
                AppendLog("TUNNEL", "Cloudflare Tunnel baglandi: " + line);
            }
            else if (line.IndexOf("ERR", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                AppendLog("WARN", "[Tunnel] " + line);
            }
        }

        private void HealthPollLoop()
        {
            JavaScriptSerializer serializer = new JavaScriptSerializer();
            while (!_exiting)
            {
                SleepInterruptible(7000);
                if (_exiting) break;

                if (!_engineDesiredRunning)
                {
                    ApplyVisualState(EngineVisualState.Stopped,
                        "MR4I Motoru — Durduruldu",
                        "Motor kullanici tarafindan durduruldu. Baslatmak icin tiklayin.");
                    continue;
                }

                try
                {
                    HttpWebRequest req = (HttpWebRequest)WebRequest.Create(LocalApiUrl + "/health");
                    req.Method = "GET";
                    req.Timeout = 3000;
                    req.ReadWriteTimeout = 3000;

                    using (HttpWebResponse resp = (HttpWebResponse)req.GetResponse())
                    using (Stream stream = resp.GetResponseStream())
                    using (StreamReader reader = new StreamReader(stream, Encoding.UTF8))
                    {
                        string json = reader.ReadToEnd();
                        Dictionary<string, object> data = serializer.Deserialize<Dictionary<string, object>>(json);

                        string device = GetString(data, "device", "cpu");
                        string gpuName = GetString(data, "gpu_name", "");
                        string vram = GetString(data, "gpu_vram_gb", "");
                        string modelVer = GetString(data, "model_version", "V61.5");

                        if (IsYazemWorker)
                        {
                            string gpuText = string.IsNullOrEmpty(gpuName)
                                ? device.ToUpperInvariant()
                                : string.Format("{0} ({1} GB)", gpuName, vram);

                            string tip = string.Format("MR4I YAZEM AKTIF | {0} | :{1}",
                                string.IsNullOrEmpty(gpuName) ? device : gpuName, _port);
                            string detail = string.Format(
                                "CANLI (PID {0})  |  GPU: {1}  |  Model: {2}  |  Tunnel: {3}",
                                _currentUvicornPid, gpuText, modelVer, _lastTunnelState);

                            ApplyVisualState(EngineVisualState.OnlinePrimary, tip, detail);
                            ShowInitialBalloonOnce("SUBU YAZEM RTX GPU Motoru Aktif",
                                string.Format("Sistem tepsisinde arka planda calisiyor ({0}).", gpuText));
                        }
                        else
                        {
                            bool remoteOnline = false;
                            string remoteGpu = "";
                            string remoteVram = "";
                            if (data != null && data.ContainsKey("remote_gpu_worker") && data["remote_gpu_worker"] is Dictionary<string, object>)
                            {
                                Dictionary<string, object> rw = (Dictionary<string, object>)data["remote_gpu_worker"];
                                remoteOnline = GetBool(rw, "online");
                                remoteGpu = GetString(rw, "gpu_name", "YAZEM RTX");
                                remoteVram = GetString(rw, "gpu_vram_gb", "");
                            }

                            if (remoteOnline)
                            {
                                string offloadTxt = string.IsNullOrEmpty(remoteVram)
                                    ? remoteGpu
                                    : string.Format("{0} ({1} GB)", remoteGpu, remoteVram);

                                string tip = string.Format("MR4I Nitro 5 — YAZEM RTX Bagli (:{0})", _port);
                                string detail = string.Format(
                                    "CANLI (PID {0})  |  Offload: YAZEM {1}  |  Model: {2}  |  Tunnel: {3}",
                                    _currentUvicornPid, offloadTxt, modelVer, _lastTunnelState);

                                ApplyVisualState(EngineVisualState.OnlinePrimary, tip, detail);
                                ShowInitialBalloonOnce("Nitro 5 AI Motoru Aktif (YAZEM RTX Bagli)",
                                    string.Format("GPU isleri otomatik YAZEM ({0}) uzerinde calisiyor.", offloadTxt));
                            }
                            else
                            {
                                string tip = string.Format("MR4I Nitro 5 — Yerel {0} Modu (:{1})", device.ToUpperInvariant(), _port);
                                string detail = string.Format(
                                    "CANLI (PID {0})  |  Mod: Yerel {1} (YAZEM bekleniyor)  |  Model: {2}  |  Tunnel: {3}",
                                    _currentUvicornPid, device.ToUpperInvariant(), modelVer, _lastTunnelState);

                                ApplyVisualState(EngineVisualState.OnlineLocalFallback, tip, detail);
                                ShowInitialBalloonOnce("Nitro 5 AI Motoru Aktif (Yerel Mod)",
                                    "Sistem tepsisinde calisiyor. YAZEM/Tailscale acilinca RTX GPU otomatik devreye girer.");
                            }
                        }
                    }
                }
                catch
                {
                    if (_engineDesiredRunning && _visualState != EngineVisualState.Error)
                    {
                        ApplyVisualState(EngineVisualState.Starting,
                            IsYazemWorker ? "MR4I YAZEM — Yukleniyor..." : "MR4I Nitro 5 — Yukleniyor...",
                            string.Format("FastAPI bekleniyor (PID {0})... | Tunnel: {1}", _currentUvicornPid, _lastTunnelState));
                    }
                }
            }
        }

        private void ShowInitialBalloonOnce(string title, string message)
        {
            if (_balloonShown || !_startMinimized) return;
            _balloonShown = true;
            try
            {
                BeginInvoke(new Action(delegate
                {
                    if (_trayIcon != null && !IsDisposed)
                    {
                        _trayIcon.BalloonTipTitle = title;
                        _trayIcon.BalloonTipText = message;
                        _trayIcon.BalloonTipIcon = ToolTipIcon.Info;
                        _trayIcon.ShowBalloonTip(3500);
                    }
                }));
            }
            catch { }
        }

        private void RestartEngineAsync()
        {
            ThreadPool.QueueUserWorkItem(delegate
            {
                AppendLog("SYSTEM", "Motor yeniden baslatiliyor...");
                _engineDesiredRunning = true;
                StopChildProcesses(true);
            });
        }

        private void ToggleStopStartAsync()
        {
            ThreadPool.QueueUserWorkItem(delegate
            {
                if (_engineDesiredRunning)
                {
                    AppendLog("SYSTEM", "Motor kullanici tarafindan durduruluyor...");
                    _engineDesiredRunning = false;
                    StopChildProcesses(true);
                    ApplyVisualState(EngineVisualState.Stopped,
                        "MR4I Motoru — Durduruldu",
                        "Motor durduruldu. Tekrar baslatmak icin 'Motoru Baslat' tiklayin.");
                }
                else
                {
                    AppendLog("SYSTEM", "Motor yeniden baslatiliyor...");
                    _engineDesiredRunning = true;
                    ApplyVisualState(EngineVisualState.Starting,
                        "MR4I Motoru — Baslatiliyor...",
                        "FastAPI + PyTorch baslatiliyor...");
                }
            });
        }

        private void StopChildProcesses(bool includeTunnel)
        {
            Process uv = null;
            Process tn = null;
            lock (_procLock)
            {
                uv = _uvicornProc;
                if (includeTunnel) tn = _tunnelProc;
            }
            KillProcessTree(uv);
            if (includeTunnel) KillProcessTree(tn);
            KillPortListeners(_port);
        }

        private void ExitCompletely()
        {
            _exiting = true;
            _engineDesiredRunning = false;
            AppendLog("SYSTEM", "MR4I Sistem Tepsisi Motoru kapatiliyor...");

            try { StopChildProcesses(true); } catch { }
            try { _childJob.Dispose(); } catch { }

            if (_trayIcon != null)
            {
                _trayIcon.Visible = false;
                _trayIcon.Dispose();
                _trayIcon = null;
            }

            Application.Exit();
        }

        private void SleepInterruptible(int totalMs)
        {
            int elapsed = 0;
            while (elapsed < totalMs && !_exiting)
            {
                int step = Math.Min(350, totalMs - elapsed);
                Thread.Sleep(step);
                elapsed += step;
            }
        }

        private static void KillProcessTree(Process proc)
        {
            if (proc == null) return;
            try
            {
                if (!proc.HasExited)
                {
                    int pid = proc.Id;
                    try
                    {
                        ProcessStartInfo psi = new ProcessStartInfo("taskkill", string.Format("/T /F /PID {0}", pid));
                        psi.UseShellExecute = false;
                        psi.CreateNoWindow = true;
                        using (Process tk = Process.Start(psi))
                        {
                            if (tk != null) tk.WaitForExit(3000);
                        }
                    }
                    catch { }

                    if (!proc.HasExited)
                    {
                        proc.Kill();
                    }
                }
            }
            catch { }
        }

        private static void KillPortListeners(int port)
        {
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo("cmd.exe",
                    string.Format("/c for /f \"tokens=5\" %P in ('netstat -ano ^| findstr \":{0} \" ^| findstr \"LISTENING\"') do if not \"%P\"==\"0\" taskkill /F /PID %P", port));
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                using (Process p = Process.Start(psi))
                {
                    if (p != null) p.WaitForExit(3000);
                }
            }
            catch { }
        }

        private static bool IsExternalProcessRunning(string processNameNoExt)
        {
            try
            {
                Process[] procs = Process.GetProcessesByName(processNameNoExt);
                return procs != null && procs.Length > 0;
            }
            catch
            {
                return false;
            }
        }

        private static bool HasInternetConnectivity()
        {
            try
            {
                using (TcpClient client = new TcpClient())
                {
                    IAsyncResult res = client.BeginConnect("1.1.1.1", 443, null, null);
                    bool ok = res.AsyncWaitHandle.WaitOne(2000, false);
                    if (ok && client.Connected)
                    {
                        client.EndConnect(res);
                        return true;
                    }
                }
            }
            catch { }
            return false;
        }

        private static string FindVenvPython()
        {
            List<string> candidates = new List<string>();
            string envPy = Environment.GetEnvironmentVariable("RSNA_VENV_PY");
            if (!string.IsNullOrEmpty(envPy)) candidates.Add(envPy);
            string envPyUser = Environment.GetEnvironmentVariable("RSNA_VENV_PY", EnvironmentVariableTarget.User);
            if (!string.IsNullOrEmpty(envPyUser)) candidates.Add(envPyUser);

            candidates.Add(@"C:\w14\rsna_w13_venv\Scripts\python.exe");
            candidates.Add(@"D:\w14\rsna_w13_venv\Scripts\python.exe");
            candidates.Add(@"D:\rsna_w13_venv\Scripts\python.exe");
            candidates.Add(@"W:\rsna_w13_venv\Scripts\python.exe");

            foreach (string c in candidates)
            {
                if (!string.IsNullOrEmpty(c) && File.Exists(c)) return c;
            }
            return null;
        }

        private string FindTunnelTokenFile()
        {
            string[] candidates = new string[]
            {
                @"C:\w14\rsna_w13_artifacts\.tunnel_token",
                @"D:\w14\rsna_w13_artifacts\.tunnel_token",
                @"D:\rsna_w13_artifacts\.tunnel_token",
                @"W:\rsna_w13_artifacts\.tunnel_token",
                Path.Combine(_repoDir, @"..\W14\rsna_w13_artifacts\.tunnel_token")
            };
            foreach (string c in candidates)
            {
                try
                {
                    if (File.Exists(c)) return c;
                }
                catch { }
            }
            return null;
        }

        private static string FindCloudflaredExe()
        {
            string localApp = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            string[] candidates = new string[]
            {
                @"C:\Program Files (x86)\cloudflared\cloudflared.exe",
                @"C:\Program Files\cloudflared\cloudflared.exe",
                Path.Combine(localApp, @"Microsoft\WinGet\Links\cloudflared.exe")
            };
            foreach (string c in candidates)
            {
                if (File.Exists(c)) return c;
            }
            return FindInPath("cloudflared.exe");
        }

        internal static string DetectTailscaleIp()
        {
            try
            {
                string tsExe = FindInPath("tailscale.exe");
                if (string.IsNullOrEmpty(tsExe) && File.Exists(@"C:\Program Files\Tailscale\tailscale.exe"))
                {
                    tsExe = @"C:\Program Files\Tailscale\tailscale.exe";
                }
                if (string.IsNullOrEmpty(tsExe)) return "";

                ProcessStartInfo psi = new ProcessStartInfo(tsExe, "ip -4");
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                psi.RedirectStandardOutput = true;
                using (Process p = Process.Start(psi))
                {
                    if (p == null) return "";
                    string outStr = p.StandardOutput.ReadToEnd();
                    p.WaitForExit(2500);
                    if (!string.IsNullOrEmpty(outStr))
                    {
                        string[] lines = outStr.Split(new char[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
                        if (lines.Length > 0) return lines[0].Trim();
                    }
                }
            }
            catch { }
            return "";
        }

        private static string FindInPath(string exeName)
        {
            string pathEnv = Environment.GetEnvironmentVariable("PATH") ?? "";
            string[] parts = pathEnv.Split(';');
            foreach (string dir in parts)
            {
                if (string.IsNullOrEmpty(dir)) continue;
                try
                {
                    string full = Path.Combine(dir.Trim(), exeName);
                    if (File.Exists(full)) return full;
                }
                catch { }
            }
            return null;
        }

        private static void OpenUrl(string url)
        {
            try
            {
                Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
            }
            catch { }
        }

        private static string GetString(Dictionary<string, object> dict, string key, string fallback)
        {
            if (dict == null || !dict.ContainsKey(key) || dict[key] == null) return fallback;
            return Convert.ToString(dict[key]);
        }

        private static bool GetBool(Dictionary<string, object> dict, string key)
        {
            if (dict == null || !dict.ContainsKey(key) || dict[key] == null) return false;
            try { return Convert.ToBoolean(dict[key]); } catch { return false; }
        }
    }

    internal static class Program
    {
        private const string MutexName = @"Local\MR4I_RSNA_Tray_Mutex";
        private const string ShowEventName = @"Local\MR4I_RSNA_Tray_ShowEvent";

        [STAThread]
        private static void Main(string[] args)
        {
            bool createdNew = false;
            Mutex singleInstanceMutex = null;
            EventWaitHandle showEvent = null;

            try
            {
                singleInstanceMutex = new Mutex(true, MutexName, out createdNew);
                showEvent = new EventWaitHandle(false, EventResetMode.AutoReset, ShowEventName);

                if (!createdNew)
                {
                    bool silentStartup = HasFlag(args, "--startup");
                    if (!silentStartup)
                    {
                        try { showEvent.Set(); } catch { }
                    }
                    return;
                }

                TrayConfig cfg = LoadSavedConfig();
                string role = GetArgValue(args, "--role", cfg != null ? cfg.Role : "Auto");
                string repoDir = GetArgValue(args, "--repo", cfg != null ? cfg.RepoDir : "");
                string yazemIp = GetArgValue(args, "--yazem-ip", cfg != null && !string.IsNullOrEmpty(cfg.YazemTailscaleIp) ? cfg.YazemTailscaleIp : "100.100.111.6");
                int port = ParseInt(GetArgValue(args, "--port", cfg != null && cfg.Port > 0 ? cfg.Port.ToString() : "8000"), 8000);
                bool enableTunnel = !HasFlag(args, "--no-tunnel") && (cfg == null || cfg.EnableTunnel);
                bool startMinimized = HasFlag(args, "--startup") || HasFlag(args, "--minimized");

                repoDir = ResolveRepoDir(repoDir);
                role = ResolveRole(role, yazemIp);

                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);

                TrayMainForm form = new TrayMainForm(role, repoDir, yazemIp, port, enableTunnel, startMinimized, showEvent);
                Application.Run(form);
            }
            finally
            {
                if (showEvent != null)
                {
                    try { showEvent.Close(); } catch { }
                }
                if (singleInstanceMutex != null)
                {
                    if (createdNew)
                    {
                        try { singleInstanceMutex.ReleaseMutex(); } catch { }
                    }
                    try { singleInstanceMutex.Close(); } catch { }
                }
            }
        }

        private static TrayConfig LoadSavedConfig()
        {
            try
            {
                string exeDir = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
                string cfgPath = Path.Combine(exeDir, "tray_config.json");
                if (!File.Exists(cfgPath)) return null;
                string raw = File.ReadAllText(cfgPath, Encoding.UTF8);
                JavaScriptSerializer ser = new JavaScriptSerializer();
                return ser.Deserialize<TrayConfig>(raw);
            }
            catch
            {
                return null;
            }
        }

        private static string ResolveRepoDir(string preferred)
        {
            List<string> candidates = new List<string>();
            if (!string.IsNullOrEmpty(preferred)) candidates.Add(preferred);
            candidates.Add(@"C:\w14\repos\rsna");
            candidates.Add(@"D:\w14\repos\rsna");
            candidates.Add(@"D:\w14\rsna");
            candidates.Add(@"D:\rsna");
            candidates.Add(@"W:\rsna");

            foreach (string c in candidates)
            {
                try
                {
                    if (!string.IsNullOrEmpty(c) && File.Exists(Path.Combine(c, @"src\rsna_w13\deploy\app.py")))
                    {
                        return c;
                    }
                }
                catch { }
            }
            return string.IsNullOrEmpty(preferred) ? @"C:\w14\repos\rsna" : preferred;
        }

        private static string ResolveRole(string role, string yazemIp)
        {
            if (string.Equals(role, "YazemWorker", StringComparison.OrdinalIgnoreCase)) return "YazemWorker";
            if (string.Equals(role, "NitroClient", StringComparison.OrdinalIgnoreCase)) return "NitroClient";

            string tsIp = TrayMainForm.DetectTailscaleIp();
            string host = Environment.MachineName ?? "";
            if (string.Equals(tsIp, yazemIp, StringComparison.OrdinalIgnoreCase) ||
                host.IndexOf("yazem", StringComparison.OrdinalIgnoreCase) >= 0)
            {
                return "YazemWorker";
            }
            return "NitroClient";
        }

        private static bool HasFlag(string[] args, string flag)
        {
            if (args == null) return false;
            for (int i = 0; i < args.Length; i++)
            {
                if (string.Equals(args[i], flag, StringComparison.OrdinalIgnoreCase)) return true;
            }
            return false;
        }

        private static string GetArgValue(string[] args, string key, string fallback)
        {
            if (args != null)
            {
                for (int i = 0; i < args.Length - 1; i++)
                {
                    if (string.Equals(args[i], key, StringComparison.OrdinalIgnoreCase))
                    {
                        return args[i + 1];
                    }
                }
            }
            return fallback;
        }

        private static int ParseInt(string val, int fallback)
        {
            int parsed;
            if (int.TryParse(val, out parsed) && parsed > 0 && parsed <= 65535) return parsed;
            return fallback;
        }
    }
}
