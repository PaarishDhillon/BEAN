// Native Windows bootstrapper & launcher for Bean Multi-AI Orchestrator.
// Compiled into bean/site/assets/Bean-Setup.exe using Windows csc.exe.
using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Net;

namespace BeanLauncher
{
    internal static class Program
    {
        private const string Version = "0.1.0";
        private const string DownloadUrl = "https://bean-kappa-lemon.vercel.app/download/bean.zip";

        private static int Main(string[] args)
        {
            foreach (string arg in args)
            {
                if (arg == "--version" || arg == "-v")
                {
                    Console.WriteLine("Bean Windows Launcher v" + Version);
                    return 0;
                }
                if (arg == "--help" || arg == "-h")
                {
                    Console.WriteLine("Bean Windows Launcher v" + Version);
                    Console.WriteLine("Installs Bean into %LOCALAPPDATA%\\Bean and launches the local studio.");
                    return 0;
                }
            }

            try
            {
                ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
                string beanRoot = Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                    "Bean"
                );
                string appDir = Path.Combine(beanRoot, "app");
                string venvPython = Path.Combine(appDir, ".venv", "Scripts", "python.exe");
                Directory.CreateDirectory(beanRoot);

                if (!File.Exists(venvPython))
                {
                    Console.WriteLine("=== Setting up Bean Multi-AI Orchestrator in " + beanRoot + " ===");
                    string sysPython = FindPythonCommand();
                    if (string.IsNullOrEmpty(sysPython))
                    {
                        Console.WriteLine("Python 3.11+ was not found. Attempting install via winget...");
                        RunCommand("winget", "install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements", beanRoot);
                        sysPython = FindPythonCommand();
                    }
                    if (string.IsNullOrEmpty(sysPython))
                    {
                        Console.Error.WriteLine("Please install Python 3.11+ from https://www.python.org/downloads/ and re-run Bean-Setup.exe.");
                        Console.WriteLine("Press any key to exit...");
                        Console.ReadKey();
                        return 1;
                    }

                    string zipPath = Path.Combine(beanRoot, "bean-source.zip");
                    string extractDir = Path.Combine(beanRoot, "extract_tmp");
                    if (Directory.Exists(extractDir)) Directory.Delete(extractDir, true);

                    Console.WriteLine("Downloading Bean package...");
                    using (WebClient wc = new WebClient())
                    {
                        wc.DownloadFile(DownloadUrl, zipPath);
                    }

                    ZipFile.ExtractToDirectory(zipPath, extractDir);
                    string extractedRoot = Path.Combine(extractDir, "bean-orchestrator");
                    if (!Directory.Exists(extractedRoot)) extractedRoot = extractDir;

                    if (Directory.Exists(appDir)) Directory.Delete(appDir, true);
                    CopyDirectory(extractedRoot, appDir);
                    File.Delete(zipPath);
                    Directory.Delete(extractDir, true);

                    Console.WriteLine("Creating virtual environment and installing dependencies...");
                    if (RunCommand(sysPython, "-m venv .venv", appDir) != 0)
                    {
                        Console.Error.WriteLine("Failed to create .venv.");
                        Console.ReadKey();
                        return 1;
                    }
                    if (RunCommand(venvPython, "-m pip install --upgrade pip", appDir) != 0 ||
                        RunCommand(venvPython, "-m pip install -e .", appDir) != 0)
                    {
                        Console.Error.WriteLine("Failed to install Bean dependencies.");
                        Console.ReadKey();
                        return 1;
                    }
                }

                Console.WriteLine("Starting Bean Local Studio...");
                return RunCommand(venvPython, "-m bean.desktop", beanRoot);
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("Bean Launcher Error: " + ex.Message);
                Console.WriteLine("Press any key to exit...");
                Console.ReadKey();
                return 1;
            }
        }

        private static string FindPythonCommand()
        {
            string[] candidates = new[] { "python", "py" };
            foreach (string cmd in candidates)
            {
                try
                {
                    ProcessStartInfo psi = new ProcessStartInfo(cmd, "--version")
                    {
                        UseShellExecute = false,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        CreateNoWindow = true
                    };
                    using (Process p = Process.Start(psi))
                    {
                        string outText = p.StandardOutput.ReadToEnd() + p.StandardError.ReadToEnd();
                        p.WaitForExit();
                        if (p.ExitCode == 0 && outText.Contains("Python 3."))
                        {
                            return cmd;
                        }
                    }
                }
                catch { }
            }
            return null;
        }

        private static int RunCommand(string fileName, string arguments, string workDir)
        {
            ProcessStartInfo psi = new ProcessStartInfo(fileName, arguments)
            {
                WorkingDirectory = workDir,
                UseShellExecute = false
            };
            using (Process p = Process.Start(psi))
            {
                p.WaitForExit();
                return p.ExitCode;
            }
        }

        private static void CopyDirectory(string sourceDir, string targetDir)
        {
            Directory.CreateDirectory(targetDir);
            foreach (string file in Directory.GetFiles(sourceDir))
            {
                string dest = Path.Combine(targetDir, Path.GetFileName(file));
                File.Copy(file, dest, true);
            }
            foreach (string sub in Directory.GetDirectories(sourceDir))
            {
                string dest = Path.Combine(targetDir, Path.GetFileName(sub));
                CopyDirectory(sub, dest);
            }
        }
    }
}
