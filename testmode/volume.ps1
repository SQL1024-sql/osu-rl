# The volume of one program in the Windows volume mixer, for the test mode's volume slider: the game's own volume
# overlay never appears (nothing is changed inside the game). Runs as a helper that reads commands on stdin, one per
# line, and answers one line each:
#   get <pid>            -> "ok <volume 0..1> <muted 0/1> <sessions>"   (the first audio session of that process)
#   set <pid> <0..1>     -> the same, after setting the volume of all its sessions
#   mute <pid> <0/1>     -> the same, after muting / unmuting them
# Sessions on every active output device count (the game may not play on the default one). "none" when the process
# has no audio session yet (it opens one when it starts playing sound).
#   powershell -NoProfile -ExecutionPolicy Bypass -File testmode/volume.ps1
Add-Type -TypeDefinition @"
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

[Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceEnumerator {
    int EnumAudioEndpoints(int dataFlow, int stateMask, out IMMDeviceCollection devices);
}
[Guid("0BD7A1BE-7A1A-44DB-8397-CC5392387B5E"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceCollection {
    int GetCount(out uint count);
    int Item(uint index, out IMMDevice device);
}
[Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDevice {
    int Activate(ref Guid iid, int clsCtx, IntPtr activationParams, [MarshalAs(UnmanagedType.IUnknown)] out object iface);
}
[Guid("77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioSessionManager2 {
    int NotImpl1(); int NotImpl2();
    int GetSessionEnumerator(out IAudioSessionEnumerator sessionEnum);
}
[Guid("E2F5BB11-0570-40CA-ACDD-3AA01277DEE8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioSessionEnumerator {
    int GetCount(out int count);
    int GetSession(int index, out IAudioSessionControl2 session);
}
[Guid("bfb7ff88-7239-4fc9-8fa2-07c950be9c6d"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioSessionControl2 {
    int NotImpl0(); int NotImpl1(); int NotImpl2(); int NotImpl3(); int NotImpl4(); int NotImpl5(); int NotImpl6();
    int NotImpl7(); int NotImpl8(); int NotImpl9(); int NotImpl10();
    int GetProcessId(out uint pid);
}
[Guid("87CE5498-68D6-44E5-9215-6DA47EF883D8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface ISimpleAudioVolume {
    int SetMasterVolume(float level, ref Guid ctx);
    int GetMasterVolume(out float level);
    int SetMute(bool mute, ref Guid ctx);
    int GetMute(out bool mute);
}
[ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")] class MMDeviceEnumerator {}

public static class AppVolume {
    static List<ISimpleAudioVolume> Sessions(uint pid) {
        var found = new List<ISimpleAudioVolume>();
        var en = (IMMDeviceEnumerator)new MMDeviceEnumerator();
        IMMDeviceCollection devs; en.EnumAudioEndpoints(0, 1, out devs);  // render, active
        uint nd; devs.GetCount(out nd);
        for (uint d = 0; d < nd; d++) {
            IMMDevice dev; devs.Item(d, out dev);
            Guid iid = typeof(IAudioSessionManager2).GUID; object o;
            if (dev.Activate(ref iid, 23, IntPtr.Zero, out o) != 0) continue;
            IAudioSessionEnumerator se; ((IAudioSessionManager2)o).GetSessionEnumerator(out se);
            int n; se.GetCount(out n);
            for (int i = 0; i < n; i++) {
                IAudioSessionControl2 s; se.GetSession(i, out s);
                uint p; s.GetProcessId(out p);
                if (p == pid) found.Add((ISimpleAudioVolume)s);
            }
        }
        return found;
    }
    public static string Run(string cmd, uint pid, float value) {
        var ss = Sessions(pid);
        if (ss.Count == 0) return "none";
        Guid ctx = Guid.Empty;
        foreach (var s in ss) {
            if (cmd == "set") s.SetMasterVolume(Math.Max(0f, Math.Min(1f, value)), ref ctx);
            if (cmd == "mute") s.SetMute(value != 0, ref ctx);
        }
        float v; bool m; ss[0].GetMasterVolume(out v); ss[0].GetMute(out m);
        return String.Format(System.Globalization.CultureInfo.InvariantCulture, "ok {0:0.0000} {1} {2}", v, m ? 1 : 0, ss.Count);
    }
}
"@

[Console]::Out.WriteLine("ready")
while ($null -ne ($line = [Console]::In.ReadLine())) {
    $p = $line.Trim() -split '\s+'
    try {
        $value = if ($p.Count -gt 2) { [float]::Parse($p[2], [Globalization.CultureInfo]::InvariantCulture) } else { 0 }
        [Console]::Out.WriteLine([AppVolume]::Run($p[0], [uint32]$p[1], $value))
    } catch {
        [Console]::Out.WriteLine("error " + ($_.Exception.Message -replace '\s+', ' '))
    }
    [Console]::Out.Flush()
}
