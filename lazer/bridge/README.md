# osu-rl research build of osu!lazer (the bridge)

[`osu-rl-bridge.patch`](osu-rl-bridge.patch) adds a small local control link to osu!lazer so that [test mode](../../docs/USAGE.md#test-mode) can let the vision student play a map in the real game and read the game's own judgements back. It is a research build, not meant for upstream.

**Offline only.** The build refuses to start a bridge play unless the game is logged out. Plays driven over the bridge never ask for a score token, so they are never submitted. While logged in, though, a play would still announce itself to the spectator server, so the build refuses that too. The patch has no multiplayer support: the bridge leaves multiplayer and playlists screens alone.

## What the patch changes

| File | What |
|---|---|
| `osu.Desktop/Program.cs` | Its own data folder, `%APPDATA%\osu-rl`, and its own IPC pipe, so the build never touches an installed lazer and can run beside it. `OSU_RL_INSTANCE=N` runs further copies (`osu-rl-N`) |
| `osu.Game/OsuGame.cs` | Starts the bridge; lets it hide the menu cursor and the notification toasts |
| `osu.Game/OsuGame.OsuRL.cs` | The bridge commands: `status`, `import`, `setup` (window mode, HUD, background, cursor, skin), `play`, `menu`, `select`, `focus` |
| `osu.Game/OsuRL/OsuRLBridge.cs` | TCP on `127.0.0.1:24051+N` (localhost only), newline-delimited JSON; streams the gameplay clock, screen changes and every judgement |
| `osu.Game/OsuRL/OsuRLPlayer.cs`, `OsuRLPlayerLoader.cs` | A solo play driven over the bridge: no score token, runs in the background, and writes its judgements, cursor and clock to a JSON file when it ends |
| `osu.Game/OsuRL/OsuRLInputHandler.cs` | Cursor and key input that come over the bridge instead of the mouse, so the play does not take over the computer's real mouse and keyboard |
| `osu.Game/OsuRL/OsuRLWatcher.cs`, `OsuRLForeground.cs` | Reports any play on screen to the bridge; brings the window to the front on request |

## Build

You need git and the [.NET 10 SDK](https://dotnet.microsoft.com/download). From the repository root, in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File lazer\bridge\install_bridge.ps1
```

The script:

1. Clones ppy/osu into `..\ppy-osu`, next to this repository, unless a clone is already there. Pass `-OsuRepo <path>` to use another clone.
2. Creates the branch `osu-rl-bridge` from the commit the patch was made on, `845336e` (ppy/osu master on 2026-10-30), and applies the patch there.
3. Runs `dotnet build osu.Desktop -c Release`.

To do the same by hand:

```powershell
git clone https://github.com/ppy/osu ..\ppy-osu
git -C ..\ppy-osu checkout -b osu-rl-bridge 845336e3c1235f16b24bc4380fa7a6dc0cf7cd91
git -C ..\ppy-osu apply ..\osu-rl\lazer\bridge\osu-rl-bridge.patch
dotnet build ..\ppy-osu\osu.Desktop -c Release
```

The game is built to `..\ppy-osu\osu.Desktop\bin\Release\net10.0\osu!.exe`, which is where test mode looks for it. Otherwise, set `OSU_RL_FORK_EXE` to its path. The patch targets that exact commit; on a newer lazer it may need small fixes.

## License

ppy/osu is MIT-licensed, Copyright (c) ppy Pty Ltd. The patch adds to it under the same licence (see [NOTICE](../../NOTICE)).
