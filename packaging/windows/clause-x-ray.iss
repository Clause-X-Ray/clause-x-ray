; Inno Setup script of the Windows installer (optional; the zip is the main release file).
; Compiled by scripts/build_desktop.py only when Inno Setup 6 (ISCC.exe) is installed:
;   ISCC.exe /DAppVersion=0.1.0 /DSourceDir=<app folder> /DOutputDir=<dist> /DIconFile=<app.ico> clause-x-ray.iss
;
; Per-user install without administrator rights (PrivilegesRequired=lowest): it goes to
; %LOCALAPPDATA%\Programs\Clause X-ray, like most user apps, and needs no UAC prompt.
; The installer makes no network requests (no download step: WebView2 ships with Windows
; 10/11, see docs/app.md for the fallback). The app makes one, the update check
; (src/clause_xray/updates.py), and only if the user leaves it on here:
; - the privacy text (PRIVACY.txt) is shown as a page before the install, and
; - the task "updatecheck" (ticked by default) writes check=true/false to settings.ini in
;   the program folder, which the app reads at start.
; Both are SignPath Foundation conditions for software that contacts a host the user did
; not choose: describe it, show the policy during installation, offer an option to turn it
; off (signpath.org/terms, "Respect user privacy and security").

#ifndef AppVersion
  #error AppVersion must be passed with /DAppVersion=...
#endif
#ifndef SourceDir
  #error SourceDir must be passed with /DSourceDir=...
#endif
#ifndef OutputDir
  #define OutputDir "."
#endif

#define AppName "Clause X-ray"
#define AppExe "Clause X-ray.exe"

[Setup]
; Fixed id: an update installs over the previous version instead of next to it.
AppId={{707b0481-85d2-4cf7-b79e-6504872da766}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Clause X-ray contributors
AppPublisherURL=https://github.com/clause-x-ray/clause-x-ray
AppSupportURL=https://github.com/clause-x-ray/clause-x-ray/issues
VersionInfoVersion={#AppVersion}
VersionInfoProductName={#AppName}
DefaultDirName={localappdata}\Programs\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir={#OutputDir}
OutputBaseFilename=clause-x-ray-{#AppVersion}-windows-x64-setup
#ifdef IconFile
SetupIconFile={#IconFile}
#endif
UninstallDisplayIcon={app}\{#AppExe}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
InfoBeforeFile=PRIVACY.txt

[Languages]
Name: "de"; MessagesFile: "compiler:Languages\German.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
; Ticked by default; Inno Setup remembers the choice for later updates.
Name: "updatecheck"; Description: "Automatisch nach Updates suchen (eine Anfrage an GitHub beim Start, siehe Datenschutz)"; GroupDescription: "Updates:"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[INI]
; After [Files], so this wins over the settings.ini in the app folder (check=false, the
; zip's default). Rewritten on every install or update from the task's current state.
Filename: "{app}\settings.ini"; Section: "updates"; Key: "check"; String: "true"; Tasks: updatecheck
Filename: "{app}\settings.ini"; Section: "updates"; Key: "check"; String: "false"; Tasks: not updatecheck

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; The app's own data: logs (counts and timings only) and the WebView profile.
Type: filesandordirs; Name: "{localappdata}\{#AppName}"
