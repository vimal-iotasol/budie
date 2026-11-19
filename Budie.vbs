' ============================================================
'   Budie — Silent Double-Click Launcher (No Console Window)
' ============================================================
Option Explicit
Dim WshShell, fso, scriptDir, cmd

Set WshShell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)

WshShell.CurrentDirectory = scriptDir

' Launch run.bat completely invisible (window style 0, no command prompt window)
cmd = """" & scriptDir & "\run.bat"""
WshShell.Run cmd, 0, False
