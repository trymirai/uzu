!include "MUI2.nsh"

Unicode True
Name "Uzu"
OutFile "${OUT_FILE}"
InstallDir "$LOCALAPPDATA\Programs\Uzu"
InstallDirRegKey HKCU "Software\com.mirai.tech.chat" "InstallDir"
RequestExecutionLevel user
SetCompressor /SOLID lzma

VIProductVersion "${VERSION}.0"
VIAddVersionKey "ProductName" "Uzu"
VIAddVersionKey "CompanyName" "Mirai Tech Inc."
VIAddVersionKey "FileDescription" "Uzu Setup"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "ProductVersion" "${VERSION}"

!define MUI_ICON "${ICON_PATH}"
!define MUI_UNICON "${ICON_PATH}"
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN "$INSTDIR\Uzu.exe"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

Section "Uzu" SecMain
    SetOutPath "$INSTDIR"
    File "/oname=Uzu.exe" "${BIN_PATH}"
    File "/oname=icon.ico" "${ICON_PATH}"
    WriteUninstaller "$INSTDIR\Uninstall Uzu.exe"

    CreateShortcut "$SMPROGRAMS\Uzu.lnk" "$INSTDIR\Uzu.exe"

    WriteRegStr HKCU "Software\com.mirai.tech.chat" "InstallDir" "$INSTDIR"
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\com.mirai.tech.chat" "DisplayName" "Uzu"
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\com.mirai.tech.chat" "Publisher" "Mirai Tech Inc."
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\com.mirai.tech.chat" "DisplayVersion" "${VERSION}"
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\com.mirai.tech.chat" "DisplayIcon" "$INSTDIR\Uzu.exe,0"
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\com.mirai.tech.chat" "InstallLocation" "$INSTDIR"
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\com.mirai.tech.chat" "UninstallString" '"$INSTDIR\Uninstall Uzu.exe"'
    WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\com.mirai.tech.chat" "QuietUninstallString" '"$INSTDIR\Uninstall Uzu.exe" /S'
    WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\com.mirai.tech.chat" "NoModify" 1
    WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\com.mirai.tech.chat" "NoRepair" 1
SectionEnd

Section "Uninstall"
    Delete "$SMPROGRAMS\Uzu.lnk"
    Delete "$INSTDIR\Uzu.exe"
    Delete "$INSTDIR\icon.ico"
    Delete "$INSTDIR\Uninstall Uzu.exe"
    RMDir "$INSTDIR"

    DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\com.mirai.tech.chat"
    DeleteRegKey HKCU "Software\com.mirai.tech.chat"
SectionEnd
