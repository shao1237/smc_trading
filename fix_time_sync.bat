@echo off
chcp 65001 >nul
>nul 2>&1 "%SYSTEMROOT%\system32\cacls.exe" "%SYSTEMROOT%\system32\config\system"
if '%errorlevel%' NEQ '0' (
    echo 正在請求系統管理員權限...
    goto UACPrompt
) else ( goto gotAdmin )

:UACPrompt
    echo Set UAC = CreateObject^("Shell.Application"^) > "%temp%\getadmin.vbs"
    echo UAC.ShellExecute "%~s0", "", "", "runas", 1 >> "%temp%\getadmin.vbs"
    "%temp%\getadmin.vbs"
    del "%temp%\getadmin.vbs"
    exit /B

:gotAdmin
    pushd "%CD%"
    CD /D "%~dp0"
    chcp 65001 >nul
    echo ========================================================
    echo      正在修復 Windows 時間同步服務與校正系統時間
    echo ========================================================
    echo.
    echo 1. 正在將 Windows Time 服務 (W32Time) 設為開機自動啟動...
    sc config w32time start= auto
    net start w32time
    echo.
    echo 2. 正在設定台灣標準時間伺服器 (stdtime) 與 Google NTP...
    w32tm /config /manualpeerlist:"tick.stdtime.gov.tw,0x8 tock.stdtime.gov.tw,0x8 time.google.com,0x8" /syncfromflags:manual /reliable:YES /update
    echo.
    echo 3. 正在執行強制時間同步...
    w32tm /resync /force
    echo.
    echo ========================================================
    echo  校時設定已完成！請檢查上方是否顯示「命令已成功完成」。
    echo ========================================================
    echo.
    pause
