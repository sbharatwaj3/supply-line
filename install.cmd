@echo off
rem Installs Supply Line on Windows as one global command called: supplyline
setlocal
cd /d "%~dp0"

set "PY=py -3"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul && goto found
set "PY=python"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul && goto found
echo Supply Line needs Python 3.11 or newer.
echo Get it from https://www.python.org/downloads/ and run this again.
goto failed

:found
echo Installing Supply Line. This can take a few minutes...
%PY% -m pip install --user --upgrade pipx || goto failed
%PY% -m pipx install --force . || goto failed
%PY% -m pipx ensurepath
echo.
echo Done! Open a NEW terminal window and type: supplyline
pause
exit /b 0

:failed
echo.
echo The install did not finish. The reason is in the lines above.
pause
exit /b 1
