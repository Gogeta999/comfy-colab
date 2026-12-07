"""Zero-dependency Windows 10/11 desktop toast notification + chime helper."""

import base64
import subprocess
import sys
from xml.sax.saxutils import escape

POWERSHELL_APP_ID = "{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe"


def notify(title: str, message: str, ok: bool = True, enabled: bool = True) -> None:
    """Show a native Windows toast notification and play a chime (never raises)."""
    if not enabled or sys.platform != "win32":
        return

    try:
        import winsound

        winsound.MessageBeep(winsound.MB_ICONASTERISK if ok else winsound.MB_ICONHAND)
    except Exception:
        pass

    safe_title = escape(str(title))
    safe_msg = escape(str(message))
    ps_script = f"""
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
$xml = New-Object Windows.Data.Xml.Dom.XmlDocument
$xml.LoadXml('<toast><visual><binding template="ToastText02"><text id="1">{safe_title}</text><text id="2">{safe_msg}</text></binding></visual></toast>')
$toast = [Windows.UI.Notifications.ToastNotification]::new($xml)
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{POWERSHELL_APP_ID}').Show($toast)
"""
    encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
    try:
        subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-WindowStyle",
                "Hidden",
                "-EncodedCommand",
                encoded,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=8,
            check=False,
        )
    except Exception:
        pass


if __name__ == "__main__":
    notify("Comfy Colab 通知测试", "生图 / 生视频完成后会自动弹出这样的提醒！", ok=True)
