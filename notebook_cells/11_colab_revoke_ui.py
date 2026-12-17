# @title 🔒 Step 7 — Disconnect Google Drive & Revoke Access
# @markdown When you are done with LexiScape, click the button below to flush pending writes and unmount Google Drive (`/content/drive`) from this Colab runtime. (LexiScape never requests Google Cloud or Google Sheets API OAuth tokens; to also remove Colab's remembered Drive permission at the Google Account level, use the link displayed after unmounting.)

import os
import ipywidgets as widgets
from IPython.display import display, clear_output

_intro_html = globals().get("LEXISCAPE_PANEL_INTRO_HTML", "")
revoke_btn = widgets.Button(
    description="🔒 Unmount Drive & Revoke Access",
    button_style="danger",
    layout=widgets.Layout(width="300px", height="38px", margin="4px 0"),
)
revoke_out = widgets.Output()


def _on_revoke_clicked(_btn):
    revoke_btn.disabled = True
    revoke_btn.description = "Disconnecting..."
    actions = []
    warnings_list = []

    try:
        # 1. Flush pending writes & unmount Google Drive FUSE mount
        if os.path.ismount("/content/drive") or os.path.isdir("/content/drive/MyDrive"):
            try:
                from google.colab import drive as _colab_drive

                _colab_drive.flush_and_unmount()
                actions.append("Flushed pending writes and unmounted Google Drive (<code>/content/drive</code>).")
            except Exception as exc:
                warnings_list.append(f"Could not unmount <code>/content/drive</code>: {exc}")
        else:
            actions.append("Google Drive was not currently mounted in this runtime (zero Drive access active).")

        # 2. Clear session Drive path references & remove any stray ADC files if present
        globals()["lexiscape_drive_dir"] = ""
        globals()["lexiscape_drive_rel_path"] = ""

        removed_files = 0
        adc_candidates = [
            "/content/.config/application_default_credentials.json",
            os.path.expanduser("~/.config/gcloud/application_default_credentials.json"),
        ]
        for cred_file in adc_candidates:
            if os.path.isfile(cred_file):
                try:
                    os.remove(cred_file)
                    removed_files += 1
                except Exception:
                    pass
        if removed_files > 0:
            actions.append("Cleared cached runtime credential file(s) from this Colab VM.")
        actions.append("No Google Cloud or Google Sheets API OAuth tokens were requested by LexiScape.")

        with revoke_out:
            clear_output(wait=True)
            bullet_html = "<ul style='margin:6px 0 6px 18px;padding:0;'>" + "".join(
                f"<li>{item}</li>" for item in actions
            ) + "</ul>"
            warn_html = (
                "<div style='margin-top:6px;color:#92400e;'><b>Notes:</b> " + " · ".join(warnings_list) + "</div>"
                if warnings_list
                else ""
            )
            account_note = (
                "<div style='margin-top:8px;padding-top:8px;border-top:1px solid rgba(0,0,0,0.08);font-size:12.5px;'>"
                "To also remove Google Colab's remembered Drive permission at the Google Account level, visit "
                "<a href='https://myaccount.google.com/permissions' target='_blank'><b>Google Account → Third-party apps &amp; services</b></a> "
                "and remove <b>Google Drive for desktop / Colaboratory</b>."
                "</div>"
            )
            body = bullet_html + warn_html + account_note
            if callable(globals().get("lexiscape_status_box")):
                lexiscape_status_box(
                    "✅ Google Drive Disconnected",
                    body,
                    tone="success",
                )
            else:
                from IPython.display import HTML

                display(HTML(f"<div style='background:#f0fdf4;border-left:4px solid #16a34a;padding:12px 15px;border-radius:6px;font-family:sans-serif;max-width:740px;'><b>✅ Google Drive Disconnected</b>{body}</div>"))
    finally:
        revoke_btn.disabled = False
        revoke_btn.description = "🔒 Unmount Drive & Revoke Access"


revoke_btn.on_click(_on_revoke_clicked)

_panel_items = ([widgets.HTML(_intro_html)] if _intro_html else []) + [
    revoke_btn,
    revoke_out,
]
_revoke_card = widgets.VBox(
    _panel_items,
    layout=widgets.Layout(
        border="1px solid #fecaca",
        border_radius="8px",
        padding="12px 16px",
        background="#fff5f5",
        max_width="740px",
    ),
)
display(_revoke_card)
