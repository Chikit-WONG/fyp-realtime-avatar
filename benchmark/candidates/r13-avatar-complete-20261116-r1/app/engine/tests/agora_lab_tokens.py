"""Issue short-lived tokens using the official Agora Python 3 builder."""

from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import sys


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: agora_lab_tokens.py OUTPUT.json")
    source = os.environ.get("AGORA_TOOLS_PYTHON")
    app_id = os.environ.get("AGORA_APP_ID")
    certificate = os.environ.get("AGORA_APP_CERTIFICATE")
    if not source or not app_id or not certificate:
        raise SystemExit("AGORA_TOOLS_PYTHON, AGORA_APP_ID and AGORA_APP_CERTIFICATE are required")
    sys.path.insert(0, source)
    from src.RtcTokenBuilder2 import RtcTokenBuilder  # type: ignore

    channel = "dh-av-lab-" + secrets.token_hex(8)
    publisher_uid = str(secrets.randbelow(2**31 - 2) + 1)
    viewer_uid = str(secrets.randbelow(2**31 - 2) + 1)
    while viewer_uid == publisher_uid:
        viewer_uid = str(secrets.randbelow(2**31 - 2) + 1)

    def issue(uid: str) -> str:
        return RtcTokenBuilder.build_token_with_user_account_and_privilege(
            app_id, certificate, channel, uid, 600, 600, 600, 600, 600,
        )

    output = Path(sys.argv[1])
    output.write_text(json.dumps({
        "app_id": app_id,
        "channel": channel,
        "publisher_uid": publisher_uid,
        "publisher_token": issue(publisher_uid),
        "viewer_uid": viewer_uid,
        "viewer_token": issue(viewer_uid),
    }))
    output.chmod(0o600)
    print("Agora lab credentials written")


if __name__ == "__main__":
    main()
