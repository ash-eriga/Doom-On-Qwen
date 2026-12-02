#!/usr/bin/env python3
"""Bootstrap google-colab-cli OAuth without a browser/keyring.

Prints the consent URL to oauth_url.txt, waits for oauth_code.txt, exchanges it,
and writes the token to the CLI's legacy token path with 0600 permissions. The CLI
reads that file on every invocation; this environment has no OS keyring.
"""
import json, os, sys, time
from pathlib import Path
from google_auth_oauthlib.flow import InstalledAppFlow
from colab_cli.auth import PUBLIC_SCOPES, REMOTE_REDIRECT_URI, LEGACY_TOKEN_PATH

root = Path(__file__).resolve().parent
url_file = root / "oauth_url.txt"
code_file = root / "oauth_code.txt"
done_file = root / "oauth_done.txt"
err_file = root / "oauth_error.txt"
for p in (url_file, code_file, done_file, err_file):
    try: p.unlink()
    except FileNotFoundError: pass
try:
    cfg_path = Path.home() / ".colab-cli-oauth-config.json"
    if cfg_path.exists():
        client_config = json.loads(cfg_path.read_text())
    else:
        from importlib import resources
        client_config = json.loads(resources.files("colab_cli").joinpath("oauth_config.json").read_text())
    flow = InstalledAppFlow.from_client_config(client_config, PUBLIC_SCOPES)
    flow.redirect_uri = REMOTE_REDIRECT_URI
    auth_url, _ = flow.authorization_url(prompt="consent", token_usage="remote")
    url_file.write_text(auth_url)
    print(auth_url, flush=True)
    deadline = time.time() + 1800
    while time.time() < deadline:
        if code_file.exists() and code_file.read_text().strip():
            code = code_file.read_text().strip()
            flow.fetch_token(code=code)
            token_path = Path(LEGACY_TOKEN_PATH)
            token_path.parent.mkdir(parents=True, exist_ok=True)
            token_path.write_text(flow.credentials.to_json())
            os.chmod(token_path, 0o600)
            done_file.write_text("ok")
            print("oauth ok", flush=True)
            sys.exit(0)
        time.sleep(1)
    raise TimeoutError("timed out waiting for oauth_code.txt")
except Exception as e:
    err_file.write_text(repr(e))
    print(f"oauth error: {e!r}", file=sys.stderr, flush=True)
    sys.exit(1)
