"""
The /admin page: log in with an email and password, upload documents, see and delete them.

An upload is committed to data/uploads/ in the GitHub repo (GitHub API, no git needed).
Render sees the new commit and rebuilds (3-5 minutes); the new server reads data/uploads/
at start (doc_loader.py), so the bot then answers from the document.

Needs 3 environment variables (Render: Environment; on the Mac: .env):
    ADMIN_USER      the one email that may log in, e.g. you@company.com
    ADMIN_PASSWORD  its password
    GITHUB_TOKEN    fine-grained token, this repo only, Contents: Read and write
    GITHUB_REPO     owner/repo, e.g. Anirudhks64/RAG_Chatbot
Without ADMIN_USER and ADMIN_PASSWORD the page is switched off.

Login: email and password are checked on the server; the browser gets a signed cookie for
12 hours (it holds the email, not the password). 5 wrong tries -> blocked for 15 minutes.
Changing ADMIN_USER or ADMIN_PASSWORD logs everyone out. Each commit message says who uploaded or deleted.
"""
import base64
import hashlib
import hmac
import json
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
import certifi  # installed with groq/httpx; the Mac's Python has no certificates of its own
from dotenv import load_dotenv
from pydantic import BaseModel

from doc_loader import ALLOWED_TYPES

load_dotenv(dotenv_path=".env")  # on the Mac; on Render the variables come from its Environment page
ADMIN_USER = os.getenv("ADMIN_USER", "").strip().lower()
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")
# Who may log in: {email: password}. One user for now; empty = page switched off.
ADMIN_USERS = {ADMIN_USER: ADMIN_PASSWORD} if ADMIN_USER and ADMIN_PASSWORD else {}
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
GITHUB_REPO = os.getenv("GITHUB_REPO", "")
UPLOADS_PATH = "data/uploads"   # folder in the repo (and on the server, relative to the project folder)

MAX_FILE_MB = 10
COOKIE = "ta_admin"
LOGIN_HOURS = 12
MAX_TRIES, BLOCK_MINUTES = 5, 15

SSL = ssl.create_default_context(cafile=certifi.where())
PAGE = Path(__file__).resolve().parent / "admin.html"
router = APIRouter()


# ---------- login ----------

def _cookie_key() -> bytes:
    return hashlib.sha256(b"admin-cookie:" + f"{ADMIN_USER}:{ADMIN_PASSWORD}".encode()).digest()


def _sign(text: str) -> str:
    return hmac.new(_cookie_key(), text.encode(), hashlib.sha256).hexdigest()


def _logged_in_as(request: Request) -> str | None:
    """The email of the logged-in user, or None. Cookie: '<expiry>.<email in base64>.<signature>'."""
    expiry, _, rest = request.cookies.get(COOKIE, "").partition(".")
    email_b64, _, signature = rest.partition(".")
    if not (ADMIN_USERS and expiry.isdigit() and int(expiry) > time.time()
            and hmac.compare_digest(signature, _sign(f"{expiry}.{email_b64}"))):
        return None
    try:
        email = base64.urlsafe_b64decode(email_b64.encode()).decode()
    except ValueError:
        return None
    return email if email in ADMIN_USERS else None


def _require_login(request: Request) -> str:
    email = _logged_in_as(request)
    if not email:
        raise HTTPException(status_code=401, detail="Please log in again.")
    return email


failed = {}  # visitor -> (wrong tries, blocked until)
failed_lock = threading.Lock()


def _visitor(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")  # Render's proxy puts the visitor first
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "?")


class Login(BaseModel):
    email: str
    password: str


@router.get("/admin", include_in_schema=False)
async def admin_page():
    return FileResponse(PAGE, headers={"Cache-Control": "no-store"})


@router.post("/admin/login", include_in_schema=False)
async def login(body: Login, request: Request):
    if not ADMIN_USERS:
        raise HTTPException(status_code=503, detail="The admin page is switched off (ADMIN_USER or ADMIN_PASSWORD is not set).")
    who = _visitor(request)
    with failed_lock:
        tries, blocked_until = failed.get(who, (0, 0))
        if blocked_until > time.time():
            minutes = int((blocked_until - time.time()) // 60) + 1
            raise HTTPException(status_code=429, detail=f"Too many wrong tries. Try again in {minutes} minutes.")
        email = body.email.strip().lower()
        # Unknown email: compare with a dummy anyway, so the reply takes the same time
        right = ADMIN_USERS.get(email, "\x00no-such-user")
        if not (hmac.compare_digest(body.password.encode(), right.encode()) and email in ADMIN_USERS):
            tries += 1
            failed[who] = (0, time.time() + BLOCK_MINUTES * 60) if tries >= MAX_TRIES else (tries, 0)
            raise HTTPException(status_code=401, detail="Wrong email or password.")
        failed.pop(who, None)

    expiry = str(int(time.time() + LOGIN_HOURS * 3600))
    email_b64 = base64.urlsafe_b64encode(email.encode()).decode()
    response = JSONResponse({"ok": True, "email": email})
    https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    response.set_cookie(COOKIE, f"{expiry}.{email_b64}.{_sign(f'{expiry}.{email_b64}')}", max_age=LOGIN_HOURS * 3600,
                        httponly=True, secure=https, samesite="strict", path="/admin")
    return response


@router.post("/admin/logout", include_in_schema=False)
async def logout():
    response = JSONResponse({"ok": True})
    response.delete_cookie(COOKIE, path="/admin")
    return response


# ---------- GitHub ----------

def _github(method: str, path: str, body: dict | None = None):
    """One GitHub API call. Returns the JSON reply (None for 404)."""
    if not GITHUB_TOKEN or not GITHUB_REPO:
        raise HTTPException(status_code=503, detail="GITHUB_TOKEN or GITHUB_REPO is not set on the server.")
    request = urllib.request.Request(
        f"https://api.github.com/repos/{GITHUB_REPO}/contents/{urllib.parse.quote(path)}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {GITHUB_TOKEN}",
                 "Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2022-11-28",
                 "User-Agent": "chatbot-admin"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60, context=SSL) as reply:
            return json.loads(reply.read() or b"null")
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        detail = error.read().decode(errors="replace")[:300]
        print(f"GitHub {method} {path} failed ({error.code}): {detail}")
        message = {401: "The GitHub token is wrong or has expired.",
                   403: "The GitHub token is not allowed to write to this repo (needs Contents: Read and write)."}
        raise HTTPException(status_code=502, detail=message.get(error.code, f"GitHub said no ({error.code})."))
    except urllib.error.URLError as error:
        print(f"GitHub {method} {path} failed: {error}")
        raise HTTPException(status_code=502, detail="Could not reach GitHub. Try again.")


def _repo_files() -> list:
    """The files in data/uploads/ on GitHub: [{name, size, sha}]."""
    listing = _github("GET", UPLOADS_PATH) or []
    return [{"name": f["name"], "size": f["size"], "sha": f["sha"]}
            for f in listing if f.get("type") == "file" and f["name"].lower().endswith(ALLOWED_TYPES)]


def _safe_name(name: str) -> str:
    """'../My Price List (2026).PDF' -> 'My Price List _2026_.pdf'. Refuses other file types."""
    name = Path(name.replace("\\", "/")).name
    stem, suffix = os.path.splitext(name)
    suffix = suffix.lower()
    if suffix not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail=f"Only {', '.join(ALLOWED_TYPES)} files can be uploaded.")
    stem = re.sub(r"[^A-Za-z0-9 ._-]", "_", stem).strip(" .")[:100]
    if not stem:
        raise HTTPException(status_code=400, detail="Please give the file a name with letters or numbers.")
    return stem + suffix


# ---------- files ----------

@router.get("/admin/files", include_in_schema=False)
async def list_files(request: Request):
    """Every uploaded file with its state: Live (the bot reads it), Updating (committed, Render
    is rebuilding) or Being removed (deleted on GitHub, still in the running bot)."""
    email = _require_login(request)
    on_github = _repo_files()
    here = {p.name: p.stat().st_size for p in Path(UPLOADS_PATH).glob("*") if p.is_file()} \
        if Path(UPLOADS_PATH).exists() else {}
    files = [{"name": f["name"], "size": f["size"],
              "status": "live" if here.get(f["name"]) == f["size"] else "updating"} for f in on_github]
    github_names = {f["name"] for f in on_github}
    files += [{"name": n, "size": s, "status": "removing"} for n, s in here.items()
              if n not in github_names and n.lower().endswith(ALLOWED_TYPES)]
    return {"files": sorted(files, key=lambda f: f["name"].lower()), "repo": GITHUB_REPO, "email": email}


class Upload(BaseModel):
    name: str
    content: str  # the file, base64


@router.post("/admin/upload", include_in_schema=False)
async def upload(body: Upload, request: Request):
    email = _require_login(request)
    name = _safe_name(body.name)
    if len(body.content) > (MAX_FILE_MB * 1024 * 1024) * 4 // 3 + 4:
        raise HTTPException(status_code=400, detail=f"The file is too big (max {MAX_FILE_MB} MB).")
    try:
        data = base64.b64decode(body.content, validate=True)
    except ValueError:
        raise HTTPException(status_code=400, detail="The file could not be read. Try again.")
    if not data:
        raise HTTPException(status_code=400, detail="The file is empty.")

    # Same name already there: replace it (GitHub needs the old version's id for that)
    old = next((f for f in _repo_files() if f["name"] == name), None)
    commit = {"message": f"{'Replace' if old else 'Upload'} document {name} (admin page, by {email})",
              "content": base64.b64encode(data).decode()}
    if old:
        commit["sha"] = old["sha"]
    _github("PUT", f"{UPLOADS_PATH}/{name}", commit)
    print(f"Admin: {email} committed {name} ({len(data)} bytes) to {GITHUB_REPO}")
    return {"ok": True, "name": name, "replaced": bool(old)}


@router.delete("/admin/files/{name}", include_in_schema=False)
async def delete_file(name: str, request: Request):
    email = _require_login(request)
    name = _safe_name(name)
    old = next((f for f in _repo_files() if f["name"] == name), None)
    if not old:
        raise HTTPException(status_code=404, detail="That file is not in the repo (already deleted?).")
    _github("DELETE", f"{UPLOADS_PATH}/{name}",
            {"message": f"Delete document {name} (admin page, by {email})", "sha": old["sha"]})
    print(f"Admin: {email} deleted {name} from {GITHUB_REPO}")
    return {"ok": True}
