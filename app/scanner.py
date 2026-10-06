"""Task 1: repository scanner.

Turns a GitHub URL or an uploaded file into a list of safe, filtered, redacted
text files, plus a report of what was skipped and why.

The file is read top to bottom:
  1. Errors and data models
  2. URL parsing
  3. Which files to keep
  4. Hiding secrets
  5. Reading archives safely
  6. Talking to GitHub
  7. The two main functions: scan_github and scan_upload
"""

import gzip
import io
import re
import stat
import tarfile
import time
import zipfile
import zlib
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import partial
from pathlib import Path, PurePosixPath
from typing import IO, Literal
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field

from app.settings import Settings

# ---------------------------------------------------------------------------
# 1. Errors and data models
# ---------------------------------------------------------------------------


class ScanError(Exception):
    """Permanent failure: the user must change the input before retrying.

    Codes: invalid_url, not_found, ref_not_found, download_too_large,
    unsafe_archive, unsupported_upload, no_indexable_files, too_many_files,
    too_much_text.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class TransientScanError(Exception):
    """Temporary failure: the same input may work later.

    Codes: github_rate_limited, github_unavailable, timeout.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


FileKind = Literal["code", "documentation"]


class GitHubRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    owner: str
    repo: str
    ref: str | None = None


class ScannedFile(BaseModel):
    """A kept file. `text` is redacted and always uses "\\n" line endings."""

    path: str
    text: str
    file_kind: FileKind
    language: str
    byte_size: int
    line_count: int
    redaction_count: int


class ScanReport(BaseModel):
    entries_seen: int = 0
    files_kept: int = 0
    skipped: dict[str, int] = Field(default_factory=dict)
    secrets_redacted: int = 0
    total_bytes: int = 0


class ScanResult(BaseModel):
    commit_sha: str | None = None
    files: list[ScannedFile]
    report: ScanReport


# ---------------------------------------------------------------------------
# 2. URL parsing
# ---------------------------------------------------------------------------

GITHUB_URL = re.compile(
    r"https://github\.com/(?P<owner>[A-Za-z0-9._-]+)/(?P<repo>[A-Za-z0-9._-]+)"
    r"(?:/tree/(?P<ref>[A-Za-z0-9._/-]+?))?/?"
)


def parse_github_url(url: str) -> GitHubRef:
    """Accept only https://github.com/{owner}/{repo}, optionally with /tree/{ref}."""
    bad_url = ScanError(
        "invalid_url", "expected https://github.com/{owner}/{repo} or .../tree/{ref}"
    )
    match = GITHUB_URL.fullmatch(url.strip())
    if match is None:
        raise bad_url

    owner, repo, ref = match["owner"], match["repo"], match["ref"]
    if ref is None:
        repo = repo.removesuffix(".git")
    if owner in {".", ".."} or repo in {"", ".", ".."}:
        raise bad_url
    if ref is not None and (
        ref.startswith("/") or ref.endswith("/") or ".." in ref or "//" in ref
    ):
        raise bad_url
    return GitHubRef(owner=owner, repo=repo, ref=ref)


# ---------------------------------------------------------------------------
# 3. Which files to keep
# ---------------------------------------------------------------------------

DEPENDENCY_DIRS = {"node_modules", "vendor", ".venv", "venv", "__pycache__"}
BUILD_DIRS = {"dist", "build", "target", "out"}

CREDENTIAL_FILES = [
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*",
    "credentials*.json", ".npmrc", ".pypirc", ".netrc", ".git-credentials",
]  # fmt: skip

LOCKFILES = {
    "package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml",
    "bun.lockb", "poetry.lock", "pipfile.lock", "uv.lock", "pdm.lock", "cargo.lock",
    "composer.lock", "gemfile.lock", "go.sum", "packages.lock.json", "pubspec.lock",
    "mix.lock",
}  # fmt: skip

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".svg", ".tif", ".tiff",
    ".psd",
}  # fmt: skip

BINARY_EXTENSIONS = {
    ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a", ".lib", ".obj", ".class",
    ".pyc", ".pyo", ".pyd", ".wasm", ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt",
    ".pptx", ".woff", ".woff2", ".ttf", ".otf", ".eot", ".mp3", ".mp4", ".wav", ".ogg",
    ".avi", ".mov", ".mkv", ".webm", ".flac", ".sqlite", ".db", ".dat", ".npy", ".npz",
    ".pkl", ".pickle", ".parquet", ".onnx", ".pt", ".h5",
}  # fmt: skip

ARCHIVE_EXTENSIONS = {
    ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".zst", ".7z", ".rar", ".jar", ".war",
    ".ear", ".whl", ".egg", ".nupkg", ".apk", ".dmg", ".iso",
}  # fmt: skip

DOCUMENTATION_LANGUAGES = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".rst": "restructuredtext",
    ".txt": "text",
}

CODE_LANGUAGES = {
    ".py": "python", ".pyi": "python",
    ".ts": "typescript", ".tsx": "typescript", ".mts": "typescript", ".cts": "typescript",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".java": "java", ".kt": "kotlin", ".kts": "kotlin", ".scala": "scala",
    ".groovy": "groovy", ".gradle": "groovy", ".go": "go", ".rs": "rust", ".rb": "ruby",
    ".php": "php", ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp",
    ".hh": "cpp", ".hpp": "cpp", ".hxx": "cpp", ".cs": "csharp", ".fs": "fsharp",
    ".swift": "swift", ".m": "objective-c", ".dart": "dart", ".lua": "lua", ".r": "r",
    ".jl": "julia", ".ex": "elixir", ".exs": "elixir", ".erl": "erlang", ".hs": "haskell",
    ".ml": "ocaml", ".clj": "clojure", ".sh": "shell", ".bash": "shell", ".zsh": "shell",
    ".ps1": "powershell", ".sql": "sql", ".html": "html", ".htm": "html", ".css": "css",
    ".scss": "scss", ".less": "less", ".vue": "vue", ".svelte": "svelte", ".json": "json",
    ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".ini": "ini", ".cfg": "ini",
    ".xml": "xml", ".graphql": "graphql", ".gql": "graphql", ".proto": "protobuf",
    ".tf": "terraform",
}  # fmt: skip

CODE_FILENAMES = {"dockerfile": "dockerfile", "makefile": "makefile"}


def skip_reason(path: str) -> str | None:
    """Why this path is never indexed, or None if it may be kept."""
    parts = path.split("/")
    folders, name = parts[:-1], parts[-1].lower()
    extension = PurePosixPath(name).suffix

    if ".git" in folders or name == ".git":
        return "git"
    if any(folder in DEPENDENCY_DIRS for folder in folders):
        return "dependency_dir"
    if any(folder in BUILD_DIRS for folder in folders):
        return "build_output"
    if any(fnmatchcase(name, pattern) for pattern in CREDENTIAL_FILES):
        return "credential_file"
    if name in LOCKFILES:
        return "lockfile"
    if name.endswith((".min.js", ".min.css")):
        return "minified"
    if extension in IMAGE_EXTENSIONS:
        return "image"
    if extension in BINARY_EXTENSIONS:
        return "binary"
    if extension in ARCHIVE_EXTENSIONS:
        return "archive"
    return None


def file_type(path: str) -> tuple[FileKind, str] | None:
    """(file_kind, language) for a known extension, or None."""
    name = PurePosixPath(path).name.lower()
    extension = PurePosixPath(name).suffix
    if extension in DOCUMENTATION_LANGUAGES:
        return "documentation", DOCUMENTATION_LANGUAGES[extension]
    if extension in CODE_LANGUAGES:
        return "code", CODE_LANGUAGES[extension]
    if name in CODE_FILENAMES:
        return "code", CODE_FILENAMES[name]
    return None


# ---------------------------------------------------------------------------
# 4. Hiding secrets
# ---------------------------------------------------------------------------

PLACEHOLDER_PASSWORDS = {
    "password", "passwd", "pass", "pwd", "secret", "changeme", "example", "redacted",
}  # fmt: skip


def is_real_password(value: str) -> bool:
    """Skip obvious placeholders like ${DB_PASSWORD}, <password> or ****."""
    if value.startswith(("$", "{", "<", "%", "[")):
        return False
    if value.lower() in PLACEHOLDER_PASSWORDS:
        return False
    return len(set(value)) > 1


# (type, pattern). If a pattern has a group named "secret", only that part is
# replaced; otherwise the whole match is replaced.
SECRET_PATTERNS = [
    (
        "private_key",
        re.compile(
            r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
            r"[A-Za-z0-9+/=:,.\-\s]{64,}?"
            r"-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----"
        ),
    ),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}\b")),
    (
        "aws_secret_key",
        re.compile(
            r"(?i:aws_?secret_?access_?key)[\"']?\s*[:=]\s*[\"']?"
            r"(?P<secret>[A-Za-z0-9/+]{40})(?![A-Za-z0-9/+=])"
        ),
    ),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}\b")),
    ("github_token", re.compile(r"\bgithub_pat_[A-Za-z0-9]{22}_[A-Za-z0-9]{59}\b")),
    ("slack_token", re.compile(r"\bxox[abposr]-[0-9]{6,}-[A-Za-z0-9-]{8,}")),
    ("anthropic_key", re.compile(r"\bsk-ant-(?:api|admin)[0-9]{2}-[A-Za-z0-9_-]{80,}")),
    (
        "openai_key",
        re.compile(
            r"\bsk-(?:(?:proj|svcacct|admin)-[A-Za-z0-9_-]{40,}"
            r"|[A-Za-z0-9_-]{16,}T3BlbkFJ[A-Za-z0-9_-]{16,})"
        ),
    ),
    (
        "jwt",
        re.compile(
            r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
        ),
    ),
    (
        "url_password",
        re.compile(
            r"\b[A-Za-z][A-Za-z0-9+.-]*://[^\s/:@\"'<>]+:"
            r"(?P<secret>[^\s/@\"'<>]+)@[A-Za-z0-9\[]"
        ),
    ),
]


def redact(text: str) -> tuple[str, int]:
    """Replace secrets with [REDACTED:<type>]. Returns (new text, how many replaced).

    The number of lines never changes, because citations point at line numbers.
    """
    count = 0

    for kind, pattern in SECRET_PATTERNS:
        group = "secret" if "secret" in pattern.groupindex else 0

        def replace(
            match: re.Match[str], kind: str = kind, group: str | int = group
        ) -> str:
            nonlocal count
            secret = match.group(group)
            if kind == "url_password" and not is_real_password(secret):
                return match.group(0)
            count += 1
            # A multi-line secret keeps its line breaks so later lines don't move.
            placeholder = f"[REDACTED:{kind}]" + "\n" * secret.count("\n")
            start = match.start(group) - match.start()
            end = match.end(group) - match.start()
            whole = match.group(0)
            return whole[:start] + placeholder + whole[end:]

        text = pattern.sub(replace, text)

    return text, count


# ---------------------------------------------------------------------------
# 5. Reading archives safely
# ---------------------------------------------------------------------------

READ_CHUNK_BYTES = 64 * 1024
# In a .tar.gz we only roughly know how many compressed bytes one entry used, and
# tiny files compress extremely well, so the ratio is measured against at least
# this many compressed bytes.
RATIO_MIN_COMPRESSED_BYTES = 64 * 1024


@dataclass
class ArchiveEntry:
    """One entry of an archive. kind is file, directory, symlink, hard_link,
    special_file or encrypted. Only files have content."""

    path: str
    kind: str
    size: int = 0
    read: Callable[[], bytes] | None = None


def unsafe(message: str) -> ScanError:
    return ScanError("unsafe_archive", message)


def safe_path(name: str) -> str:
    """Clean up an archive path, rejecting anything that could escape the archive."""
    if "\x00" in name:
        raise unsafe("archive path contains a NUL byte")
    name = name.replace("\\", "/")
    if name.startswith("/"):
        raise unsafe("archive contains an absolute path")
    if re.match(r"[A-Za-z]:", name):
        raise unsafe("archive path contains a drive letter")
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise unsafe("archive path contains '..'")
    return "/".join(parts)


class ArchiveLimits:
    """Counts entries and expanded bytes, and stops on the limits from settings."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.entries = 0
        self.expanded = 0

    def count_entry(self) -> None:
        self.entries += 1
        if self.entries > self.settings.archive_max_entries:
            raise unsafe(
                f"archive has more than {self.settings.archive_max_entries} entries"
            )

    def add_expanded(self, size: int) -> None:
        self.expanded += size
        if self.expanded > self.settings.archive_max_expanded_bytes:
            limit = self.settings.archive_max_expanded_bytes
            raise unsafe(f"archive expands to more than {limit} bytes")

    def check_ratio(self, expanded: int, compressed: int) -> None:
        ratio = self.settings.archive_max_compression_ratio
        if expanded > ratio * max(compressed, RATIO_MIN_COMPRESSED_BYTES):
            raise unsafe(
                f"archive entry expands more than {ratio} times its compressed size"
            )


class TarFileReader:
    """Reads one file from a .tar.gz in pieces, checking the compression ratio as it goes."""

    def __init__(
        self,
        content: IO[bytes],
        limits: ArchiveLimits,
        compressed_position: Callable[[], int],
    ) -> None:
        self.content = content
        self.limits = limits
        self.compressed_position = compressed_position
        self.start = compressed_position()
        self.expanded = 0

    def pieces(self) -> Iterator[bytes]:
        while piece := self.content.read(READ_CHUNK_BYTES):
            self.expanded += len(piece)
            used = self.compressed_position() - self.start
            self.limits.check_ratio(self.expanded, used)
            yield piece

    def read_all(self) -> bytes:
        return b"".join(self.pieces())

    def skip_rest(self) -> None:
        """Whatever was not read still has to be decompressed, under the same checks."""
        for _ in self.pieces():
            pass


def read_tar_entries(
    stream: IO[bytes],
    compressed_position: Callable[[], int],
    settings: Settings,
) -> Iterator[ArchiveEntry]:
    """Yield entries of a GitHub .tar.gz, one at a time, without the top-level folder.

    `compressed_position` says how many downloaded bytes were used so far; it is
    used to stop decompression bombs while streaming.
    """
    limits = ArchiveLimits(settings)
    top_folder: str | None = None

    with tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for member in tar:
            limits.count_entry()
            path = safe_path(member.name)

            # GitHub puts everything inside one folder like "owner-repo-1a2b3c4/".
            if path:
                head, _, path = path.partition("/")
                if top_folder is None:
                    top_folder = head
                elif head != top_folder:
                    raise unsafe("archive has more than one top-level folder")

            if member.issym():
                yield ArchiveEntry(path, "symlink")
                continue
            if member.islnk():
                yield ArchiveEntry(path, "hard_link")
                continue
            if member.isdir():
                yield ArchiveEntry(path, "directory")
                continue
            content = tar.extractfile(member) if member.isreg() else None
            if content is None:
                yield ArchiveEntry(path, "special_file")
                continue

            limits.add_expanded(member.size)
            reader = TarFileReader(content, limits, compressed_position)
            yield ArchiveEntry(path, "file", member.size, reader.read_all)
            reader.skip_rest()


def zip_entry_kind(info: zipfile.ZipInfo) -> str:
    if info.is_dir():
        return "directory"
    file_type_bits = stat.S_IFMT(info.external_attr >> 16)
    if file_type_bits == stat.S_IFLNK:
        return "symlink"
    # Many zip tools store only permission bits, with no file type at all.
    if file_type_bits not in (0, stat.S_IFREG):
        return "special_file"
    if info.flag_bits & 0x1:
        return "encrypted"
    return "file"


def read_zip_file(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    try:
        with archive.open(info) as member:
            data = member.read(info.file_size + 1)
    except (zipfile.BadZipFile, zlib.error, NotImplementedError, EOFError) as error:
        raise ScanError(
            "unsupported_upload", "a zip entry could not be read"
        ) from error
    if len(data) > info.file_size:
        raise unsafe("zip entry is larger than its declared size")
    return data


def read_zip_entries(data: bytes, settings: Settings) -> Iterator[ArchiveEntry]:
    """Yield entries of an uploaded zip. Every entry is checked before any is read."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, EOFError, ValueError) as error:
        raise ScanError(
            "unsupported_upload", "upload is not a valid zip file"
        ) from error

    limits = ArchiveLimits(settings)
    with archive:
        checked = []
        for info in archive.infolist():
            limits.count_entry()
            path = safe_path(info.filename)
            kind = zip_entry_kind(info)
            if kind == "file":
                limits.add_expanded(info.file_size)
                limits.check_ratio(info.file_size, info.compress_size)
            checked.append((info, path, kind))

        for info, path, kind in checked:
            if kind == "file":
                reader = partial(read_zip_file, archive, info)
                yield ArchiveEntry(path, "file", info.file_size, reader)
            else:
                yield ArchiveEntry(path, kind)


# ---------------------------------------------------------------------------
# 6. Talking to GitHub
# ---------------------------------------------------------------------------

API_HOST = "api.github.com"
CODELOAD_HOST = "codeload.github.com"
MAX_REDIRECTS = 5
REQUEST_TIMEOUT_SECONDS = 30.0
NOT_FOUND_MESSAGE = "repository not found or not public"


class DownloadStream(io.RawIOBase):
    """Lets tarfile read the download piece by piece, with a size and time limit."""

    def __init__(
        self, chunks: Iterator[bytes], max_bytes: int, deadline: float
    ) -> None:
        self.chunks = chunks
        self.max_bytes = max_bytes
        self.deadline = deadline
        self.pending = bytearray()
        self.position = 0  # downloaded bytes so far

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: bytearray | memoryview) -> int:  # type: ignore[override]
        while not self.pending:
            if time.monotonic() > self.deadline:
                raise TransientScanError("timeout", "GitHub download timed out")
            chunk = next(self.chunks, None)
            if chunk is None:
                return 0
            self.position += len(chunk)
            if self.position > self.max_bytes:
                raise ScanError(
                    "download_too_large",
                    f"repository archive is larger than {self.max_bytes} bytes",
                )
            self.pending += chunk
        size = min(len(buffer), len(self.pending))
        buffer[:size] = self.pending[:size]
        del self.pending[:size]
        return size


def github_get(
    client: httpx.Client,
    url: str,
    settings: Settings,
    deadline: float,
    accept: str,
    stream: bool = False,
) -> httpx.Response:
    """GET from GitHub. Redirects are followed only to the two GitHub hosts."""
    target = httpx.URL(url)
    for _ in range(MAX_REDIRECTS + 1):
        allowed_host = target.host in (API_HOST, CODELOAD_HOST)
        if (
            target.scheme != "https"
            or not allowed_host
            or target.port not in (None, 443)
        ):
            raise TransientScanError(
                "github_unavailable",
                "GitHub redirected to a host outside the allowlist",
            )

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TransientScanError("timeout", "GitHub request timed out")

        headers = {"Accept": accept, "User-Agent": "codebase-assistant-scanner"}
        if target.host == API_HOST:
            headers["X-GitHub-Api-Version"] = "2022-11-28"
            if settings.github_token is not None:
                token = settings.github_token.get_secret_value()
                headers["Authorization"] = f"Bearer {token}"

        request = client.build_request(
            "GET",
            target,
            headers=headers,
            timeout=httpx.Timeout(min(REQUEST_TIMEOUT_SECONDS, remaining)),
        )
        response = client.send(request, stream=stream, follow_redirects=False)
        if not response.is_redirect:
            return response
        response.close()
        target = target.join(response.headers["location"])
    raise TransientScanError("github_unavailable", "too many redirects from GitHub")


def is_rate_limited(response: httpx.Response) -> bool:
    if response.status_code == 429:
        return True
    return response.status_code == 403 and (
        response.headers.get("x-ratelimit-remaining") == "0"
        or "retry-after" in response.headers
    )


def check_status(response: httpx.Response) -> None:
    status = response.status_code
    if status == 200:
        return
    if is_rate_limited(response):
        raise TransientScanError("github_rate_limited", "GitHub rate limit reached")
    if status in (403, 404, 451):
        raise ScanError("not_found", NOT_FOUND_MESSAGE)
    raise TransientScanError("github_unavailable", f"GitHub returned status {status}")


def resolve_commit(
    client: httpx.Client, ref: GitHubRef, settings: Settings, deadline: float
) -> str:
    """Turn the requested branch or tag (or the default branch) into a commit SHA."""
    repo_url = f"https://{API_HOST}/repos/{ref.owner}/{ref.repo}"
    response = github_get(
        client, repo_url, settings, deadline, "application/vnd.github+json"
    )
    check_status(response)
    branch = ref.ref or response.json().get("default_branch")
    if not isinstance(branch, str) or not branch:
        raise TransientScanError(
            "github_unavailable", "GitHub did not return a default branch"
        )

    commit_url = f"{repo_url}/commits/{quote(branch, safe='/')}"
    response = github_get(
        client, commit_url, settings, deadline, "application/vnd.github.sha"
    )
    if response.status_code in (404, 422) and not is_rate_limited(response):
        raise ScanError("ref_not_found", f"ref {branch!r} not found in the repository")
    if response.status_code == 409:
        raise ScanError("no_indexable_files", "repository is empty")
    check_status(response)

    sha = response.text.strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise TransientScanError(
            "github_unavailable", "GitHub returned an unexpected commit"
        )
    return sha


@contextmanager
def download_tarball(
    client: httpx.Client, ref: GitHubRef, sha: str, settings: Settings, deadline: float
) -> Iterator[DownloadStream]:
    """Open the .tar.gz of one commit as a stream."""
    url = f"https://{CODELOAD_HOST}/{ref.owner}/{ref.repo}/tar.gz/{sha}"
    response = github_get(
        client, url, settings, deadline, "application/x-gzip", stream=True
    )
    try:
        check_status(response)
        size = response.headers.get("content-length", "")
        if size.isdigit() and int(size) > settings.github_max_download_bytes:
            raise ScanError(
                "download_too_large",
                f"repository archive is larger than {settings.github_max_download_bytes} bytes",
            )
        yield DownloadStream(
            response.iter_bytes(), settings.github_max_download_bytes, deadline
        )
    finally:
        response.close()


# ---------------------------------------------------------------------------
# 7. The two main functions
# ---------------------------------------------------------------------------


def scan_github(
    ref: GitHubRef, settings: Settings, client: httpx.Client | None = None
) -> ScanResult:
    """Find the commit, download it, and return the kept, redacted files.

    `client` is only passed by tests, to fake GitHub.
    """
    deadline = time.monotonic() + settings.github_timeout_seconds
    own_client = client is None
    if client is None:
        client = httpx.Client(trust_env=False)
    try:
        sha = resolve_commit(client, ref, settings, deadline)
        with download_tarball(client, ref, sha, settings, deadline) as stream:
            entries = read_tar_entries(stream, lambda: stream.position, settings)
            with closing(entries):
                files, report = collect_files(entries, settings, allow_code=True)
    except httpx.TimeoutException as error:
        raise TransientScanError("timeout", "GitHub request timed out") from error
    except httpx.TransportError as error:
        raise TransientScanError(
            "github_unavailable", "could not reach GitHub"
        ) from error
    except (tarfile.TarError, EOFError, zlib.error, gzip.BadGzipFile) as error:
        raise TransientScanError(
            "github_unavailable", "downloaded archive is corrupt"
        ) from error
    finally:
        if own_client:
            client.close()
    return ScanResult(commit_sha=sha, files=files, report=report)


def scan_upload(filename: str, data: bytes, settings: Settings) -> ScanResult:
    """Scan an uploaded .zip or a single .md/.markdown/.rst/.txt file.

    Uploads keep documentation only; code is indexed only from GitHub.
    """
    name = PurePosixPath(filename.replace("\\", "/")).name
    extension = PurePosixPath(name).suffix.lower()
    if extension != ".zip" and extension not in DOCUMENTATION_LANGUAGES:
        raise ScanError(
            "unsupported_upload",
            "upload must be one of: .md, .markdown, .rst, .txt, .zip",
        )
    if len(data) > settings.upload_max_bytes:
        raise ScanError(
            "download_too_large",
            f"upload is larger than {settings.upload_max_bytes} bytes",
        )
    if not data:
        raise ScanError("unsupported_upload", "upload is empty")

    if extension == ".zip":
        entries = read_zip_entries(data, settings)
    else:
        entries = iter([ArchiveEntry(safe_path(name), "file", len(data), lambda: data)])
    files, report = collect_files(entries, settings, allow_code=False)
    return ScanResult(files=files, report=report)


def decode_text(data: bytes) -> str | None:
    """UTF-8 text with "\\n" line endings, or None if it is not UTF-8."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def count_lines(text: str) -> int:
    if not text:
        return 0
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def collect_files(
    entries: Iterator[ArchiveEntry], settings: Settings, allow_code: bool
) -> tuple[list[ScannedFile], ScanReport]:
    """Go through archive entries, keep the useful ones, and count the rest."""
    report = ScanReport()
    files: dict[str, ScannedFile] = {}

    def skip(reason: str) -> None:
        report.skipped[reason] = report.skipped.get(reason, 0) + 1

    for entry in entries:
        report.entries_seen += 1
        if entry.kind != "file" or entry.read is None:
            skip(entry.kind)
            continue
        if not entry.path:
            raise ScanError(
                "unsafe_archive", "archive contains a file with an empty path"
            )

        reason = skip_reason(entry.path)
        kind = file_type(entry.path)
        if reason is None and (kind is None or (kind[0] == "code" and not allow_code)):
            reason = "unsupported_type"
        if reason is None and entry.size > settings.scan_max_file_bytes:
            reason = "too_large"
        if reason is None and entry.path in files:
            reason = "duplicate_path"
        if reason is not None or kind is None:
            skip(reason or "unsupported_type")
            continue

        data = entry.read()
        text = decode_text(data)
        if text is None:
            skip("not_utf8")
            continue
        if "\x00" in text:
            skip("binary")
            continue

        text, redaction_count = redact(text)
        files[entry.path] = ScannedFile(
            path=entry.path,
            text=text,
            file_kind=kind[0],
            language=kind[1],
            byte_size=len(data),
            line_count=count_lines(text),
            redaction_count=redaction_count,
        )
        report.files_kept += 1
        report.total_bytes += len(data)
        report.secrets_redacted += redaction_count

        if report.files_kept > settings.scan_max_files:
            raise ScanError(
                "too_many_files", f"more than {settings.scan_max_files} files to index"
            )
        if report.total_bytes > settings.scan_max_total_text_bytes:
            raise ScanError(
                "too_much_text",
                f"more than {settings.scan_max_total_text_bytes} bytes of text to index",
            )

    if not files:
        raise ScanError("no_indexable_files", "no indexable files found")
    return sorted(files.values(), key=lambda file: file.path), report


def scan_tree(
    root: Path, settings: Settings, *, allow_code: bool, commit_sha: str
) -> ScanResult:
    """Scan a pinned directory with the same filters as an archive."""
    entries: list[ArchiveEntry] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        data = path.read_bytes()
        relative = path.relative_to(root).as_posix()
        entries.append(
            ArchiveEntry(relative, "file", len(data), lambda data=data: data)
        )
    files, report = collect_files(iter(entries), settings, allow_code=allow_code)
    return ScanResult(commit_sha=commit_sha, files=files, report=report)
