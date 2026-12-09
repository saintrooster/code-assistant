"""Download a repository, cut it into chunks, and store the index."""

import gzip
import io
import os
import re
import signal
import stat
import tarfile
import threading
import time
import uuid
import zipfile
import zlib
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from fnmatch import fnmatchcase
from functools import partial
from pathlib import Path, PurePosixPath
from typing import IO, Literal, Protocol
from urllib.parse import quote

import httpx
import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.orm import Session, sessionmaker
from tree_sitter import Language, Node, Parser

from app.db import (
    CodeChunk,
    File,
    IndexJob,
    Repository,
    SourceUpload,
)
from app.describe import DescribeItem, Describer, DescribeResult, describable
from app.providers import (
    LLM,
    Embedder,
    EmbeddingBatch,
    EmbeddingError,
)
from app.settings import Settings, count_tokens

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


def may_keep_file(
    path: str, size: int, settings: Settings, *, allow_code: bool
) -> bool:
    """True when this entry might be indexed.

    Pictures, binaries, and other skipped files do not count toward the
    archive size limit, so one of them cannot fail the whole repository.
    """
    if not path or skip_reason(path) is not None:
        return False
    kind = file_type(path)
    if kind is None or (kind[0] == "code" and not allow_code):
        return False
    return size <= settings.scan_max_file_bytes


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

            if may_keep_file(path, member.size, settings, allow_code=True):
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
                if may_keep_file(path, info.file_size, settings, allow_code=False):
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
            token = (
                settings.github_token.get_secret_value()
                if settings.github_token is not None
                else ""
            )
            if token:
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


def _hidden_dir(name: str) -> bool:
    """Dependency and tool folders are not source. Skip them before reading."""
    return (
        name.startswith(".")
        or name in DEPENDENCY_DIRS
        or name in BUILD_DIRS
        or name in {"__pycache__", ".pytest_cache", ".ruff_cache"}
    )


def scan_tree(
    root: Path, settings: Settings, *, allow_code: bool, commit_sha: str
) -> ScanResult:
    """Scan a pinned directory with the same filters as an archive."""
    entries: list[ArchiveEntry] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if not _hidden_dir(name))
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if not path.is_file():
                continue
            data = path.read_bytes()
            relative = path.relative_to(root).as_posix()
            entries.append(
                ArchiveEntry(relative, "file", len(data), lambda data=data: data)
            )
    files, report = collect_files(iter(entries), settings, allow_code=allow_code)
    return ScanResult(commit_sha=commit_sha, files=files, report=report)


MAX_CHUNK_TOKENS = 800
WINDOW_LINES = 80
WINDOW_OVERLAP = 10

MAX_MAP_TOKENS = 2_000
MAX_README_TOKENS = 300
MAX_DIRECTORY_DEPTH = 4
LARGE_DIRECTORY_FILES = 20

# ---------------------------------------------------------------------------
# 1. The Chunk model and small text helpers
# ---------------------------------------------------------------------------

SymbolKind = Literal["function", "class", "method"]


class Chunk(BaseModel):
    """One piece of a file. `text` is exactly lines start_line..end_line (1-based)."""

    path: str
    ordinal: int
    chunk_kind: Literal["code", "documentation"]
    symbol_name: str | None = None
    symbol_kind: SymbolKind | None = None
    section_title: str | None = None
    start_line: int
    end_line: int
    text: str
    token_count: int
    identifiers: str


@dataclass
class Span:
    """A line range before it becomes a Chunk."""

    start: int
    end: int
    symbol_name: str | None = None
    symbol_kind: SymbolKind | None = None
    section_title: str | None = None


def split_identifiers(text: str) -> str:
    """Split names into lowercase words: create_agent -> "create agent",
    StateGraph -> "state graph", HTTPClient -> "http client"."""
    words: list[str] = []
    for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        for piece in name.split("_"):
            piece = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", piece)
            piece = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", piece)
            words.extend(piece.split())
    return " ".join(word.lower() for word in words)


def split_lines(text: str) -> list[str]:
    """Lines of a file. A trailing newline does not add an empty last line."""
    if not text:
        return []
    lines = text.split("\n")
    if text.endswith("\n"):
        lines.pop()
    return lines


def lines_text(lines: list[str], start: int, end: int) -> str:
    return "\n".join(lines[start - 1 : end])


def has_content(lines: list[str], start: int, end: int) -> bool:
    return any(line.strip() for line in lines[start - 1 : end])


def fits(lines: list[str], start: int, end: int) -> bool:
    return count_tokens(lines_text(lines, start, end)) <= MAX_CHUNK_TOKENS


# ---------------------------------------------------------------------------
# 2. Cutting long spans into windows
# ---------------------------------------------------------------------------


def make_windows(
    lines: list[str], start: int, end: int, fences: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """80-line windows with 10 lines of overlap, each within the token cap.

    `fences` are Markdown code blocks (first line, last line). A window never
    starts or ends inside one, unless the block alone is over the cap.
    """
    whole_fences = [
        (a, b) for a, b in fences if b >= start and a <= end and fits(lines, a, b)
    ]

    def fence_at(line: int) -> tuple[int, int] | None:
        return next(((a, b) for a, b in whole_fences if a <= line <= b), None)

    windows: list[tuple[int, int]] = []
    pos = start
    while pos <= end:
        last = min(pos + WINDOW_LINES - 1, end)

        # Don't cut a code block: take all of it if it fits, or stop before it.
        fence = fence_at(pos)
        if fence is not None:
            last = fence[1]
        else:
            for a, b in whole_fences:
                if pos < a <= last < b:
                    last = b if fits(lines, pos, b) else a - 1
                    break
        last = min(last, end)

        # Shrink until the window fits the token cap.
        while last > pos and not fits(lines, pos, last):
            last -= 1
            fence = fence_at(last)
            if fence is not None:
                last = fence[0] - 1 if fence[0] > pos else fence[1]
                break
        last = max(last, pos)

        windows.append((pos, last))
        if last >= end:
            break

        # The next window starts 10 lines back, but never inside a code block.
        next_pos = last - WINDOW_OVERLAP + 1
        if next_pos <= pos:
            next_pos = last + 1
        fence = next(((a, b) for a, b in whole_fences if a < next_pos <= b), None)
        pos = fence[1] + 1 if fence else next_pos
    return windows


def split_span(
    lines: list[str],
    span: Span,
    always_window: bool,
    fences: list[tuple[int, int]] | None = None,
) -> list[Span]:
    """Keep a span whole if it fits; otherwise cut it into windows with the same name.

    With always_window=True (plain files) a span longer than 80 lines is cut too.
    """
    if span.start > span.end:
        return []
    short = span.end - span.start + 1 <= WINDOW_LINES
    if fits(lines, span.start, span.end) and (short or not always_window):
        return [span]
    return [
        Span(a, b, span.symbol_name, span.symbol_kind, span.section_title)
        for a, b in make_windows(lines, span.start, span.end, fences or [])
    ]


# ---------------------------------------------------------------------------
# 3. Code: functions and classes found with tree-sitter
# ---------------------------------------------------------------------------

PARSERS = {
    "python": Parser(Language(tree_sitter_python.language())),
    "javascript": Parser(Language(tree_sitter_javascript.language())),
    "typescript": Parser(Language(tree_sitter_typescript.language_typescript())),
    "tsx": Parser(Language(tree_sitter_typescript.language_tsx())),
}
PARSER_BY_EXTENSION = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
}

FUNCTION_NODES = {
    "function_declaration",
    "function_definition",
    "function_expression",
    "generator_function",
    "generator_function_declaration",
}
CLASS_NODES = {
    "abstract_class_declaration",
    "class",
    "class_declaration",
    "class_definition",
}
METHOD_NODES = {"abstract_method_signature", "function_definition", "method_definition"}
FUNCTION_VALUES = {
    "arrow_function",
    "function",
    "function_expression",
    "generator_function",
}
VARIABLE_NODES = {"lexical_declaration", "variable_declaration"}


def node_lines(node: Node) -> tuple[int, int]:
    """1-based first and last line of a tree-sitter node."""
    start = node.start_point.row + 1
    end_row = node.end_point.row
    # A node that ends at column 0 really ended on the line before.
    if node.end_point.column == 0 and end_row > node.start_point.row:
        end_row -= 1
    return start, max(end_row + 1, start)


def node_name(node: Node) -> str | None:
    name = node.child_by_field_name("name")
    return name.text.decode() if name is not None and name.text else None


def unwrap(node: Node) -> Node:
    """Look inside `export ...` and `@decorator` wrappers to find the real definition."""
    if node.type == "export_statement":
        node = (
            node.child_by_field_name("declaration")
            or node.child_by_field_name("value")
            or node
        )
    if node.type == "decorated_definition":
        node = node.child_by_field_name("definition") or node
    return node


def arrow_function_name(node: Node) -> str | None:
    """`const helper = () => ...` counts as a function named helper."""
    if node.type not in VARIABLE_NODES:
        return None
    declarators = [
        child for child in node.named_children if child.type == "variable_declarator"
    ]
    if len(declarators) != 1:
        return None
    value = declarators[0].child_by_field_name("value")
    if value is None or value.type not in FUNCTION_VALUES:
        return None
    return node_name(declarators[0])


def class_spans(
    outer: Node, definition: Node, name: str, lines: list[str]
) -> list[Span]:
    """The whole class if it fits; otherwise one span per method, named Class.method."""
    start, end = node_lines(outer)
    if fits(lines, start, end):
        return [Span(start, end, name, "class")]

    body = definition.child_by_field_name("body")
    members: list[Span] = []
    for child in body.named_children if body is not None else []:
        inner = unwrap(child)
        member_name = node_name(inner)
        if inner.type in CLASS_NODES:
            members.extend(
                class_spans(child, inner, f"{name}.{member_name or 'Class'}", lines)
            )
        elif inner.type in METHOD_NODES and member_name:
            a, b = node_lines(child)
            members.append(Span(a, b, f"{name}.{member_name}", "method"))
    return members or [Span(start, end, name, "class")]


def find_symbols(text: str, parser_name: str, lines: list[str]) -> list[Span] | None:
    """Top-level functions and classes, or None if the file has a syntax error."""
    tree = PARSERS[parser_name].parse(text.encode())
    if tree.root_node.has_error:
        return None

    symbols: list[Span] = []
    for node in tree.root_node.named_children:
        definition = unwrap(node)
        start, end = node_lines(node)
        if definition.type in CLASS_NODES:
            name = node_name(definition) or "default"
            symbols.extend(class_spans(node, definition, name, lines))
        elif definition.type in FUNCTION_NODES:
            symbols.append(
                Span(start, end, node_name(definition) or "default", "function")
            )
        elif name := arrow_function_name(definition):
            symbols.append(Span(start, end, name, "function"))
    return symbols


def fill_gaps(symbols: list[Span], lines: list[str]) -> list[Span]:
    """Symbols in order, plus one span for the code between them (imports, constants)."""
    spans: list[Span] = []
    cursor = 1
    for symbol in sorted(symbols, key=lambda span: (span.start, span.end)):
        if symbol.start > cursor and has_content(lines, cursor, symbol.start - 1):
            spans.append(Span(cursor, symbol.start - 1))
        start = max(symbol.start, cursor)
        if start <= symbol.end:
            spans.append(
                Span(start, symbol.end, symbol.symbol_name, symbol.symbol_kind)
            )
            cursor = symbol.end + 1
    if cursor <= len(lines) and has_content(lines, cursor, len(lines)):
        spans.append(Span(cursor, len(lines)))
    return spans


# ---------------------------------------------------------------------------
# 4. Documentation: Markdown and reStructuredText headings
# ---------------------------------------------------------------------------

ATX_HEADING = re.compile(r"^(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
SETEXT_UNDERLINE = re.compile(r"^(=+|-+)[ \t]*$")
FENCE_OPEN = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")


def find_fences(lines: list[str]) -> list[tuple[int, int]]:
    """Fenced code blocks (```), as (first line, last line)."""
    fences: list[tuple[int, int]] = []
    opened_at: int | None = None
    marker = ""
    for number, line in enumerate(lines, start=1):
        if opened_at is None:
            match = FENCE_OPEN.match(line)
            if match:
                opened_at, marker = number, match.group(1)
        elif line.strip().startswith(marker) and set(line.strip()) == {marker[0]}:
            fences.append((opened_at, number))
            opened_at = None
    if opened_at is not None:
        fences.append((opened_at, len(lines)))
    return fences


def markdown_headings(lines: list[str], fences: list[tuple[int, int]]) -> list[tuple]:
    """(line, level, title) for `# Title` and underlined (=== / ---) headings."""
    in_fence = {line for a, b in fences for line in range(a, b + 1)}
    headings = []
    for number, line in enumerate(lines, start=1):
        if number in in_fence:
            continue
        atx = ATX_HEADING.match(line)
        if atx:
            headings.append((number, len(atx.group(1)), atx.group(2).strip()))
        elif SETEXT_UNDERLINE.match(line) and number > 1 and number - 1 not in in_fence:
            title = lines[number - 2]
            if (
                title.strip()
                and not title[0].isspace()
                and not ATX_HEADING.match(title)
            ):
                level = 1 if line.startswith("=") else 2
                headings.append((number - 1, level, title.strip()))
    return headings


def rst_adornment(line: str) -> str | None:
    """The character of an RST underline like "=====", or None."""
    line = line.rstrip()
    if (
        len(line) < 3
        or line != line.lstrip()
        or len(set(line)) != 1
        or line[0].isalnum()
    ):
        return None
    return line[0]


def rst_headings(lines: list[str]) -> list[tuple]:
    """(line, level, title). The first adornment character seen is level 1, and so on."""

    def is_title(line: str) -> bool:
        return (
            bool(line.strip()) and not line[0].isspace() and rst_adornment(line) is None
        )

    found = []
    i = 0
    while i < len(lines):
        char = rst_adornment(lines[i])
        overlined = (
            char
            and i + 2 < len(lines)
            and rst_adornment(lines[i + 2]) == char
            and is_title(lines[i + 1])
            and len(lines[i].strip()) >= len(lines[i + 1].strip())
        )
        if overlined:
            found.append((i + 1, "over" + char, lines[i + 1].strip()))
            i += 3
            continue
        underlined = (
            char
            and i > 0
            and is_title(lines[i - 1])
            and len(lines[i].strip()) >= len(lines[i - 1].strip())
        )
        if underlined:
            found.append((i, char, lines[i - 1].strip()))
        i += 1

    levels: dict[str, int] = {}
    return [
        (line, levels.setdefault(style, len(levels) + 1), title)
        for line, style, title in found
    ]


def heading_sections(headings: list[tuple], line_count: int) -> list[Span]:
    """One span per heading, titled with the heading path: "Guide > Setup"."""
    if not headings:
        return [Span(1, line_count)]
    spans: list[Span] = []
    if headings[0][0] > 1:
        spans.append(Span(1, headings[0][0] - 1))
    path: list[tuple[int, str]] = []
    for i, (line, level, title) in enumerate(headings):
        while path and path[-1][0] >= level:
            path.pop()
        path.append((level, title))
        end = headings[i + 1][0] - 1 if i + 1 < len(headings) else line_count
        title_path = " > ".join(part for _, part in path if part)
        spans.append(Span(line, end, section_title=title_path))
    return spans


# ---------------------------------------------------------------------------
# 5. chunk_file: the main function
# ---------------------------------------------------------------------------


def chunk_file(file: ScannedFile) -> list[Chunk]:
    """Split one scanned file into chunks. Every non-empty line ends up in a chunk."""
    lines = split_lines(file.text)
    if not lines:
        return []
    whole_file = Span(1, len(lines))
    parser_name = PARSER_BY_EXTENSION.get(PurePosixPath(file.path).suffix.lower())

    if parser_name is not None:
        symbols = find_symbols(file.text, parser_name, lines)
        if symbols is None:  # syntax error: plain windows for this file only
            spans = split_span(lines, whole_file, always_window=True)
        else:
            spans = [
                piece
                for span in fill_gaps(symbols, lines)
                for piece in split_span(lines, span, always_window=False)
            ]
    elif file.language in ("markdown", "restructuredtext"):
        fences = find_fences(lines) if file.language == "markdown" else []
        if file.language == "markdown":
            headings = markdown_headings(lines, fences)
        else:
            headings = rst_headings(lines)
        spans = [
            piece
            for section in heading_sections(headings, len(lines))
            if has_content(lines, section.start, section.end)
            for piece in split_span(lines, section, always_window=False, fences=fences)
        ]
    else:
        spans = split_span(lines, whole_file, always_window=True)

    chunks = []
    for ordinal, span in enumerate(spans):
        text = lines_text(lines, span.start, span.end)
        chunks.append(
            Chunk(
                path=file.path,
                ordinal=ordinal,
                chunk_kind=file.file_kind,
                symbol_name=span.symbol_name,
                symbol_kind=span.symbol_kind,
                section_title=span.section_title,
                start_line=span.start,
                end_line=span.end,
                text=text,
                token_count=count_tokens(text),
                identifiers=split_identifiers(text),
            )
        )
    return chunks


# ---------------------------------------------------------------------------
# 6. build_repo_map: the repository outline
# ---------------------------------------------------------------------------


def build_repo_map(files: list[ScannedFile], chunks: list[Chunk]) -> str:
    """A short outline: folder tree, symbols per file, and the README opening.

    At most 2,000 tokens, and the same input always gives the same text.
    When it is too long, symbols are cut first, then the tree. The README
    opening stays, because it is what answers what the project is.
    """
    tree = directory_tree(files)
    symbols = symbol_list(files, chunks)
    readme = readme_opening(files)

    symbols = keep_what_fits(symbols, lambda part: join_map(tree, part, readme))
    tree = keep_what_fits(tree, lambda part: join_map(part, symbols, readme))
    readme = keep_what_fits(readme, lambda part: join_map(tree, symbols, part))
    return join_map(tree, symbols, readme)


def join_map(tree: str, symbols: str, readme: str) -> str:
    parts = []
    if tree:
        parts.append("Directory:\n" + tree)
    if symbols:
        parts.append("Symbols:\n" + symbols)
    if readme:
        parts.append("README:\n" + readme)
    return "\n\n".join(parts)


def keep_what_fits(part: str, render) -> str:
    """The longest beginning of `part` (whole lines) for which the map fits the budget."""
    lines = part.split("\n") if part else []
    # Binary search for the number of lines to keep: fast even for thousands of lines.
    low, high = 0, len(lines)
    while low < high:
        middle = (low + high + 1) // 2
        if count_tokens(render("\n".join(lines[:middle]))) <= MAX_MAP_TOKENS:
            low = middle
        else:
            high = middle - 1
    return "\n".join(lines[:low])


def directory_tree(files: list[ScannedFile]) -> str:
    """Folders to depth 4. Big folders (over 20 files) and deeper ones show a count."""
    root: dict = {}
    for file in files:
        node = root
        *folders, name = file.path.split("/")
        for folder in folders:
            node = node.setdefault(folder + "/", {})
        node[name] = None

    def count_files(node: dict) -> int:
        return sum(
            1 if child is None else count_files(child) for child in node.values()
        )

    def render(node: dict, depth: int, indent: str) -> list[str]:
        out = []
        for name in sorted(node, key=lambda key: key.rstrip("/")):
            child = node[name]
            if child is None:
                out.append(indent + name)
                continue
            total = count_files(child)
            if depth + 1 > MAX_DIRECTORY_DEPTH or total > LARGE_DIRECTORY_FILES:
                out.append(
                    f"{indent}{name} ({total} {'file' if total == 1 else 'files'})"
                )
            else:
                out.append(indent + name)
                out.extend(render(child, depth + 1, indent + "  "))
        return out

    return "\n".join(render(root, 0, ""))


def symbol_list(files: list[ScannedFile], chunks: list[Chunk]) -> str:
    """`path: Name1, Name2` per file, starting with the folders that have the most files."""

    def top_folder(path: str) -> str:
        return path.split("/", 1)[0] if "/" in path else ""

    files_per_folder: dict[str, int] = {}
    for file in files:
        folder = top_folder(file.path)
        files_per_folder[folder] = files_per_folder.get(folder, 0) + 1

    names_per_path: dict[str, list[str]] = {}
    for chunk in sorted(chunks, key=lambda c: (c.path, c.start_line, c.ordinal)):
        if not chunk.symbol_name:
            continue
        # A class split into methods still shows up once, by its class name.
        name = chunk.symbol_name.split(".", 1)[0]
        names = names_per_path.setdefault(chunk.path, [])
        if name not in names:
            names.append(name)

    order = sorted(
        names_per_path, key=lambda p: (-files_per_folder.get(top_folder(p), 0), p)
    )
    return "\n".join(f"{path}: {', '.join(names_per_path[path])}" for path in order)


def readme_opening(files: list[ScannedFile]) -> str:
    """The first section of the root README, at most 300 tokens."""
    readmes = [
        file
        for file in files
        if "/" not in file.path and PurePosixPath(file.path.lower()).stem == "readme"
    ]
    preference = [".md", ".markdown", ".rst", ".txt"]
    readmes = [
        file
        for file in readmes
        if PurePosixPath(file.path.lower()).suffix in preference
    ]
    if not readmes:
        return ""
    readmes.sort(
        key=lambda f: (preference.index(PurePosixPath(f.path.lower()).suffix), f.path)
    )
    chunks = chunk_file(readmes[0])
    if not chunks:
        return ""

    first_title = next(
        (chunk.section_title for chunk in chunks if chunk.section_title), None
    )
    pieces = []
    for chunk in chunks:
        if first_title is not None and chunk.section_title not in (None, first_title):
            break
        pieces.append(chunk.text)
        if first_title is None:
            break
    text = "\n".join(pieces)

    # Cut to the token limit, preferably at a line break.
    if count_tokens(text) > MAX_README_TOKENS:
        text = text[: MAX_README_TOKENS * 4 - 3]
        if "\n" in text:
            text = text[: text.rfind("\n")]
    return text


class EmbedderLike(Protocol):
    def embed(self, texts: list[str]) -> EmbeddingBatch: ...


class DescriberLike(Protocol):
    def describe(self, items: list[DescribeItem]) -> DescribeResult: ...


# Chunks described between two heartbeats: eight model calls in parallel.
DESCRIBE_GROUP = 64


Clock = Callable[[], datetime]
Sleeper = Callable[[float], None]


def clock_now() -> datetime:
    return datetime.now(UTC)


def claim_next_job(
    session: Session, settings: Settings, clock: Clock = clock_now
) -> uuid.UUID | None:
    """Oldest queued job, locked with SKIP LOCKED. Caller commits."""
    job = session.scalar(
        select(IndexJob)
        .where(IndexJob.status == "queued")
        .order_by(IndexJob.created_at, IndexJob.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    if job is None:
        return None
    source = session.get(Repository, job.repository_id)
    if source is None:
        return None
    now = clock()
    job.status = "running"
    job.started_at = now
    job.lease_expires_at = now + timedelta(seconds=settings.index_lease_seconds)
    source.status = "indexing"
    source.error_code = None
    source.error_message = None
    session.flush()
    return job.id


def reap_expired(session: Session, settings: Settings, clock: Clock = clock_now) -> int:
    """Re-queue or fail running jobs whose lease has expired. Caller commits."""
    now = clock()
    jobs = session.scalars(
        select(IndexJob)
        .where(
            IndexJob.status == "running",
            IndexJob.lease_expires_at.is_not(None),
            IndexJob.lease_expires_at < now,
        )
        .order_by(IndexJob.created_at)
        .with_for_update(skip_locked=True)
    ).all()
    for job in jobs:
        source = session.get(Repository, job.repository_id)
        if source is None:
            continue
        _close_attempt(
            session,
            settings,
            job,
            source,
            "timeout",
            "indexing lease expired",
            retryable=True,
            clock=clock,
        )
    return len(jobs)


def run_index_job(
    job_id: uuid.UUID,
    session_factory: Callable[[], Session],
    settings: Settings,
    embedder: EmbedderLike,
    *,
    clock: Clock = clock_now,
    sleep: Sleeper = time.sleep,
    stop: Callable[[], bool] | None = None,
    on_stage: Callable[[str], None] | None = None,
    describer: DescriberLike | None = None,
) -> None:
    """Run the stages for a job that is already `running`."""
    try:
        _run(
            job_id,
            session_factory,
            settings,
            embedder,
            clock,
            sleep,
            stop,
            on_stage,
            describer,
        )
    except Exception as error:  # noqa: BLE001 - a crashed attempt must not stay running
        _fail(
            session_factory,
            settings,
            job_id,
            "worker_error",
            str(error)[:500],
            retryable=False,
            clock=clock,
        )


class AttemptTimeout(Exception):
    def __init__(self) -> None:
        super().__init__("indexing attempt exceeded 15 minutes")
        self.code = "timeout"
        self.message = "indexing attempt exceeded 15 minutes"


def _run(
    job_id: uuid.UUID,
    session_factory: Callable[[], Session],
    settings: Settings,
    embedder: EmbedderLike,
    clock: Clock,
    sleep: Sleeper,
    stop: Callable[[], bool] | None,
    on_stage: Callable[[str], None] | None,
    describer: DescriberLike | None = None,
) -> None:
    with session_factory() as session:
        job = session.get(IndexJob, job_id)
        source = session.get(Repository, job.repository_id) if job is not None else None
        if job is None or source is None or job.status != "running":
            return
        _delete_stored(session, source.id)
        _heartbeat(session, job, "fetch", settings, clock, on_stage)
        origin = source.origin
        requested_ref = source.requested_ref
        source_kind = source.source_kind
        upload = session.get(SourceUpload, source.id)
        upload_name = upload.filename if upload is not None else None
        upload_data = bytes(upload.data) if upload is not None else None
        session.commit()

    def halted() -> bool:
        return bool(stop and stop())

    try:
        if halted():
            return
        _ensure_time(session_factory, settings, job_id, clock)
        result = _scan_with_retry(
            settings,
            source_kind,
            origin,
            requested_ref,
            upload_name,
            upload_data,
            sleep,
        )
    except ScanError as error:
        _fail(
            session_factory,
            settings,
            job_id,
            error.code,
            error.message,
            retryable=False,
            clock=clock,
        )
        return
    except (TransientScanError, AttemptTimeout) as error:
        _fail(
            session_factory,
            settings,
            job_id,
            error.code,
            error.message,
            retryable=True,
            clock=clock,
        )
        return

    if halted():
        return
    index_from_result(
        session_factory,
        settings,
        embedder,
        job_id,
        result,
        clock,
        sleep,
        halted,
        on_stage,
        describer=describer,
    )


def index_from_result(
    session_factory: Callable[[], Session],
    settings: Settings,
    embedder: EmbedderLike,
    job_id: uuid.UUID,
    result: ScanResult,
    clock: Clock,
    sleep: Sleeper,
    halted: Callable[[], bool],
    on_stage: Callable[[str], None] | None,
    *,
    describer: DescriberLike | None = None,
) -> None:
    """Store, chunk, describe, embed, and mark ready from a scan that already
    succeeded. Descriptions are optional: a model failure leaves chunks
    without them and indexing goes on."""
    _stage(session_factory, settings, job_id, "extract", clock, on_stage)

    if halted():
        return
    try:
        _ensure_time(session_factory, settings, job_id, clock)
    except AttemptTimeout as error:
        _fail(
            session_factory,
            settings,
            job_id,
            error.code,
            error.message,
            retryable=True,
            clock=clock,
        )
        return
    _store_files(session_factory, settings, job_id, result, clock, on_stage)

    if halted():
        return
    chunks = _store_chunks(session_factory, settings, job_id, result, clock, on_stage)
    estimate = sum(chunk.token_count for chunk in chunks)
    if estimate > settings.embedding_budget_tokens:
        _fail(
            session_factory,
            settings,
            job_id,
            "embedding_budget_exceeded",
            f"estimated {estimate} tokens, budget is {settings.embedding_budget_tokens}",
            retryable=False,
            clock=clock,
        )
        return

    if halted():
        return
    try:
        if describer is not None:
            _describe(
                session_factory, settings, describer, job_id, clock, halted, on_stage
            )
            if halted():
                return
        _embed(
            session_factory, settings, embedder, job_id, clock, sleep, halted, on_stage
        )
    except EmbeddingError as error:
        _fail(
            session_factory,
            settings,
            job_id,
            error.code,
            error.message,
            retryable=error.retryable,
            clock=clock,
        )
        return
    except AttemptTimeout as error:
        _fail(
            session_factory,
            settings,
            job_id,
            error.code,
            error.message,
            retryable=True,
            clock=clock,
        )
        return

    if halted():
        return
    try:
        _ensure_time(session_factory, settings, job_id, clock)
    except AttemptTimeout as error:
        _fail(
            session_factory,
            settings,
            job_id,
            error.code,
            error.message,
            retryable=True,
            clock=clock,
        )
        return
    _store_map(session_factory, settings, job_id, result, chunks, clock, on_stage)
    _mark_ready(session_factory, settings, job_id, result, clock, on_stage)


def _scan_with_retry(
    settings: Settings,
    source_kind: str,
    origin: str,
    requested_ref: str,
    upload_name: str | None,
    upload_data: bytes | None,
    sleep: Sleeper,
) -> ScanResult:
    delay = 0.5
    last: TransientScanError | None = None
    for attempt in range(settings.transient_max_retries):
        try:
            return _scan(
                settings, source_kind, origin, requested_ref, upload_name, upload_data
            )
        except TransientScanError as error:
            last = error
            if attempt + 1 == settings.transient_max_retries:
                raise
            sleep(delay)
            delay *= 2
    raise last or TransientScanError("timeout", "scan failed")


def _scan(
    settings: Settings,
    source_kind: str,
    origin: str,
    requested_ref: str,
    upload_name: str | None,
    upload_data: bytes | None,
) -> ScanResult:
    if source_kind == "github":
        owner, _, repo = origin.partition("/")
        ref = GitHubRef(owner=owner, repo=repo, ref=requested_ref or None)
        return scan_github(ref, settings)
    if upload_name is None or upload_data is None:
        raise ScanError("unsupported_upload", "documentation source has no upload")
    return scan_upload(upload_name, upload_data, settings)


def _store_files(
    session_factory: Callable[[], Session],
    settings: Settings,
    job_id: uuid.UUID,
    result: ScanResult,
    clock: Clock,
    on_stage: Callable[[str], None] | None,
) -> None:
    with session_factory() as session:
        job, source = _locked(session, job_id)
        if job is None or source is None:
            return
        _heartbeat(session, job, "filter", settings, clock, on_stage)
        job.files_seen = result.report.entries_seen
        job.files_kept = result.report.files_kept
        job.files_skipped = dict(result.report.skipped)
        job.secrets_redacted = result.report.secrets_redacted
        if result.commit_sha:
            source.commit_sha = result.commit_sha
        for scanned in result.files:
            session.add(
                File(
                    repository_id=source.id,
                    path=scanned.path,
                    file_kind=scanned.file_kind,
                    language=scanned.language,
                    text=scanned.text,
                    byte_size=scanned.byte_size,
                    line_count=scanned.line_count,
                    redaction_count=scanned.redaction_count,
                )
            )
        session.commit()


def _store_chunks(
    session_factory: Callable[[], Session],
    settings: Settings,
    job_id: uuid.UUID,
    result: ScanResult,
    clock: Clock,
    on_stage: Callable[[str], None] | None,
) -> list:
    chunks = [chunk for scanned in result.files for chunk in chunk_file(scanned)]
    with session_factory() as session:
        job, source = _locked(session, job_id)
        if job is None or source is None:
            return chunks
        _heartbeat(session, job, "chunk", settings, clock, on_stage)
        files = {
            row.path: row
            for row in session.scalars(
                select(File).where(File.repository_id == source.id)
            )
        }
        for chunk in chunks:
            stored = files.get(chunk.path)
            if stored is None:
                continue
            session.add(
                CodeChunk(
                    repository_id=source.id,
                    file_id=stored.id,
                    ordinal=chunk.ordinal,
                    chunk_kind=chunk.chunk_kind,
                    symbol_name=chunk.symbol_name,
                    symbol_kind=chunk.symbol_kind,
                    section_title=chunk.section_title,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    text=chunk.text,
                    token_count=chunk.token_count,
                    identifiers=chunk.identifiers,
                    path=chunk.path,
                )
            )
        session.commit()
    return chunks


def _describe(
    session_factory: Callable[[], Session],
    settings: Settings,
    describer: DescriberLike,
    job_id: uuid.UUID,
    clock: Clock,
    halted: Callable[[], bool],
    on_stage: Callable[[str], None] | None,
) -> None:
    """Write a plain-language description of each code chunk outside tests."""
    with session_factory() as session:
        rows = session.scalars(
            select(CodeChunk)
            .join(IndexJob, IndexJob.repository_id == CodeChunk.repository_id)
            .where(IndexJob.id == job_id)
            .order_by(CodeChunk.path, CodeChunk.ordinal, CodeChunk.id)
        ).all()
        items = [
            DescribeItem(
                key=row.id,
                path=row.path,
                start_line=row.start_line,
                end_line=row.end_line,
                symbol_name=row.symbol_name,
                text=row.text,
            )
            for row in rows
            if describable(row.chunk_kind, row.path)
        ]
        session.commit()

    cost = Decimal(0)
    for start in range(0, len(items), DESCRIBE_GROUP):
        if halted():
            return
        _ensure_time(session_factory, settings, job_id, clock)
        group = items[start : start + DESCRIBE_GROUP]
        result = describer.describe(group)
        cost += _llm_cost(result.input_tokens, result.output_tokens, settings)
        with session_factory() as session:
            job, source = _locked(session, job_id)
            if job is None or source is None:
                return
            _heartbeat(session, job, "embed", settings, clock, on_stage)
            if result.texts:
                for row in session.scalars(
                    select(CodeChunk).where(CodeChunk.id.in_(list(result.texts)))
                ):
                    row.description = result.texts[row.id]
            job.description_cost_usd = cost
            session.commit()


def _llm_cost(input_tokens: int, output_tokens: int, settings: Settings) -> Decimal:
    return (
        Decimal(input_tokens) * Decimal(str(settings.llm_usd_per_million_input_tokens))
        + Decimal(output_tokens)
        * Decimal(str(settings.llm_usd_per_million_output_tokens))
    ) / Decimal(1_000_000)


def _embed(
    session_factory: Callable[[], Session],
    settings: Settings,
    embedder: EmbedderLike,
    job_id: uuid.UUID,
    clock: Clock,
    sleep: Sleeper,
    halted: Callable[[], bool],
    on_stage: Callable[[str], None] | None,
) -> None:
    with session_factory() as session:
        rows = session.scalars(
            select(CodeChunk)
            .join(IndexJob, IndexJob.repository_id == CodeChunk.repository_id)
            .where(IndexJob.id == job_id)
            .order_by(CodeChunk.path, CodeChunk.ordinal, CodeChunk.id)
        ).all()
        pending = [(row.id, "embedding", row.text) for row in rows]
        pending += [
            (row.id, "description_embedding", row.description)
            for row in rows
            if row.description
        ]
        session.commit()

    tokens = 0
    cost = Decimal(0)
    model: str | None = None
    dims: int | None = None
    size = settings.embedding_batch_size
    for start in range(0, len(pending), size):
        if halted():
            return
        _ensure_time(session_factory, settings, job_id, clock)
        batch = pending[start : start + size]
        texts = [text for _, _, text in batch]
        embedded = _embed_with_retry(embedder, texts, settings, sleep)
        if dims is None:
            dims = len(embedded.vectors[0])
        elif any(len(vector) != dims for vector in embedded.vectors):
            raise EmbeddingError(
                "rejected",
                "embedding provider changed vector length",
                retryable=False,
            )
        model = embedded.model or model
        tokens += embedded.token_count
        cost += _cost(embedded.token_count, settings)
        with session_factory() as session:
            job, source = _locked(session, job_id)
            if job is None or source is None:
                return
            _heartbeat(session, job, "embed", settings, clock, on_stage)
            by_id = {
                row.id: row
                for row in session.scalars(
                    select(CodeChunk).where(
                        CodeChunk.id.in_([chunk_id for chunk_id, _, _ in batch])
                    )
                )
            }
            for (chunk_id, column, _), vector in zip(
                batch, embedded.vectors, strict=True
            ):
                setattr(by_id[chunk_id], column, vector)
            job.tokens_embedded = tokens
            job.embedding_cost_usd = cost
            source.embedding_model = model
            source.embedding_dims = dims
            session.commit()


def _embed_with_retry(
    embedder: EmbedderLike, texts: list[str], settings: Settings, sleep: Sleeper
):
    delay = 0.5
    last: EmbeddingError | None = None
    for attempt in range(settings.transient_max_retries):
        try:
            return embedder.embed(texts)
        except EmbeddingError as error:
            if not error.retryable or attempt + 1 == settings.transient_max_retries:
                raise
            last = error
            sleep(delay)
            delay *= 2
    raise last or EmbeddingError("unavailable", "embedding failed", retryable=True)


def _store_map(
    session_factory: Callable[[], Session],
    settings: Settings,
    job_id: uuid.UUID,
    result: ScanResult,
    chunks: list,
    clock: Clock,
    on_stage: Callable[[str], None] | None,
) -> None:
    outline = build_repo_map(result.files, chunks)
    with session_factory() as session:
        job, source = _locked(session, job_id)
        if job is None or source is None:
            return
        _heartbeat(session, job, "map", settings, clock, on_stage)
        source.repo_map = outline
        session.commit()


def _mark_ready(
    session_factory: Callable[[], Session],
    settings: Settings,
    job_id: uuid.UUID,
    result: ScanResult,
    clock: Clock,
    on_stage: Callable[[str], None] | None,
) -> None:
    with session_factory() as session:
        job, source = _locked(session, job_id)
        if job is None or source is None:
            return
        missing = session.scalar(
            select(func.count())
            .select_from(CodeChunk)
            .where(
                CodeChunk.repository_id == source.id,
                CodeChunk.embedding.is_(None),
            )
        )
        if missing:
            _close_attempt(
                session,
                settings,
                job,
                source,
                "missing_embedding",
                f"{missing} chunks have no embedding",
                retryable=False,
                clock=clock,
            )
            session.commit()
            return
        now = clock()
        source.status = "ready"
        source.ready_at = now
        source.file_count = len(result.files)
        source.chunk_count = session.scalar(
            select(func.count())
            .select_from(CodeChunk)
            .where(CodeChunk.repository_id == source.id)
        )
        source.indexed_bytes = result.report.total_bytes
        source.error_code = None
        source.error_message = None
        job.status = "succeeded"
        job.stage = "done"
        job.finished_at = now
        job.retryable = False
        job.lease_expires_at = now + timedelta(seconds=settings.index_lease_seconds)
        if on_stage is not None:
            on_stage("done")
        session.commit()


def _stage(
    session_factory: Callable[[], Session],
    settings: Settings,
    job_id: uuid.UUID,
    stage: str,
    clock: Clock,
    on_stage: Callable[[str], None] | None,
) -> None:
    with session_factory() as session:
        job, _source = _locked(session, job_id)
        if job is None:
            return
        _heartbeat(session, job, stage, settings, clock, on_stage)
        session.commit()


def _ensure_time(
    session_factory: Callable[[], Session],
    settings: Settings,
    job_id: uuid.UUID,
    clock: Clock,
) -> None:
    with session_factory() as session:
        job = session.get(IndexJob, job_id)
        if job is None or job.started_at is None:
            return
        elapsed = (clock() - job.started_at).total_seconds()
        if elapsed >= settings.index_attempt_seconds:
            raise AttemptTimeout


def _fail(
    session_factory: Callable[[], Session],
    settings: Settings,
    job_id: uuid.UUID,
    code: str,
    message: str,
    *,
    retryable: bool,
    clock: Clock,
) -> None:
    with session_factory() as session:
        job, source = _locked(session, job_id)
        if job is None or source is None or job.status != "running":
            return
        _close_attempt(
            session,
            settings,
            job,
            source,
            code,
            message,
            retryable=retryable,
            clock=clock,
        )
        session.commit()


def _close_attempt(
    session: Session,
    settings: Settings,
    job: IndexJob,
    source: Repository,
    code: str,
    message: str,
    *,
    retryable: bool,
    clock: Clock,
) -> None:
    now = clock()
    job.status = "failed"
    job.error_code = code
    job.error_message = message
    job.retryable = retryable and job.attempt < settings.index_max_attempts
    job.finished_at = now
    # Flush the failure before inserting the next attempt. The partial unique
    # index allows only one queued or running job per source.
    session.flush()
    if job.retryable:
        source.status = "pending"
        source.error_code = None
        source.error_message = None
        session.add(
            IndexJob(repository_id=source.id, attempt=job.attempt + 1, status="queued")
        )
    else:
        source.status = "failed"
        source.error_code = code
        source.error_message = message
    session.flush()


def _heartbeat(
    session: Session,
    job: IndexJob,
    stage: str,
    settings: Settings,
    clock: Clock,
    on_stage: Callable[[str], None] | None,
) -> None:
    job.stage = stage
    job.lease_expires_at = clock() + timedelta(seconds=settings.index_lease_seconds)
    if on_stage is not None:
        on_stage(stage)
    session.flush()


def _locked(
    session: Session, job_id: uuid.UUID
) -> tuple[IndexJob | None, Repository | None]:
    job = session.scalar(
        select(IndexJob).where(IndexJob.id == job_id).with_for_update()
    )
    if job is None:
        return None, None
    source = session.scalar(
        select(Repository).where(Repository.id == job.repository_id).with_for_update()
    )
    return job, source


def _delete_stored(session: Session, source_id: uuid.UUID) -> None:
    session.execute(delete(CodeChunk).where(CodeChunk.repository_id == source_id))
    session.execute(delete(File).where(File.repository_id == source_id))


def _cost(tokens: int, settings: Settings) -> Decimal:
    price = Decimal(str(settings.embedding_usd_per_million_tokens))
    return Decimal(tokens) * price / Decimal(1_000_000)


def serve(
    settings: Settings,
    session_factory: Callable[[], Session],
    embedder: EmbedderLike,
    stop: threading.Event,
    *,
    clock: Callable = clock_now,
    sleep: Callable[[float], None] = time.sleep,
    poll_seconds: float = 0.5,
    describer: DescriberLike | None = None,
) -> None:
    """Claim queued jobs and reap expired leases until `stop` is set."""
    next_reap = clock()
    while not stop.is_set():
        if clock() >= next_reap:
            with session_factory() as session:
                reap_expired(session, settings, clock)
                session.commit()
            next_reap = clock() + timedelta(seconds=settings.reaper_interval_seconds)
        if stop.is_set():
            return
        with session_factory() as session:
            job_id = claim_next_job(session, settings, clock)
            session.commit()
        if job_id is None:
            if stop.wait(poll_seconds):
                return
            continue
        run_index_job(
            job_id,
            session_factory,
            settings,
            embedder,
            clock=clock,
            sleep=sleep,
            stop=stop.is_set,
            describer=describer,
        )


def make_describer(settings: Settings, llm=None) -> Describer | None:
    """The answer model as a describer, or None when descriptions are off or
    no answer-model key is set."""
    if not settings.index_descriptions:
        return None
    if llm is None:
        key = settings.llm_api_key
        if key is None or not key.get_secret_value():
            return None
        llm = LLM(settings)
    return Describer(llm, concurrency=settings.describe_concurrency)


def main() -> int:
    stop = threading.Event()

    def request_stop(_signum: int, _frame: object) -> None:
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, request_stop)
    settings = Settings()
    engine = create_engine(settings.database_url)
    factory = sessionmaker(bind=engine)
    try:
        serve(
            settings,
            factory,
            Embedder(settings),
            stop,
            describer=make_describer(settings),
        )
    except KeyboardInterrupt:
        stop.set()
    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
