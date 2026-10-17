"""Tests for app/pipeline/scanner.py (task 1).

GitHub is faked: FakeGitHub answers the three URLs the scanner uses, so the
tests never touch the network. The last test uses the real GitHub and runs
only when SCANNER_NETWORK_TESTS=1 is set.
"""

import io
import os
import re
import tarfile
import zipfile

import httpx
import pytest
from pydantic import SecretStr

from app.prepare import (
    GitHubRef,
    ScanError,
    TransientScanError,
    file_type,
    parse_github_url,
    redact,
    scan_github,
    scan_upload,
    skip_reason,
)
from app.settings import Settings

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

OWNER, REPO = "octo", "demo"
SHA = "0123456789abcdef0123456789abcdef01234567"
TOP = f"{OWNER}-{REPO}-0123456"
REPO_URL = f"https://api.github.com/repos/{OWNER}/{REPO}"
COMMIT_URL = f"{REPO_URL}/commits/main"
TARBALL_URL = f"https://codeload.github.com/{OWNER}/{REPO}/tar.gz/{SHA}"


def make_settings(**overrides) -> Settings:
    """Settings for tests: ignore the real .env file."""
    return Settings(_env_file=None, **{"github_token": None, **overrides})


def tar_entry(name: str, data: bytes = b"", **attrs) -> tuple[tarfile.TarInfo, bytes]:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    for key, value in attrs.items():
        setattr(info, key, value)
    return info, data


def make_tar_gz(
    files: dict[str, bytes] | None = None, extra: list | None = None
) -> bytes:
    """A GitHub-style .tar.gz: every file sits inside one top-level folder."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.addfile(tar_entry(TOP, type=tarfile.DIRTYPE)[0])
        for name, data in (files or {}).items():
            info, content = tar_entry(f"{TOP}/{name}", data)
            tar.addfile(info, io.BytesIO(content))
        for info, content in extra or []:
            tar.addfile(info, io.BytesIO(content) if info.isreg() else None)
    return buffer.getvalue()


def make_zip(files: dict[str, bytes], symlinks: dict[str, str] | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        for name, target in (symlinks or {}).items():
            info = zipfile.ZipInfo(name)
            info.external_attr = 0o120777 << 16
            archive.writestr(info, target)
    return buffer.getvalue()


class FakeGitHub:
    """Answers the scanner's three GitHub URLs. Any other URL gets a 404."""

    def __init__(self, tarball: bytes = b"") -> None:
        self.requests: list[httpx.Request] = []
        self.routes = {
            REPO_URL: lambda _: httpx.Response(200, json={"default_branch": "main"}),
            COMMIT_URL: lambda _: httpx.Response(200, text=SHA),
            TARBALL_URL: lambda _: httpx.Response(200, content=tarball),
        }

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        route = self.routes.get(str(request.url))
        return route(request) if route else httpx.Response(404)

    def scan(self, settings: Settings | None = None, ref: str | None = None):
        client = httpx.Client(transport=httpx.MockTransport(self.handle))
        with client:
            github_ref = GitHubRef(owner=OWNER, repo=REPO, ref=ref)
            return scan_github(github_ref, settings or make_settings(), client=client)


def scan_tarball(tarball: bytes, settings: Settings | None = None):
    return FakeGitHub(tarball).scan(settings)


def respond(status: int, headers: dict | None = None):
    return lambda _: httpx.Response(status, headers=headers)


def expect_error(error_type, code: str, function, *args) -> Exception:
    """Call function(*args) and check that it fails with this error code."""
    with pytest.raises(error_type) as error:
        function(*args)
    assert error.value.code == code
    return error.value


# ---------------------------------------------------------------------------
# URL parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://github.com/octo/demo", ("octo", "demo", None)),
        ("https://github.com/octo/demo/", ("octo", "demo", None)),
        ("https://github.com/octo/demo.git", ("octo", "demo", None)),
        ("https://github.com/octo/demo.git/", ("octo", "demo", None)),
        ("https://github.com/Octo-Org/my_repo.js", ("Octo-Org", "my_repo.js", None)),
        ("https://github.com/octo/demo/tree/main", ("octo", "demo", "main")),
        ("https://github.com/octo/demo/tree/v1.2.0/", ("octo", "demo", "v1.2.0")),
        ("https://github.com/octo/demo/tree/feature/x", ("octo", "demo", "feature/x")),
        ("  https://github.com/octo/demo  ", ("octo", "demo", None)),
    ],
)
def test_accepted_urls(url, expected) -> None:
    owner, repo, ref = expected
    assert parse_github_url(url) == GitHubRef(owner=owner, repo=repo, ref=ref)


@pytest.mark.parametrize(
    "url",
    [
        "",
        "github.com/octo/demo",
        "http://github.com/octo/demo",
        "HTTPS://github.com/octo/demo",
        "https://www.github.com/octo/demo",
        "https://gitlab.com/octo/demo",
        "https://github.com.evil.com/octo/demo",
        "https://evil.com/github.com/octo/demo",
        "https://user:pass@github.com/octo/demo",
        "https://github.com:8443/octo/demo",
        "https://github.com/octo",
        "https://github.com/octo/",
        "https://github.com/octo/demo/extra",
        "https://github.com/octo/demo/blob/main/README.md",
        "https://github.com/octo/demo/tree",
        "https://github.com/octo/demo/tree/",
        "https://github.com/octo/demo/tree/a//b",
        "https://github.com/octo/demo/tree/../../etc",
        "https://github.com/octo/demo/tree/main?x=1",
        "https://github.com/octo/demo?tab=readme",
        "https://github.com/octo/demo#readme",
        "https://github.com/oc to/demo",
        "https://github.com/octo/de%2Fmo",
        "https://github.com/../demo",
        "https://github.com/octo/..",
        "https://github.com/octo/.git",
        "https://github.com/octo/demo\nhttps://evil.com",
        "ssh://git@github.com/octo/demo.git",
        "git@github.com:octo/demo.git",
    ],
)
def test_rejected_urls(url) -> None:
    expect_error(ScanError, "invalid_url", parse_github_url, url)


# ---------------------------------------------------------------------------
# Talking to GitHub
# ---------------------------------------------------------------------------

TARBALL = make_tar_gz({"README.md": b"# Demo\n", "src/app.py": b"print('hi')\n"})


def test_scan_finds_the_commit_and_removes_the_top_folder() -> None:
    github = FakeGitHub(TARBALL)
    result = github.scan()

    assert result.commit_sha == SHA
    assert [file.path for file in result.files] == ["README.md", "src/app.py"]
    assert [str(r.url) for r in github.requests] == [REPO_URL, COMMIT_URL, TARBALL_URL]


def test_explicit_ref() -> None:
    github = FakeGitHub(TARBALL)
    github.routes[f"{REPO_URL}/commits/release/1.0"] = lambda _: httpx.Response(
        200, text=SHA
    )
    assert github.scan(ref="release/1.0").commit_sha == SHA


def test_token_goes_only_to_the_api_host() -> None:
    github = FakeGitHub(TARBALL)
    github.scan(make_settings(github_token=SecretStr("test-token")))

    for request in github.requests:
        if request.url.host == "api.github.com":
            assert request.headers["authorization"] == "Bearer test-token"
        else:
            assert "authorization" not in request.headers


def test_no_token_header_without_a_token() -> None:
    github = FakeGitHub(TARBALL)
    github.scan()
    assert all("authorization" not in request.headers for request in github.requests)


def test_a_blank_token_is_not_sent() -> None:
    github = FakeGitHub(TARBALL)
    github.scan(make_settings(github_token=SecretStr("")))
    assert all("authorization" not in request.headers for request in github.requests)


@pytest.mark.parametrize(
    ("url", "response", "error_type", "code"),
    [
        (REPO_URL, respond(404), ScanError, "not_found"),
        (REPO_URL, respond(403), ScanError, "not_found"),
        (COMMIT_URL, respond(404), ScanError, "ref_not_found"),
        (COMMIT_URL, respond(422), ScanError, "ref_not_found"),
        (COMMIT_URL, respond(409), ScanError, "no_indexable_files"),
        (TARBALL_URL, respond(404), ScanError, "not_found"),
        (REPO_URL, respond(403, {"x-ratelimit-remaining": "0"}), TransientScanError,
         "github_rate_limited"),
        (REPO_URL, respond(403, {"retry-after": "60"}), TransientScanError,
         "github_rate_limited"),
        (COMMIT_URL, respond(429), TransientScanError, "github_rate_limited"),
        (TARBALL_URL, respond(429), TransientScanError, "github_rate_limited"),
        (REPO_URL, respond(500), TransientScanError, "github_unavailable"),
        (COMMIT_URL, respond(502), TransientScanError, "github_unavailable"),
        (TARBALL_URL, respond(503), TransientScanError, "github_unavailable"),
    ],
)  # fmt: skip
def test_github_status_codes(url, response, error_type, code) -> None:
    github = FakeGitHub(TARBALL)
    github.routes[url] = response
    expect_error(error_type, code, github.scan)


def test_not_found_message() -> None:
    github = FakeGitHub(TARBALL)
    github.routes[REPO_URL] = respond(404)
    error = expect_error(ScanError, "not_found", github.scan)
    assert error.message == "repository not found or not public"


def test_strange_commit_answer() -> None:
    github = FakeGitHub(TARBALL)
    github.routes[COMMIT_URL] = lambda _: httpx.Response(
        200, text="<html>not a sha</html>"
    )
    expect_error(TransientScanError, "github_unavailable", github.scan)


def test_redirect_inside_github_is_followed() -> None:
    github = FakeGitHub(TARBALL)
    moved = "https://api.github.com/repositories/42"
    github.routes[REPO_URL] = respond(301, {"location": moved})
    github.routes[moved] = lambda _: httpx.Response(
        200, json={"default_branch": "main"}
    )
    assert github.scan().commit_sha == SHA


@pytest.mark.parametrize(
    "location",
    [
        "https://evil.example.com/archive.tar.gz",
        "http://codeload.github.com/octo/demo/tar.gz/x",
        "https://codeload.github.com:8443/octo/demo/tar.gz/x",
    ],
)
def test_redirect_to_another_host_is_refused(location) -> None:
    github = FakeGitHub(TARBALL)
    github.routes[TARBALL_URL] = respond(302, {"location": location})

    expect_error(TransientScanError, "github_unavailable", github.scan)
    assert str(github.requests[-1].url) == TARBALL_URL  # the other host was never asked


def test_redirect_loop_stops() -> None:
    github = FakeGitHub(TARBALL)
    github.routes[REPO_URL] = respond(302, {"location": REPO_URL})
    expect_error(TransientScanError, "github_unavailable", github.scan)


def test_download_too_large_by_header() -> None:
    github = FakeGitHub(TARBALL)
    github.routes[TARBALL_URL] = lambda _: httpx.Response(
        200, headers={"content-length": str(2 * 1024**3)}, content=b""
    )
    expect_error(ScanError, "download_too_large", github.scan)


def test_download_too_large_while_streaming() -> None:
    big = make_tar_gz({f"file{i}.py": bytes(range(256)) * 400 for i in range(20)})
    pieces = [big[i : i + 4096] for i in range(0, len(big), 4096)]
    github = FakeGitHub()
    github.routes[TARBALL_URL] = lambda _: httpx.Response(200, content=iter(pieces))

    settings = make_settings(github_max_download_bytes=len(big) // 2)
    expect_error(ScanError, "download_too_large", github.scan, settings)


def test_network_timeout() -> None:
    def timeout(request):
        raise httpx.ReadTimeout("timed out", request=request)

    github = FakeGitHub(TARBALL)
    github.routes[COMMIT_URL] = timeout
    expect_error(TransientScanError, "timeout", github.scan)


def test_overall_time_limit() -> None:
    settings = make_settings(github_timeout_seconds=0)
    expect_error(TransientScanError, "timeout", FakeGitHub(TARBALL).scan, settings)


def test_connection_error() -> None:
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    github = FakeGitHub(TARBALL)
    github.routes[REPO_URL] = refuse
    expect_error(TransientScanError, "github_unavailable", github.scan)


def test_corrupt_download() -> None:
    github = FakeGitHub(b"this is not gzip data")
    expect_error(TransientScanError, "github_unavailable", github.scan)


# ---------------------------------------------------------------------------
# Unsafe archives
# ---------------------------------------------------------------------------


def expect_unsafe_tar(*extra, **settings) -> ScanError:
    tarball = make_tar_gz({"README.md": b"# ok\n"}, extra=list(extra))
    return expect_error(
        ScanError, "unsafe_archive", scan_tarball, tarball, make_settings(**settings)
    )


@pytest.mark.parametrize(
    "name",
    [
        f"{TOP}/../../etc/passwd",
        "../outside.py",
        f"{TOP}/docs/../../escape.md",
        "/etc/passwd",
        "\\windows\\system32\\evil.py",
        "C:/Windows/evil.py",
        "c:evil.py",
        f"{TOP}\\..\\..\\evil.py",
    ],
)
def test_unsafe_paths(name) -> None:
    expect_unsafe_tar(tar_entry(name, b"x = 1\n"))


def test_nul_byte_in_path(monkeypatch) -> None:
    # tarfile itself drops NUL bytes, so add one after the header is read.
    original_next = tarfile.TarFile.next

    def next_with_nul(self):
        member = original_next(self)
        if member is not None and member.name.endswith("evil.py"):
            member.name = member.name.replace("evil", "ev\x00il")
        return member

    monkeypatch.setattr(tarfile.TarFile, "next", next_with_nul)
    expect_unsafe_tar(tar_entry(f"{TOP}/evil.py", b"x = 1\n"))


def test_second_top_level_folder() -> None:
    expect_unsafe_tar(tar_entry("other-folder/app.py", b"x = 1\n"))


def test_links_and_devices_are_skipped() -> None:
    tarball = make_tar_gz(
        {"README.md": b"# ok\n"},
        extra=[
            tar_entry(f"{TOP}/link.py", type=tarfile.SYMTYPE, linkname="/etc/passwd"),
            tar_entry(f"{TOP}/hard.py", type=tarfile.LNKTYPE, linkname="README.md"),
            tar_entry(f"{TOP}/dev.py", type=tarfile.CHRTYPE),
            tar_entry(f"{TOP}/fifo.py", type=tarfile.FIFOTYPE),
        ],
    )
    result = scan_tarball(tarball)

    assert [file.path for file in result.files] == ["README.md"]
    assert result.report.skipped == {
        "directory": 1,
        "symlink": 1,
        "hard_link": 1,
        "special_file": 2,
    }
    assert result.report.entries_seen == 6


def test_too_many_entries() -> None:
    tarball = make_tar_gz({f"f{i}.py": b"x = 1\n" for i in range(10)})
    settings = make_settings(archive_max_entries=5)
    expect_error(ScanError, "unsafe_archive", scan_tarball, tarball, settings)


def test_expansion_bomb() -> None:
    tarball = make_tar_gz({f"f{i}.py": os.urandom(400_000) for i in range(5)})
    settings = make_settings(archive_max_expanded_bytes=1_000_000)
    error = expect_error(ScanError, "unsafe_archive", scan_tarball, tarball, settings)
    assert "expands to more than" in error.message


def test_declared_size_is_checked_before_reading() -> None:
    big = tar_entry(f"{TOP}/huge.py", b"\0" * 2_000_000)
    expect_unsafe_tar(big, archive_max_expanded_bytes=1_000_000)


def test_high_ratio_entry() -> None:
    error = expect_unsafe_tar(tar_entry(f"{TOP}/zeros.txt", b"\0" * 20_000_000))
    assert "times its compressed size" in error.message


def test_big_random_file_is_only_skipped() -> None:
    tarball = make_tar_gz({"README.md": b"# ok\n", "big.txt": os.urandom(3_000_000)})
    settings = make_settings(scan_max_file_bytes=1_000_000)
    assert scan_tarball(tarball, settings).report.skipped["too_large"] == 1


def test_incompatible_file_does_not_fail_the_archive() -> None:
    """A binary inside the repository is skipped. The rest is still indexed."""
    blob = os.urandom(2_000_000)
    tarball = make_tar_gz({"README.md": b"# ok\n", "weights.bin": blob})
    settings = make_settings(archive_max_expanded_bytes=1_000)
    result = scan_tarball(tarball, settings)

    assert [file.path for file in result.files] == ["README.md"]
    assert result.report.skipped["binary"] == 1

    data = make_zip({"guide.md": b"# ok\n", "weights.bin": blob})
    uploaded = scan_upload("docs.zip", data, settings)
    assert [file.path for file in uploaded.files] == ["guide.md"]
    assert uploaded.report.skipped["binary"] == 1


def test_zip_unsafe_path() -> None:
    data = make_zip({"docs/ok.md": b"# ok\n", "../evil.md": b"# evil\n"})
    expect_error(
        ScanError, "unsafe_archive", scan_upload, "d.zip", data, make_settings()
    )


def test_zip_symlink_is_skipped() -> None:
    data = make_zip({"ok.md": b"# ok\n"}, symlinks={"link.md": "/etc/passwd"})
    result = scan_upload("docs.zip", data, make_settings())

    assert [file.path for file in result.files] == ["ok.md"]
    assert result.report.skipped == {"symlink": 1}


def test_zip_high_ratio_entry() -> None:
    data = make_zip({"ok.md": b"# ok\n", "zeros.md": b"\0" * 20_000_000})
    expect_error(
        ScanError, "unsafe_archive", scan_upload, "d.zip", data, make_settings()
    )


def test_zip_too_many_entries() -> None:
    data = make_zip({f"f{i}.md": b"# ok\n" for i in range(10)})
    settings = make_settings(archive_max_entries=5)
    expect_error(ScanError, "unsafe_archive", scan_upload, "d.zip", data, settings)


def test_zip_expanded_total() -> None:
    data = make_zip({f"f{i}.md": os.urandom(400_000) for i in range(5)})
    settings = make_settings(archive_max_expanded_bytes=1_000_000)
    expect_error(ScanError, "unsafe_archive", scan_upload, "d.zip", data, settings)


def test_broken_zip() -> None:
    data = b"PK not really a zip"
    expect_error(
        ScanError, "unsupported_upload", scan_upload, "d.zip", data, make_settings()
    )


# ---------------------------------------------------------------------------
# Which files are kept
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "reason"),
    [
        (".git/config", "git"), ("sub/.git/HEAD", "git"), (".git", "git"),
        ("node_modules/react/index.js", "dependency_dir"),
        ("web/node_modules/x.js", "dependency_dir"), ("vendor/lib.go", "dependency_dir"),
        (".venv/lib/site.py", "dependency_dir"), ("venv/lib/site.py", "dependency_dir"),
        ("pkg/__pycache__/mod.py", "dependency_dir"),
        ("dist/bundle.js", "build_output"), ("build/lib/app.py", "build_output"),
        ("target/classes/App.java", "build_output"), ("out/main.js", "build_output"),
        ("logo.png", "image"), ("docs/diagram.SVG", "image"), ("photo.jpeg", "image"),
        ("lib/native.so", "binary"), ("app.exe", "binary"), ("mod.pyc", "binary"),
        ("manual.pdf", "binary"),
        ("release.zip", "archive"), ("backup.tar", "archive"), ("data.tgz", "archive"),
        ("package-lock.json", "lockfile"), ("yarn.lock", "lockfile"),
        ("poetry.lock", "lockfile"), ("Cargo.lock", "lockfile"), ("go.sum", "lockfile"),
        ("static/app.min.js", "minified"), ("static/site.min.css", "minified"),
    ],
)  # fmt: skip
def test_skip_reasons(path, reason) -> None:
    assert skip_reason(path) == reason


@pytest.mark.parametrize(
    "path",
    [
        ".env", "config/.env", ".env.local", ".env.production", "certs/server.pem",
        "tls.key", "client.p12", "client.pfx", "id_rsa", "home/.ssh/id_rsa.pub",
        "id_ed25519", "id_ed25519.pub", "credentials.json", "credentials-prod.json",
        ".npmrc", ".pypirc", ".netrc", ".git-credentials",
    ],
)  # fmt: skip
def test_credential_files(path) -> None:
    assert skip_reason(path) == "credential_file"


@pytest.mark.parametrize(
    "path",
    [
        "src/app.py", "environment.py", "src/env.ts", ".envrc.md", "docs/keys.md",
        "credentials.py", "builder/app.py", "src/outline.py", "README.md",
    ],
)  # fmt: skip
def test_ordinary_files_are_not_skipped(path) -> None:
    assert skip_reason(path) is None


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("app.py", ("code", "python")),
        ("App.tsx", ("code", "typescript")),
        ("index.mjs", ("code", "javascript")),
        ("main.go", ("code", "go")),
        ("Dockerfile", ("code", "dockerfile")),
        ("README.md", ("documentation", "markdown")),
        ("guide.markdown", ("documentation", "markdown")),
        ("index.rst", ("documentation", "restructuredtext")),
        ("NOTES.TXT", ("documentation", "text")),
        ("LICENSE", None),
        ("data.unknownext", None),
    ],
)
def test_file_type(path, expected) -> None:
    assert file_type(path) == expected


def test_report_counts_every_skip_reason() -> None:
    files = {
        "README.md": b"# Demo\n",
        "src/app.py": b"print('hi')\n",
        ".git/config": b"[core]\n",
        "node_modules/x/index.js": b"x\n",
        "dist/app.js": b"x\n",
        "logo.png": b"\x89PNG",
        "lib.so": b"\x7fELF",
        "release.zip": b"PK",
        "package-lock.json": b"{}\n",
        "app.min.js": b"x\n",
        ".env": b"SECRET=1\n",
        "LICENSE": b"MIT\n",
        "big.py": b"x = 1\n" * 300_000,
        "latin1.txt": "café".encode("latin-1"),
        "nul.py": b"x = 1\x00\n",
    }
    result = scan_tarball(
        make_tar_gz(files), make_settings(scan_max_file_bytes=1_000_000)
    )

    assert [file.path for file in result.files] == ["README.md", "src/app.py"]
    assert result.report.skipped == {
        "directory": 1, "git": 1, "dependency_dir": 1, "build_output": 1, "image": 1,
        "binary": 2, "archive": 1, "lockfile": 1, "minified": 1, "credential_file": 1,
        "unsupported_type": 1, "too_large": 1, "not_utf8": 1,
    }  # fmt: skip
    assert result.report.entries_seen == len(files) + 1
    assert result.report.files_kept == 2
    assert result.report.total_bytes == len(b"# Demo\n") + len(b"print('hi')\n")


def test_kept_file_details() -> None:
    result = scan_tarball(
        make_tar_gz({"src/app.py": b"\xef\xbb\xbfa = 1\r\nb = 2\r\nc = 3"})
    )
    [file] = result.files

    assert file.text == "a = 1\nb = 2\nc = 3"  # BOM removed, \r\n turned into \n
    assert (file.file_kind, file.language) == ("code", "python")
    assert file.line_count == 3
    assert file.byte_size == 22
    assert file.redaction_count == 0


def test_nothing_to_keep() -> None:
    tarball = make_tar_gz({"logo.png": b"\x89PNG", "LICENSE": b"MIT\n"})
    expect_error(ScanError, "no_indexable_files", scan_tarball, tarball)


def test_too_many_kept_files() -> None:
    tarball = make_tar_gz({f"f{i}.py": b"x = 1\n" for i in range(6)})
    settings = make_settings(scan_max_files=5)
    expect_error(ScanError, "too_many_files", scan_tarball, tarball, settings)


def test_too_much_kept_text() -> None:
    tarball = make_tar_gz({f"f{i}.py": b"x = 1\n" * 100 for i in range(5)})
    settings = make_settings(scan_max_total_text_bytes=1_000)
    expect_error(ScanError, "too_much_text", scan_tarball, tarball, settings)


# ---------------------------------------------------------------------------
# Hiding secrets
# (fake secrets are glued together at runtime, so this file holds no real-looking key)
# ---------------------------------------------------------------------------

ALNUM = "aB3dE5fG7hJ9kL1mN2pQ4rS6tU8vW0xY"


def repeat(length: int, chars: str = ALNUM) -> str:
    return (chars * (length // len(chars) + 1))[:length]


KEY_BODY = "\n".join(
    ["MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7" + ALNUM] * 4
)
PRIVATE_KEY = (
    "-----BEGIN RSA PRIVATE KEY-----\n" + KEY_BODY + "\n-----END RSA PRIVATE KEY-----"
)
AWS_ACCESS_KEY = "AKIA" + "Q3EXAMPLE7KEY2ID"
AWS_SECRET_KEY = repeat(40, ALNUM + "/+")
GITHUB_TOKEN = "ghp_" + repeat(36)
GITHUB_PAT = "github_pat_" + repeat(22) + "_" + repeat(59)
SLACK_TOKEN = "xoxb-" + "123456789012-1234567890123-" + repeat(24)
OPENAI_KEY = "sk-proj-" + repeat(48)
OPENAI_OLD_KEY = "sk-" + repeat(20) + "T3BlbkFJ" + repeat(20)
ANTHROPIC_KEY = "sk-ant-api03-" + repeat(95)
JWT = "eyJhbGciOiJIUzI1NiJ9" + ".eyJzdWIiOiIxMjM0NTY3ODkwIn0" + "." + repeat(43)


@pytest.mark.parametrize(
    ("text", "secret", "kind"),
    [
        (f"key = '''\n{PRIVATE_KEY}\n'''\n", PRIVATE_KEY, "private_key"),
        (f"AWS_ACCESS_KEY_ID={AWS_ACCESS_KEY}\n", AWS_ACCESS_KEY, "aws_access_key"),
        (
            f'aws_secret_access_key = "{AWS_SECRET_KEY}"\n',
            AWS_SECRET_KEY,
            "aws_secret_key",
        ),
        (f"token: {GITHUB_TOKEN}\n", GITHUB_TOKEN, "github_token"),
        (f"token: {GITHUB_PAT}\n", GITHUB_PAT, "github_token"),
        (f"SLACK_TOKEN={SLACK_TOKEN}\n", SLACK_TOKEN, "slack_token"),
        (f'OpenAI(api_key="{OPENAI_KEY}")\n', OPENAI_KEY, "openai_key"),
        (f"OPENAI_API_KEY={OPENAI_OLD_KEY}\n", OPENAI_OLD_KEY, "openai_key"),
        (f"ANTHROPIC_API_KEY={ANTHROPIC_KEY}\n", ANTHROPIC_KEY, "anthropic_key"),
        (f"Authorization: Bearer {JWT}\n", JWT, "jwt"),
        (
            "DB=postgres://app:s3cr3t-Pa55@db.internal:5432/app\n",
            "s3cr3t-Pa55",
            "url_password",
        ),
        ("redis://default:Zk82hQ1x@cache:6379/0", "Zk82hQ1x", "url_password"),
    ],
)
def test_secret_is_hidden(text, secret, kind) -> None:
    hidden, count = redact(text)

    assert secret not in hidden
    assert f"[REDACTED:{kind}]" in hidden
    assert count == 1
    assert hidden.count("\n") == text.count("\n")


def test_url_password_keeps_the_rest_of_the_url() -> None:
    hidden, _ = redact("postgres://app:s3cr3t-Pa55@db.internal:5432/app")
    assert hidden == "postgres://app:[REDACTED:url_password]@db.internal:5432/app"


@pytest.mark.parametrize(
    "text",
    [
        "-----BEGIN PUBLIC KEY-----\n" + KEY_BODY + "\n-----END PUBLIC KEY-----\n",
        "Put your key between -----BEGIN PRIVATE KEY----- and -----END PRIVATE KEY-----.\n",
        "AKIA" + "SHORT123\n",
        "akia" + "q3example7key2id\n",
        "aws_secret_access_key = " + repeat(20) + "\n",
        "ghp_" + repeat(20) + "\n",
        "github_pat_example\n",
        "SLACK_TOKEN=xoxb-your-token-here\n",
        "sk-1234567890\n",
        "sk-proj-short\n",
        "risk-" + repeat(60) + "\n",
        "sk-ant-api03-short\n",
        "header = 'eyJhbGciOiJIUzI1NiJ9.notajwt'\n",
        "https://user@example.com/path\n",
        "http://localhost:8080/path@v2\n",
        "postgres://user:${DB_PASSWORD}@localhost/db\n",
        "postgres://user:<password>@localhost/db\n",
        "postgres://postgres:password@localhost/db\n",
        "mysql://root:****@localhost/db\n",
        "def create_agent(model: str) -> Agent:\n    return Agent(model)\n",
    ],
)
def test_lookalike_is_not_hidden(text) -> None:
    assert redact(text) == (text, 0)


def test_line_numbers_do_not_move() -> None:
    lines = [
        "import os",
        PRIVATE_KEY,
        f"TOKEN = '{GITHUB_TOKEN}'",
        f"other = '{SLACK_TOKEN}'  # and {AWS_ACCESS_KEY}",
        "print('done')",
    ]
    text = "\n".join(lines) + "\n"
    hidden, count = redact(text)

    assert count == 4
    before, after = text.split("\n"), hidden.split("\n")
    assert len(after) == len(before)
    assert after[0] == "import os"
    assert after[-2] == "print('done')"
    token_line = before.index(f"TOKEN = '{GITHUB_TOKEN}'")
    assert after[token_line] == "TOKEN = '[REDACTED:github_token]'"


def test_report_counts_secrets_per_file_and_in_total() -> None:
    files = {
        "config.py": f"A = '{GITHUB_TOKEN}'\nB = '{OPENAI_KEY}'\n".encode(),
        "README.md": f"Use `{AWS_ACCESS_KEY}`\n".encode(),
        "clean.py": b"x = 1\n",
    }
    result = scan_tarball(make_tar_gz(files))

    counts = {file.path: file.redaction_count for file in result.files}
    assert counts == {"README.md": 1, "clean.py": 0, "config.py": 2}
    assert result.report.secrets_redacted == 3
    config = next(file for file in result.files if file.path == "config.py")
    assert config.line_count == 2
    assert GITHUB_TOKEN not in config.text


# ---------------------------------------------------------------------------
# Uploads
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename", ["guide.md", "guide.markdown", "index.rst", "notes.TXT"]
)
def test_single_documentation_file(filename) -> None:
    result = scan_upload(filename, b"# Title\n\nBody\n", make_settings())
    [file] = result.files

    assert file.path == filename
    assert file.file_kind == "documentation"
    assert file.line_count == 3
    assert result.commit_sha is None
    assert result.report.entries_seen == 1


def test_upload_path_is_reduced_to_the_file_name() -> None:
    result = scan_upload(
        "C:\\Users\\me\\..\\docs\\guide.md", b"# Title\n", make_settings()
    )
    assert [file.path for file in result.files] == ["guide.md"]


@pytest.mark.parametrize(
    "filename", ["app.py", "guide.pdf", "docs.tar.gz", "README", "x.html"]
)
def test_unsupported_upload(filename) -> None:
    expect_error(
        ScanError, "unsupported_upload", scan_upload, filename, b"data", make_settings()
    )


def test_empty_upload() -> None:
    expect_error(
        ScanError, "unsupported_upload", scan_upload, "guide.md", b"", make_settings()
    )


def test_upload_too_large() -> None:
    settings = make_settings(upload_max_bytes=100)
    expect_error(
        ScanError, "download_too_large", scan_upload, "guide.md", b"x" * 101, settings
    )


def test_upload_not_utf8() -> None:
    data = "café".encode("latin-1")
    expect_error(
        ScanError, "no_indexable_files", scan_upload, "guide.txt", data, make_settings()
    )


def test_zip_keeps_only_documentation() -> None:
    data = make_zip(
        {
            "docs/index.md": b"# Index\n",
            "docs/api.rst": b"API\n===\n",
            "docs/app.py": b"print('hi')\n",
            "docs/.env": b"KEY=1\n",
            "docs/logo.png": b"\x89PNG",
        }
    )
    result = scan_upload("docs.zip", data, make_settings())

    assert [file.path for file in result.files] == ["docs/api.rst", "docs/index.md"]
    assert result.report.skipped == {
        "unsupported_type": 1,
        "credential_file": 1,
        "image": 1,
    }


def test_zip_folders_are_skipped() -> None:
    data = make_zip({"docs/": b"", "docs/index.md": b"# Index\n"})
    result = scan_upload("docs.zip", data, make_settings())

    assert result.report.skipped == {"directory": 1}
    assert result.report.files_kept == 1


# ---------------------------------------------------------------------------
# Real GitHub (off by default)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("SCANNER_NETWORK_TESTS") != "1",
    reason="set SCANNER_NETWORK_TESTS=1 to scan a real public repository",
)
def test_real_public_repository() -> None:
    ref = parse_github_url("https://github.com/octocat/Spoon-Knife")
    result = scan_github(ref, make_settings())

    assert re.fullmatch(r"[0-9a-f]{40}", result.commit_sha or "")
    assert "README.md" in {file.path for file in result.files}
    assert result.report.files_kept == len(result.files)
