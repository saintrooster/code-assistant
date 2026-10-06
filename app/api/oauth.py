"""GitHub OAuth. The access token is never logged."""

from urllib.parse import urlencode

import httpx

from app.settings import Settings


class OAuthError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class GitHubOAuth:
    """Exchange a GitHub code for the user's email address."""

    def __init__(
        self, settings: Settings, *, transport: httpx.BaseTransport | None = None
    ) -> None:
        self._settings = settings
        self._transport = transport

    def authorize_url(self, state: str) -> str:
        query = urlencode(
            {
                "client_id": self._settings.github_oauth_client_id,
                "redirect_uri": self._redirect(),
                "scope": "read:user user:email",
                "state": state,
            }
        )
        return f"https://github.com/login/oauth/authorize?{query}"

    def email_for_code(self, code: str) -> str:
        token = self._token(code)
        with httpx.Client(transport=self._transport, timeout=30.0) as client:
            user = client.get(
                "https://api.github.com/user",
                headers=_headers(token),
            )
            emails = client.get(
                "https://api.github.com/user/emails",
                headers=_headers(token),
            )
        if user.status_code >= 400:
            raise OAuthError("github_rejected", "GitHub did not return the user")
        body = user.json()
        email = _primary_email(emails.json() if emails.status_code < 400 else [])
        if email:
            return email
        login = str(body.get("login") or body.get("id") or "user")
        return f"{login}@users.noreply.github.com"

    def _token(self, code: str) -> str:
        secret = self._settings.github_oauth_client_secret
        if secret is None or not secret.get_secret_value():
            raise OAuthError("oauth_not_configured", "GitHub OAuth is not configured")
        with httpx.Client(transport=self._transport, timeout=30.0) as client:
            response = client.post(
                "https://github.com/login/oauth/access_token",
                data={
                    "client_id": self._settings.github_oauth_client_id,
                    "client_secret": secret.get_secret_value(),
                    "code": code,
                    "redirect_uri": self._redirect(),
                },
                headers={"Accept": "application/json"},
            )
        if response.status_code >= 400:
            raise OAuthError("github_rejected", "GitHub rejected the sign-in code")
        token = str(response.json().get("access_token") or "")
        if not token:
            raise OAuthError("github_rejected", "GitHub did not return an access token")
        return token

    def _redirect(self) -> str:
        return self._settings.app_base_url.rstrip("/") + "/auth/callback"


def _headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "pr1",
    }


def _primary_email(payload: object) -> str | None:
    if not isinstance(payload, list):
        return None
    verified = [row for row in payload if isinstance(row, dict) and row.get("verified")]
    for row in verified:
        if row.get("primary") and row.get("email"):
            return str(row["email"])
    for row in verified:
        if row.get("email"):
            return str(row["email"])
    return None
