"""Decide whether a request may use this Web server.

The server runs calculations as the user who started it. A loopback port is
visible to every account on a shared node and to every page open in the user's
browser, so requests are checked for an access token (when the server has one),
for their origin, and for the host name they were sent to.
"""

from __future__ import annotations

import hmac
import ipaddress
from typing import Any, Optional
from urllib.parse import urlparse


def cookie_name(port: int) -> str:
    # Cookies are shared between ports of one host, so the name carries the port.
    return 'pyscf-agent-token-{0}'.format(port)


def token_matches(candidate: Optional[str], token: str) -> bool:
    return hmac.compare_digest((candidate or '').encode('utf-8'), token.encode('utf-8'))


def cookie_token(headers: Any, name: str) -> Optional[str]:
    # Other programs on this host share the header. SimpleCookie stops at the
    # first value it cannot parse (such as JSON), so read the pairs one by one.
    for pair in (headers.get('Cookie') or '').split(';'):
        key, separator, value = pair.partition('=')
        if separator and key.strip() == name:
            return value.strip()
    return None


def is_same_origin(headers: Any) -> bool:
    """False for a request that a page of another site made in the browser.

    Browsers send Sec-Fetch-Site themselves and pages cannot change it. It also
    holds behind a proxy that rewrites Host. Clients other than browsers send
    neither header and are accepted.
    """
    site = headers.get('Sec-Fetch-Site')
    if site:
        return site in ('same-origin', 'none')
    origin = headers.get('Origin')
    if not origin:
        return True
    parsed = urlparse(origin)
    return parsed.scheme in ('http', 'https') and parsed.netloc.lower() == (headers.get('Host') or '').lower()


def is_loopback(host: Optional[str]) -> bool:
    """Whether a bind address or a Host header names this machine only."""
    try:
        name = urlparse('//' + (host or '')).hostname or ''
    except ValueError:
        return False
    if name == 'localhost' or name.endswith('.localhost'):
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False
