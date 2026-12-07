# Generated with OpenAI Codex; see ATTRIBUTION.md.
"""Authenticated research API transport; POST retries belong to the runner."""
import os
from pathlib import Path
import shlex

import httpx

from .gto_adapter import GAME

BASE_URL = 'https://researcher.gtowizard.com'


class APIError(RuntimeError):
    def __init__(self, status, message, retry_after=None):
        self.status, self.retry_after = status, retry_after
        super().__init__(f'HTTP {status}: {message}')

    @property
    def transient(self):
        return self.status in (429, 500, 502, 503, 504)

    @property
    def rejected(self):
        return self.status in (429, 502, 503, 504)


def load_key(env_file=None):
    key = os.environ.get('GTO_WIZARD_API_KEY')
    if key is None and env_file:
        for line in Path(env_file).read_text().splitlines():
            name, sep, value = line.strip().partition('=')
            if sep and name.removeprefix('export ').strip() == 'GTO_WIZARD_API_KEY':
                parts = shlex.split(value, comments=True)
                if len(parts) > 1:
                    raise ValueError('malformed GTO_WIZARD_API_KEY assignment')
                key = parts[0] if parts else ''
    if not key or any(c in key for c in '\r\n'):
        raise ValueError('GTO_WIZARD_API_KEY is missing or malformed')
    return key


class Client:
    def __init__(self, key, concurrency=5, transport=None):
        self.key = key
        self.http = httpx.AsyncClient(
            base_url=BASE_URL, headers={'X-API-Key': key, 'User-Agent': 'ppo-poker-bot/0.1'},
            timeout=httpx.Timeout(180, connect=15, write=30, pool=30),
            limits=httpx.Limits(max_connections=concurrency + 2, max_keepalive_connections=concurrency + 2),
            follow_redirects=False, transport=transport,
        )

    async def close(self):
        await self.http.aclose()

    async def request(self, method, path, payload=None):
        response = await self.http.request(method, path, json=payload,
                                           params={'game_name': GAME} if method == 'GET' else None)
        if response.status_code != 200:
            raise APIError(response.status_code, response.text.replace(self.key, '[REDACTED]')[:600],
                           response.headers.get('Retry-After'))
        return response.json()

    async def results(self):
        return await self.request('GET', '/results')

    async def unfinished(self):
        return await self.request('GET', '/hands/in-progress')
