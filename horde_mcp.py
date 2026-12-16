"""
AI Horde MCP server

Gives Claude an image generation tool backed by AI Horde (https://aihorde.net).

Setup
    pip install "mcp[cli]" httpx
    export HORDE_API_KEY=your_key_here   # optional, defaults to anonymous (slow queue)
    python horde_mcp.py

Serves streamable HTTP on port 8000 (override with PORT).
MCP endpoint is  http(s)://<your-host>/mcp
Add that URL in Claude as a custom connector. It must be reachable over
public https, so host it somewhere (Render, Fly, Railway, a VPS) or run it
locally behind a tunnel like cloudflared.
"""

import asyncio
import os

import httpx
from mcp.server.fastmcp import FastMCP
from starlette.responses import PlainTextResponse

HORDE = "https://aihorde.net/api/v2"
API_KEY = os.environ.get("HORDE_API_KEY", "0000000000")
HEADERS = {
    "apikey": API_KEY,
    "Client-Agent": "claude-horde-mcp:1.0:unknown",
    "Content-Type": "application/json",
}

POLL_EVERY = 5      # seconds between status checks
MAX_WAIT = 300      # give up after this many seconds

mcp = FastMCP(
    "ai-horde",
    host="0.0.0.0",
    port=int(os.environ.get("PORT", "8000")),
)


@mcp.custom_route("/health", methods=["GET"])
async def health(request):
    return PlainTextResponse("ok")


def _snap(n: int) -> int:
    """Horde wants sizes as multiples of 64, between 64 and 1024."""
    return max(64, min(1024, round(n / 64) * 64))


@mcp.tool()
async def generate_image(
    prompt: str,
    negative_prompt: str = "",
    width: int = 512,
    height: int = 512,
    steps: int = 30,
    cfg_scale: float = 7.5,
    model: str = "",
    n: int = 1,
) -> str:
    """Generate an image with AI Horde and return download links.

    Args:
        prompt: What to draw. Be descriptive.
        negative_prompt: Things to avoid (e.g. "blurry, extra fingers").
        width: Pixels, snapped to a multiple of 64 (64 to 1024).
        height: Pixels, snapped to a multiple of 64 (64 to 1024).
        steps: Sampling steps (10 to 50 is sensible).
        cfg_scale: Prompt adherence (5 to 10 is sensible).
        model: Optional exact Horde model name. Empty lets the Horde pick.
        n: How many images (1 to 4).

    Links expire after roughly 30 minutes, so open or save them soon.
    """
    full_prompt = f"{prompt} ### {negative_prompt}" if negative_prompt else prompt

    body = {
        "prompt": full_prompt,
        "params": {
            "sampler_name": "k_euler_a",
            "cfg_scale": max(1.0, min(20.0, cfg_scale)),
            "width": _snap(width),
            "height": _snap(height),
            "steps": max(5, min(50, steps)),
            "n": max(1, min(4, n)),
        },
        "nsfw": False,
        "censor_nsfw": True,
        "r2": True,  # return download URLs instead of base64
        "shared": False,
    }
    if model:
        body["models"] = [model]

    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(f"{HORDE}/generate/async", json=body, headers=HEADERS)
        if r.status_code >= 400:
            return f"horde rejected the request ({r.status_code}) {r.text}"
        job_id = r.json()["id"]

        waited = 0
        while waited < MAX_WAIT:
            await asyncio.sleep(POLL_EVERY)
            waited += POLL_EVERY
            c = await client.get(f"{HORDE}/generate/check/{job_id}", headers=HEADERS)
            c.raise_for_status()
            info = c.json()
            if info.get("faulted"):
                return "the horde job faulted, try again or try another model"
            if info.get("done"):
                break
        else:
            # timed out, cancel so we don't hog the queue
            await client.delete(f"{HORDE}/generate/status/{job_id}", headers=HEADERS)
            return f"timed out after {MAX_WAIT}s waiting in the horde queue, try again later"

        s = await client.get(f"{HORDE}/generate/status/{job_id}", headers=HEADERS)
        s.raise_for_status()
        gens = s.json().get("generations", [])

    if not gens:
        return "job finished but no images came back"

    lines = []
    for i, g in enumerate(gens, 1):
        lines.append(
            f"image {i}  {g.get('img')}  (model {g.get('model')}, seed {g.get('seed')})"
        )
    return "\n".join(lines)


@mcp.tool()
async def list_models(limit: int = 15) -> str:
    """List image models currently available on the Horde, busiest first."""
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(
            f"{HORDE}/status/models", params={"type": "image"}, headers=HEADERS
        )
        r.raise_for_status()
        models = r.json()

    models.sort(key=lambda m: m.get("count", 0), reverse=True)
    out = [
        f"{m['name']}  workers {m.get('count', 0)}  queued {m.get('queued', 0)}"
        for m in models[: max(1, min(50, limit))]
    ]
    return "\n".join(out)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
