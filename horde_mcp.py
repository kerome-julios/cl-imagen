"""
AI Horde MCP server (async job version)

Gives Claude image generation backed by AI Horde (https://aihorde.net).
Generation is split into two tools so no single call waits on the queue
  start_image  submits a job and returns a job id right away
  get_image    checks the job and returns links once it's done

Setup
    pip install "mcp[cli]<2" httpx
    export HORDE_API_KEY=your_key_here   # optional, defaults to anonymous (slow queue)
    python horde_mcp.py

Serves streamable HTTP on PORT (default 8000).
MCP endpoint is  https://<your-host>/mcp
Health check is  https://<your-host>/health
"""

import os

import httpx
from mcp.server.fastmcp import FastMCP
from starlette.responses import PlainTextResponse

HORDE = "https://aihorde.net/api/v2"
API_KEY = os.environ.get("HORDE_API_KEY", "0000000000")
HEADERS = {
    "apikey": API_KEY,
    "Client-Agent": "claude-horde-mcp:1.1:unknown",
    "Content-Type": "application/json",
}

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
async def start_image(
    prompt: str,
    negative_prompt: str = "",
    width: int = 512,
    height: int = 512,
    steps: int = 30,
    cfg_scale: float = 7.5,
    model: str = "",
    n: int = 1,
) -> str:
    """Submit an image job to AI Horde and return a job id immediately.

    After calling this, call get_image with the job id. It may take a
    minute or several, so check back every 20 to 30 seconds.

    Args:
        prompt: What to draw. Be descriptive.
        negative_prompt: Things to avoid (e.g. "blurry, extra fingers").
        width: Pixels, snapped to a multiple of 64 (64 to 1024).
        height: Pixels, snapped to a multiple of 64 (64 to 1024).
        steps: Sampling steps (10 to 50 is sensible).
        cfg_scale: Prompt adherence (5 to 10 is sensible).
        model: Optional exact Horde model name. Empty lets the Horde pick.
        n: How many images (1 to 4).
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
    return f"job started. job_id {job_id}. call get_image with this id to check progress."


@mcp.tool()
async def get_image(job_id: str) -> str:
    """Check an AI Horde job and return image links if it's finished.

    If it's still running this returns the queue status, so just call it
    again a bit later. Links expire after roughly 30 minutes.

    Args:
        job_id: The id returned by start_image.
    """
    async with httpx.AsyncClient(timeout=30) as client:
        c = await client.get(f"{HORDE}/generate/check/{job_id}", headers=HEADERS)
        if c.status_code == 404:
            return "no such job. the id may be wrong or it expired."
        c.raise_for_status()
        info = c.json()

        if info.get("faulted"):
            return "the horde job faulted. try again or pick another model."

        if not info.get("done"):
            if info.get("is_possible") is False:
                return "no horde worker can serve this request. try a smaller size or another model."
            return (
                "still working. "
                f"queue position {info.get('queue_position')}, "
                f"waiting {info.get('waiting')}, processing {info.get('processing')}, "
                f"finished {info.get('finished')}, "
                f"estimated wait {info.get('wait_time')}s. check again shortly."
            )

        s = await client.get(f"{HORDE}/generate/status/{job_id}", headers=HEADERS)
        s.raise_for_status()
        gens = s.json().get("generations", [])

    if not gens:
        return "job finished but no images came back."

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
