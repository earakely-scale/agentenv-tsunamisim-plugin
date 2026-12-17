"""`agent-env tsunamisim`: build the TsunamiSimEnv image and register it as the `tsunamisim` env on the gateway
provider in the configured (local) stores, and write the task bundle."""

from __future__ import annotations

import subprocess
from pathlib import Path

import click

from . import desk_tasks
from .server import ENV

IMAGE = "agentenv-tsunamisim-env"
REPO = "https://github.com/earakely-scale/agentenv-tsunamisim-plugin"


@click.group()
def tsunamisim():
    """TsunamiSimEnv: build and register the env, write the per-event tasks."""


def _checkout(source: Path | None) -> Path:
    """What to build from: ``source``, else the checkout an editable install runs from, else the cwd."""
    for root in [source] if source else [Path(__file__).resolve().parents[2], Path.cwd()]:
        if all((root / p).exists() for p in ("Dockerfile", "src/agentenv_tsunamisim", "data/v1/events.json")):
            return root
    raise click.UsageError(f"no checkout of {REPO} with data/v1 found; pass --source")


def _docker_platform() -> str:
    """The Docker host's own platform: the local gateway provider runs images without emulation."""
    try:
        out = subprocess.run(["docker", "version", "--format", "{{.Server.Os}}/{{.Server.Arch}}"], capture_output=True,
                             text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise click.ClickException(f"docker is not available: {e}") from e
    if out.returncode:
        raise click.ClickException(f"docker is not running: {out.stderr.strip()}")
    return out.stdout.strip()


@tsunamisim.command()
@click.option("--platform", "build_platform",
              help="Platform to build for. Default: the Docker host's (linux/arm64 on Apple Silicon); remote sandboxes "
                   "need linux/amd64.")
@click.option("--source", type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Checkout of this repo to build (with data/v1). Default: the editable install's, or the cwd.")
def setup(build_platform: str | None, source: Path | None):
    """Build the env image and register it as the MCP server env `tsunamisim` on the `gateway` provider."""
    from agent_env.artifact import DockerImageArtifact
    from agent_env.env import MCPServerEnv

    root = _checkout(source)
    build_platform = build_platform or _docker_platform()
    click.echo(f"Building {IMAGE} for {build_platform} from {root}")
    build = ["docker", "build", "--platform", build_platform, "-t", IMAGE, str(root)]
    if subprocess.run(build, check=False).returncode:
        raise click.ClickException("docker build failed")
    click.echo("Storing the image (docker save, can take a minute)")
    artifact = DockerImageArtifact.put(id=IMAGE, image_name=IMAGE,
                                       description="TsunamiSimEnv: the PTWC desk MCP server and the V1 event data")
    env = MCPServerEnv.put(id=ENV, docker_image_artifact=artifact, environment_name=ENV, env_provider_type="gateway")
    click.echo(f"Registered env {env.id!r} version {env.version} (image {artifact.image_name})")
    click.echo("Next: python scripts/desk_e2e.py --event 2021-03-04-kermadec (scripted, no model), or agent-env run "
               "bundles/tsunamisim --task 2021-03-04-kermadec (needs a model endpoint)")


@tsunamisim.command("tasks")
@click.option("--out", type=click.Path(file_okay=False, path_type=Path), default=None,
              help="Bundle folder. Default: bundles/tsunamisim in the checkout.")
@click.option("--event", "events", multiple=True, help="Event id (repeatable). Default: every event with data.")
@click.option("--agent", help="a2a_agent_id for deploy_agent. Default: the framework's default agent.")
def tasks(out: Path | None, events: tuple[str, ...], agent: str | None):
    """Write the task bundle: one task per event (the same as scripts/desk_tasks.py)."""
    out = out or _checkout(None) / "bundles" / desk_tasks.BUNDLE
    written = desk_tasks.generate(out, events=list(events) or None, agent=agent)
    click.echo(f"Wrote {len(written)} tasks to {out}")
