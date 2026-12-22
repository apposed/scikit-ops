"""Release scikit-ops and the packages beside it to PyPI, each only if it needs it.

    uv run python bin/release.py           # release what needs it
    uv run python bin/release.py --check   # only say what it would do

The packages go in dependency order: opspec, ophelper, oprunner, scikit-ops.
Each one's version in pyproject.toml is compared with the newest on PyPI:

- The same, and nothing it ships has changed since: nothing to do.
- The same, but what it ships has changed: its version goes up one dev
  release (0.1.0.dev4 -> 0.1.0.dev5), committed as "Release <name> <version>",
  then it is released.
- Newer, so not on PyPI yet -- bumped by an earlier run whose upload failed,
  or by hand: released as it is, without another bump.
- Older than PyPI's: something is off, and it stops.

scikit-ops also ships the recipes its op environments are built from
(envs/*/pixi.toml), and each pins the scikit-ops it installs. Its release
sets them all to the version being released, in the same commit, so the
environments run the code just released; pins that do not match its version
are a reason to release, like a change.

Each release commit also carries uv.lock, refreshed with `uv lock`, since it
records the repo's own packages at their versions.

Releasing a package builds it, asks, prompts for a PyPI token (each time,
and again if an upload is refused), uploads it, and tags the commit
<name>-v<version>. A package released after a sibling released in the same
run first raises its floor on that sibling to the new version -- floors move
when a release ships, never ahead of it. At the end it offers to push the
release commits and tags.

It will not start from uncommitted changes in what a package ships, or from
a main that is behind GitHub's.
"""

import argparse
import getpass
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

from packaging.version import Version

ROOT = Path(__file__).resolve().parent.parent

#: name, directory, and what of the repo the package ships -- changes
#: elsewhere (tests, docs, notebooks) do not need a release.
PACKAGES = [
    ("opspec", "opspec", ["opspec/src", "opspec/pyproject.toml"]),
    ("ophelper", "ophelper", ["ophelper/src", "ophelper/pyproject.toml"]),
    ("oprunner", "oprunner", ["oprunner/src", "oprunner/pyproject.toml"]),
    ("scikit-ops", ".", ["src/skop", "envs", "pyproject.toml"]),
]


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout.strip()


def pyproject(directory):
    return ROOT / directory / "pyproject.toml"


def version_of(directory):
    with open(pyproject(directory), "rb") as f:
        return tomllib.load(f)["project"]["version"]


def on_pypi(name):
    """Every version of *name* PyPI has, with when it was first uploaded."""
    try:
        with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=30) as r:
            releases = json.load(r)["releases"]
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return {}
        raise
    return {version: min((f["upload_time_iso_8601"] for f in files), default=None)
            for version, files in releases.items()}


def released_at(name, version, uploaded):
    """The commit *version* was released from: its tag, or failing that (early
    releases were not tagged), main as it was when PyPI got the upload."""
    tag = f"{name}-v{version}"
    if git("tag", "--list", tag):
        return tag
    return git("rev-list", "-1", f"--before={uploaded}", "HEAD")


def env_recipes():
    """The op environments' recipes that pin scikit-ops."""
    return [path for path in sorted((ROOT / "envs").glob("*/pixi.toml"))
            if re.search(r'^scikit-ops = "==', path.read_text(), re.MULTILINE)]


def stale_pins(version):
    """The recipes whose scikit-ops pin is not *version*."""
    return [path for path in env_recipes()
            if f'scikit-ops = "=={version}"' not in path.read_text()]


def pin_envs(version):
    """Pins every recipe to scikit-ops *version*; the recipes it changed."""
    changed = stale_pins(version)
    for path in changed:
        path.write_text(re.sub(r'^scikit-ops = "==[^"]+"', f'scikit-ops = "=={version}"',
                               path.read_text(), count=1, flags=re.MULTILINE))
    return changed


def refresh_lock():
    """Runs `uv lock`; whether uv.lock now differs from what is committed."""
    subprocess.run(["uv", "lock"], cwd=ROOT, check=True, capture_output=True)
    return subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "uv.lock"],
                          cwd=ROOT).returncode != 0


def next_dev(version):
    """0.1.0.dev4 -> 0.1.0.dev5; None for a version that is not a dev release."""
    v = Version(version)
    return f"{v.base_version}.dev{v.dev + 1}" if v.is_devrelease else None


def set_version(directory, old, new):
    path = pyproject(directory)
    text = path.read_text()
    path.write_text(text.replace(f'version = "{old}"', f'version = "{new}"', 1))


def raise_floors(directory, released_now):
    """Raises this package's floors on siblings released in this run; what it raised."""
    path = pyproject(directory)
    text = path.read_text()
    raised = []
    for sibling, version in released_now.items():
        pattern = re.compile(rf'(["\']{re.escape(sibling)}>=)([^,"\';\s]+)')
        match = pattern.search(text)
        if match and match.group(2) != version:
            text = pattern.sub(rf"\g<1>{version}", text, count=1)
            raised.append(f"{sibling}>={version}")
    path.write_text(text)
    return raised


def build_and_upload(name, version, directory):
    """True once uploaded; False if the user said no."""
    with tempfile.TemporaryDirectory() as out:
        subprocess.run(["uv", "build", "--no-sources", "--out-dir", out, str(ROOT / directory)],
                       check=True, capture_output=True)
        files = sorted(str(p) for p in Path(out).iterdir())
        for f in files:
            print(f"  built {Path(f).name}")
        if input(f"  Upload {name} {version} to PyPI? [y/N] ").strip().lower() != "y":
            return False
        while True:
            token = getpass.getpass(f"  PyPI token for {name}: ")
            env = dict(os.environ, UV_PUBLISH_TOKEN=token)
            if subprocess.run(["uv", "publish", *files], env=env).returncode == 0:
                return True
            if input("  The upload failed. Try another token? [y/N] ").strip().lower() != "y":
                raise SystemExit(f"Stopped. {name} {version} is committed but not on PyPI; "
                                 "the next run uploads it without bumping it again.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only say what it would do")
    check_only = parser.parse_args().check

    git("fetch", "-q", "origin")
    if int(git("rev-list", "--count", "HEAD..origin/main")):
        raise SystemExit("main is behind GitHub's: pull first.")
    dirty = git("status", "--porcelain", "--", *[p for _, _, ships in PACKAGES for p in ships])
    if dirty and not check_only:
        raise SystemExit(f"Uncommitted changes in what the packages ship:\n{dirty}")

    released_now = {}  # name -> version, uploaded in this run
    tags = []
    for name, directory, ships in PACKAGES:
        version = version_of(directory)
        pypi = on_pypi(name)
        newest = max(pypi, key=Version) if pypi else None
        print(f"\n{name} {version} (newest on PyPI: {newest or 'none'})")

        if newest and Version(version) < Version(newest):
            raise SystemExit(f"  {version} is older than PyPI's {newest}: sort that out by hand.")

        if version in pypi:
            base = released_at(name, version, pypi[version])
            changes = git("log", "--format=%h %s", f"{base}..HEAD", "--", *ships)
            stale = stale_pins(version) if name == "scikit-ops" else []
            if not changes and not stale:
                print("  unchanged since it was released: nothing to do")
                continue
            if changes:
                print("\n".join("    " + line for line in changes.splitlines()))
            if stale:
                print(f"    {len(stale)} environment recipe(s) pin another scikit-ops")
            bumped = next_dev(version)
            if bumped is None:
                raise SystemExit(f"  changed, but {version} is not a dev release: choose its "
                                 "next version by hand.")
            print(f"  changed since {version}: goes up to {bumped}")
            if check_only:
                continue
            set_version(directory, version, bumped)
            version = bumped
            reason = f"Release {name} {version}"
        else:
            print("  not on PyPI yet: released as it is")
            if check_only:
                continue
            reason = None

        raised = raise_floors(directory, released_now)
        if raised:
            print(f"  needs {', '.join(raised)}")
        pinned = pin_envs(version) if name == "scikit-ops" else []
        if pinned:
            print(f"  environments pinned to scikit-ops {version}: {len(pinned)} recipe(s)")
        locked = refresh_lock()
        if reason or raised or pinned or locked:
            git("add", str(pyproject(directory)), *[str(path) for path in pinned],
                *(["uv.lock"] if locked else []))
            message = (reason or (f"Raise {name}'s floors" if raised else None)
                       or (f"Pin the op environments to scikit-ops {version}" if pinned else None)
                       or "Refresh uv.lock")
            if raised:
                message += f"\n\nNeeds {', '.join(raised)}, released with it."
            if pinned:
                message += (f"\n\nThe op environments install it: their recipes pin "
                            f"scikit-ops=={version}.")
            git("commit", "-q", "-m", message)

        if not build_and_upload(name, version, directory):
            raise SystemExit(f"Stopped before uploading {name} {version}; it is committed, "
                             "and the next run releases it without bumping it again.")
        tag = f"{name}-v{version}"
        git("tag", tag)
        tags.append(tag)
        released_now[name] = version
        print(f"  uploaded, and tagged {tag}")

    if tags and input("\nPush the release commits and tags to GitHub? [y/N] ").strip().lower() == "y":
        subprocess.run(["git", "push", "origin", "main", *tags], cwd=ROOT, check=True)


if __name__ == "__main__":
    sys.exit(main())
