#!/usr/bin/env bash
# Deploy the Twig Capture viewer from the shared checkout (2026-12-28).
#
# radagast serves ONE build for every viewer: /twigcapture/ and each
# /twigcapture_<name>/ read <repo>/dist/client, and nginx takes each dataset's
# default_state.json from twig_capture_inference/deploy/<name>/ and its
# results from twig_capture/viewers/results_<name> (see the nginx blocks).
# This replaces deploy.sh, which copied the build into one folder per dataset.
#
# dist/client is a SYMLINK to the current build in dist/builds/. A deploy:
#   1. builds into dist/builds/<stamp>_<commit>.partial, renamed when complete,
#      so nginx never serves a half-written build;
#   2. copies in the previous build's .js/.css/.wasm files from the last 14
#      days that the new one lacks: a page opened before the deploy still finds
#      the hashed files it loads later (the build wipes its output, so without
#      this an open tab 404s on its next lazy-loaded piece);
#   3. switches dist/client to the new build in one rename;
#   4. keeps old builds for rollback (the last KEEP, and any under 14 days).
#
# Usage, from anywhere (runs on the checkout it lives in; branch spelunker):
#   twig_capture_inference/deploy/deploy_shared.sh            build + switch
#   twig_capture_inference/deploy/deploy_shared.sh --list     builds, current marked
#   twig_capture_inference/deploy/deploy_shared.sh --rollback switch back to the previous build
#   twig_capture_inference/deploy/deploy_shared.sh --to NAME  switch to a listed build
# Options: --npm-ci (reinstall node_modules first; automatic when they are
# missing or older than package-lock.json), --force (allow a dirty tree or a
# branch other than spelunker).
# Env: NODE_BIN (dir holding node >= 22; default: ng-chat-env if present),
#      TC_DIST (dist folder; default <repo>/dist -- set it only to test).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DIST="${TC_DIST:-$ROOT/dist}"
BUILDS="$DIST/builds"
LINK="$DIST/client"
KEEP=5
CARRY_DAYS=14
BRANCH=spelunker

NODE_BIN="${NODE_BIN:-/home/kd193/miniconda3/envs/ng-chat-env/bin}"
[ -x "$NODE_BIN/node" ] && export PATH="$NODE_BIN:$PATH"
umask 002

mode=deploy; target=""; npm_ci=0; force=0
while [ $# -gt 0 ]; do
  case "$1" in
    --list) mode=list ;;
    --rollback) mode=rollback ;;
    --to) mode=to; target="${2:?--to needs a build name}"; shift ;;
    --npm-ci) npm_ci=1 ;;
    --force) force=1 ;;
    -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

current() { [ -L "$LINK" ] && basename "$(readlink "$LINK")" || true; }
# completed builds, newest first (names start with a sortable stamp)
builds() { [ -d "$BUILDS" ] && ls -1 "$BUILDS" | grep -v '\.partial$' | sort -r || true; }

switch_to() {  # one rename: nginx sees the old build or the new one, never neither
  local name="$1"
  [ -f "$BUILDS/$name/index.html" ] || { echo "no build $BUILDS/$name" >&2; exit 1; }
  if [ -e "$LINK" ] && [ ! -L "$LINK" ]; then
    # first run: dist/client is still a real folder; keep it as a build
    local legacy="00000000_000000_legacy"
    echo "dist/client is a folder: moving it to builds/$legacy"
    mkdir -p "$BUILDS"; mv "$LINK" "$BUILDS/$legacy"
  fi
  ln -sfn "builds/$name" "$DIST/client.next"
  mv -Tf "$DIST/client.next" "$LINK"
  echo "dist/client -> builds/$name"
}

case "$mode" in
  list)
    cur="$(current)"
    for b in $(builds); do echo "$([ "$b" = "$cur" ] && echo '*' || echo ' ') $b"; done
    exit 0 ;;
  rollback)
    cur="$(current)"
    prev="$(builds | grep -vxF "$cur" | head -n 1)"
    [ -n "$prev" ] || { echo "no earlier build to roll back to" >&2; exit 1; }
    switch_to "$prev"; exit 0 ;;
  to)
    switch_to "$target"; exit 0 ;;
esac

# ---- deploy
cd "$ROOT"
br="$(git rev-parse --abbrev-ref HEAD)"
if [ "$force" = 0 ]; then
  [ "$br" = "$BRANCH" ] || { echo "on branch $br, not $BRANCH (use --force to deploy anyway)" >&2; exit 1; }
  [ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes (use --force to deploy anyway)" >&2; exit 1; }
fi
node -e 'process.exit(+process.versions.node.split(".")[0] >= 22 ? 0 : 1)' ||
  { echo "node $(node --version) is too old; set NODE_BIN to a node >= 22" >&2; exit 1; }
if [ "$npm_ci" = 1 ] || [ ! -d node_modules ] || [ package-lock.json -nt node_modules/.package-lock.json ]; then
  echo "npm ci"; npm ci --no-audit --no-fund
fi

name="$(date +%Y%m%d_%H%M%S)_$(git rev-parse --short HEAD)"
part="$BUILDS/$name.partial"
mkdir -p "$BUILDS"; rm -rf "$part"
echo "building $name"
node ./build_tools/cli.ts build --output "$part"
[ -f "$part/index.html" ] || { echo "build produced no index.html" >&2; exit 1; }

# carry over the previous build's recent hashed files (problem 1)
prev_dir=""
if [ -L "$LINK" ]; then prev_dir="$DIST/$(readlink "$LINK")"; elif [ -d "$LINK" ]; then prev_dir="$LINK"; fi
if [ -n "$prev_dir" ] && [ -d "$prev_dir" ]; then
  n=0
  while IFS= read -r f; do
    b="$(basename "$f")"
    [ -e "$part/$b" ] || { cp -p "$f" "$part/$b"; n=$((n + 1)); }
  done < <(find "$prev_dir/" -maxdepth 1 -type f -mtime -"$CARRY_DAYS" \( -name '*.js' -o -name '*.css' -o -name '*.wasm' \))
  echo "carried over $n file(s) from $(basename "$prev_dir")"
fi
chmod -R g+rwX,o+rX "$part"
mv "$part" "$BUILDS/$name"
switch_to "$name"

# prune: keep the newest KEEP and anything under CARRY_DAYS days; never the current one
cur="$(current)"; i=0
for b in $(builds); do
  i=$((i + 1))
  [ "$b" = "$cur" ] && continue
  if [ "$i" -gt "$KEEP" ] && [ -z "$(find "$BUILDS/$b" -maxdepth 0 -mtime -"$CARRY_DAYS")" ]; then
    echo "removing old build $b"; rm -rf "${BUILDS:?}/$b"
  fi
done
rm -rf "$BUILDS"/*.partial 2>/dev/null || true
echo "Deployed $name. Reload https://radagast.hms.harvard.edu/twigcapture_banc/ to check."
