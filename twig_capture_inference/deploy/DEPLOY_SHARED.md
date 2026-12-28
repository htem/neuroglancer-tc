# Deploying the Twig Capture viewers (one shared build)

Since 2026-12-28 every Twig Capture viewer on radagast runs from **one build**
in a shared checkout. `deploy_shared.sh` builds and switches it. The old
`deploy.sh`, which copied the build into one folder per dataset, is no longer
used.

## What changed

| | Before (`deploy.sh`) | Now (`deploy_shared.sh`) |
|---|---|---|
| Builds | One build copied into 6 folders under `twig_capture/viewers/twigcapture_<name>/` | One build in `twig_capture_neuroglancer/dist/client` |
| Where it is built | Any machine, then uploaded over ssh (one Duo prompt) | In the shared checkout, on O2 |
| Default state per dataset | Copied into each folder at deploy time | Read by nginx straight from `twig_capture_inference/deploy/<name>/default_state.json` in the checkout |
| Results per dataset | A `results` symlink in each folder | nginx maps `/twigcapture_<name>/results/` to `twig_capture/viewers/results_<name>/` |
| Rollback | `twigcapture_<name>.prev` (one level) | `deploy_shared.sh --rollback` (last 5 builds, and any under 14 days old) |
| `/twigcapture/` | Kevin's own checkout | The same shared build |

Every viewer now always runs the same code: no dataset can be left on an
older build.

## Layout

```
/n/data3_vast/hms/neurobio/htem2/
├── twig_capture_neuroglancer/           shared checkout, branch spelunker
│   ├── dist/
│   │   ├── client -> builds/<stamp>_<commit>      what nginx serves (a symlink)
│   │   └── builds/<stamp>_<commit>/               one folder per deploy
│   └── twig_capture_inference/deploy/<name>/default_state.json
└── twig_capture/viewers/results_<name>  results each viewer lists
```

## How a request is served

nginx has four blocks for the dataset viewers. Each lists the dataset names:
`banc`, `banc_orphans`, `banc_mitochondria`, `aedes`, `crantb` and `fanc`.

| Request | nginx serves |
|---|---|
| `/twigcapture_banc` | Redirect to `/twigcapture_banc/` |
| `/twigcapture_banc/default_state.json` | `twig_capture_neuroglancer/twig_capture_inference/deploy/banc/default_state.json` |
| `/twigcapture_banc/results/...` | `twig_capture/viewers/results_banc/...` |
| `/twigcapture_banc/<anything else>` | `twig_capture_neuroglancer/dist/client/<anything else>` |

The page and its code are the same for every dataset. The viewer picks its
dataset by asking for `default_state.json` beside its own address. A link
that carries its own state (`#!{...}`) ignores the default, so shared links
keep their state.

`/twigcapture/`, `/twigcapture_devqa/`, `/twigcapture_dev/` and
`/twigcapture_results/` have their own blocks and are not affected.

## Deploying

```bash
cd /n/data3_vast/hms/neurobio/htem2/twig_capture_neuroglancer
git pull                                                    # branch spelunker
twig_capture_inference/deploy/deploy_shared.sh             # build + switch (about 1 minute)
```

Then reload `https://radagast.hms.harvard.edu/twigcapture_banc/` to check.

Other commands:

```bash
twig_capture_inference/deploy/deploy_shared.sh --list        # builds, * = live
twig_capture_inference/deploy/deploy_shared.sh --rollback    # back to the previous build, instant
twig_capture_inference/deploy/deploy_shared.sh --to <build>  # switch to a listed build
```

Options:

- `--npm-ci` reinstalls `node_modules` first. This also happens on its own
  when they are missing or older than `package-lock.json`.
- `--force` deploys from a branch other than `spelunker`, or with uncommitted
  changes. Avoid it on the shared checkout.

The script uses the node in the `ng-chat-env` conda env. Set `NODE_BIN` to a
folder holding node 22 or newer to use another one; the system node v12
cannot build.

## What the script protects against

The build tool empties its output folder before writing (`clean: true` in
`rspack.config.ts`). Building straight into the folder nginx serves therefore
had three problems:

1. **Open tabs broke.** A page opened before a rebuild loads some code later,
   on demand, by hashed file names such as `34.550d….js`. The rebuild deleted
   those files, so the page got a 404 until reloaded. The script copies the
   previous build's `.js`, `.css` and `.wasm` files from the last 14 days into
   the new build, so older pages still find them.
2. **A half-written build could be served.** The script builds into
   `builds/<name>.partial` and renames it only when complete. It then switches
   `dist/client` to the new build with a single rename, so nginx always sees
   either the old build or the new one.
3. **There was no quick rollback.** Old builds stay in `dist/builds/`, and
   `--rollback` points `dist/client` back at the previous one, with no
   rebuild.

The first run turns the existing `dist/client` folder into
`builds/00000000_000000_legacy` before switching. After that, nginx always
reads through the symlink.

## Things to know

- **Default states are live.** nginx reads `default_state.json` from the
  checkout, so changing one, or a `git pull` that changes one, affects that
  viewer immediately, with no deploy. Change states only through commits and
  `git pull`.
- **Adding a dataset:**
  1. Commit `twig_capture_inference/deploy/<name>/default_state.json`.
  2. Create `twig_capture/viewers/results_<name>`.
  3. Add `<name>` to the list in all four nginx blocks, then run
     `sudo nginx -t` and `sudo systemctl reload nginx`.
- **Repointing a dataset's results** means changing the
  `twig_capture/viewers/results_<name>` symlink. No rebuild or nginx change
  is needed.
- **Testing** happens on `/twigcapture_devqa/` (Kevin's `neuroglancer_dev`
  checkout), not on the shared build.
- **The old copies** in `twig_capture/viewers/twigcapture_*` and their
  `.prev` folders are no longer served and can be archived. Keep
  `viewers/results_*`.
- **Results may move later** to `/twigcapture_results/<name>/`. That needs the
  catalogue URLs in `src/layer/segmentation/twig_inference/datasets.ts`
  changed and a rebuild. The results block in nginx would then become a
  redirect, so old links keep working.
