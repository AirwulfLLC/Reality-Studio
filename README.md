# Aertak Reality Studio

Drone and camera photos to aligned cameras, Gaussian splat models, orthophotos and surface models.
Use it in a window (Studio), from the command line, or from a browser on the local network.

The GPU work runs on Python and Slang over Vulkan or Direct3D 12, on any recent GPU: no CUDA and
no COLMAP. Training is PERF-GS, from Electronic Arts. Alignment is Keystone ported to Slang: SIFT
features, matching and bundle adjustment all on the GPU ([details](docs/keystone-slang.md)). Photos
without camera angles start from poses found from the matches alone.

## Install (Windows)

Double-click `install.bat`, or run:

```powershell
.\install.bat -Dev
```

It builds a self-contained Python 3.11 in `runtime\python` (a copy of an installed 3.11, else
Python.org's package) and installs the studio into it; the launchers use it. Keeping Python on the
studio's own drive is what lets Direct3D 12 load the bundled Agility SDK (Shader Model 6.6).
`-Dev` adds the test tools.

## Start

Double-click `start-aertak.bat`, or `start-studio.bat` to open Studio directly. The
[guide](docs/studio.md) covers projects, presets, the reconstruction region, the command line, the
web pages and the API. The steps from photos to products are in [survey mode](docs/survey-plan.md).

## Layout

| Folder | What |
|---|---|
| `src/aertak` | service, queue, projects, Studio, web pages and API, the work steps |
| `src/engine` | GPU runtime, PERF-GS training, viewer, survey alignment |
| `shaders` | Slang shaders |
| `tests` | `.\runtime\python\python.exe -m pytest -q` |

## Licences

PERF-GS is © Electronic Arts, under the licence in [LICENSE](LICENSE). Third-party notices are in
[NOTICE.md](NOTICE.md).
