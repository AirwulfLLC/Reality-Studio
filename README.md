# Aertak Reality Studio

Drone and camera photos to aligned cameras, Gaussian splat models, orthophotos and surface models.
Use it in a window (Studio), from the command line, or from a browser on the local network.

The GPU work runs on Python and Slang over Vulkan or Direct3D 12. Training is PERF-GS, from
Electronic Arts. Alignment is Keystone ported to Slang: SIFT features, matching and bundle
adjustment all on the GPU, with no CUDA ([details](docs/keystone-slang.md)). COLMAP's mapper is the
fallback, and COLMAP undistorts the photos, both on the CPU.

## Install (Windows)

Use Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Alignment and features also need tools in `.recon-tools/`. `.\aertak tools` lists them and where each
comes from.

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
| `tests` | `.\.venv\Scripts\python.exe -m pytest -q` |

## Licences

PERF-GS is © Electronic Arts, under the licence in [LICENSE](LICENSE). Third-party notices are in
[NOTICE.md](NOTICE.md).
