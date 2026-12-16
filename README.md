<h1 align="center">Aertak Reality Studio</h1>

<p align="center">
  <b>Drone and camera photos to aligned cameras, 3D Gaussian splat models, orthophotos and surface models.</b><br>
  Entirely on the GPU, on any recent NVIDIA, AMD or Intel graphics card. No CUDA required.
</p>

<p align="center">
  <img src="docs/images/studio-3d.jpg" alt="Aertak Reality Studio: a 928-photo survey as a 3D Gaussian splat model" width="100%">
</p>

Aertak Reality Studio turns a folder of photos into survey-grade products in minutes, not hours.
Every stage, from finding features in the photos to the finished orthophoto, runs on the GPU
through Vulkan or Direct3D 12. It runs in a window, from the command line, or from a browser
anywhere on your network, and all three share the same projects and queue.

## Unparalleled speed and precision

| Survey | Photos | Aligned | From photos to cameras | Whole job |
|---|---|---|---|---|
| Charlie, one block | 88 | 88 / 88, 0.70 px | **8 s** | **48 s**: cameras, 3.5M-splat model, 13 cm orthophoto, surface model |
| Campogalliano, five areas | 928 | 928 / 928, 0.55 px | **67 s** | **7 min 18 s**: cameras, 17.8M-splat model, 9,517 × 8,290 px orthophoto at 12.6 cm, surface model |

<sub>RTX 4090, Direct3D 12, Balanced preset. "Whole job" is alignment, training, orthophoto and
surface model through the processing queue.</sub>

Against a Metashape alignment of the same 928 photos, the camera positions agree to 11–17 cm
(median per area) once both are placed on the ground, with every photo aligned. Details of the
alignment and its measurements are in [docs/alignment.md](docs/alignment.md).

- **GPU from end to end**: features, matching, geometric verification, bundle adjustment,
  training, orthophoto and surface model all run as GPU compute shaders.
- **Any GPU**: Vulkan or Direct3D 12, dedicated or integrated, chosen in Studio's settings (a
  dedicated GPU is picked first). No CUDA toolkit, no vendor lock-in.
- **Any photos**: JPEG, PNG, TIFF, WebP or BMP, with or without GPS in their EXIF.
- **Any size**: memory is measured on the GPU and the work is sized to it. Large surveys are
  adjusted whole, so there are no seams, and trained in tiles of 250 photos so a large site keeps
  the detail of a small one.
- **Georeferenced**: GPS and gimbal angles give the start; the result is placed in UTM with a
  robust GPS fit, and every product carries its coordinate system. Photos without GPS work too, but
  their products are not georeferenced.

## Screenshots

<table>
<tr>
<td width="50%"><img src="docs/images/studio-ortho.jpg" alt="Orthophoto over the background map"><br><sub><b>Orthophoto</b> over OpenStreetMap: 9,517 × 8,290 px at 12.6 cm.</sub></td>
<td width="50%"><img src="docs/images/studio-dsm.jpg" alt="Surface model coloured by height"><br><sub><b>Surface model</b>, coloured by height.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/images/studio-training.jpg" alt="Training in progress"><br><sub><b>Live training</b>: the model grows in the view while the queue runs.</sub></td>
<td width="50%"><img src="docs/images/studio-projects.png" alt="The projects page"><br><sub><b>Projects</b> and the processing queue.</sub></td>
</tr>
</table>

## Features

**Processing**
- Alignment from the photos' GPS and gimbal angles, or from the matches alone for photos without
  them; drone photos, camera photos and video frames.
- 3D Gaussian splat models at four qualities (Ultrafast to Quality+), with live preview while training.
- Detail refinement on sharper photos.
- Orthophotos and digital surface models as GeoTIFFs, from draft to full photo resolution;
  georeferenced when the photos have GPS.
- Presets for the common jobs (Fast ortho, Fast DSM, Fast GS, Balanced, Maximum, Align only), or
  any step on its own. Every step queues; new models never replace old ones.
- A reconstruction region (a turned box, made automatically) that every step keeps to; edit it in
  3D or on the map.

**Viewing**
- 3D view of the model with the cameras, measuring tools, saved views and a mini-map.
- Hide big splats: one slider removes haze and floaters, relative to the model's own typical
  splat size, so the same setting suits a single building and a whole town.
- Orthophoto and surface model over a background map (OpenStreetMap or others, cached on the PC).
- Photo browser with zoom.

**Working together**
- One background service runs the queue; Studio, the command line and the web pages are all views
  of it. Close the window and the work goes on.
- Web pages for the local network with the same panels and views as Studio, including the 3D model.
- Users with roles (Viewer, Operator, Manager, Administrator) or single permissions, per project.
- Share links that need no login: a 3D page, the model as `.rad`, and XYZ map tiles of the
  orthophoto and surface model for QGIS, Leaflet, Cesium or MapLibre.
- A REST API with access keys, documented at `/api/docs`.
- A command line for scripts: `aertak new`, `add`, `run`, `queue`, `logs`, `export`.

**Extending**
- Add a tool with one Python file: its settings appear in Studio, the web pages and the command line.

## Install (Windows)

Download **Aertak-Reality-Studio-Setup-<version>.exe** from the
[latest release](https://github.com/MiroRavaProj/Aertak-Reality-Studio/releases/latest) and run it.
It asks for admin rights, installs in `C:\Program Files\Aertak Reality Studio` with nothing else
to download, and asks once where to keep your projects. It adds a desktop and Start menu shortcut
and an entry in Apps & features to remove it. Settings, logs and working files go to your own
`.aertak` folder (`%USERPROFILE%\.aertak`); the error logs are in its `logs` folder.

On the first start, and after a graphics driver update, it checks in a few seconds which graphics
API works on the GPU by drawing a small test model with each, and uses the first that works:
Vulkan, else Direct3D 12. If Studio still stops in the graphics driver, it starts again on the
other one. If that fails too, a window says what happened, with the error code and the log, and
lets you pick the graphics API and the GPU.

The program looks for a newer release each time it opens and shows what is new, with a button to update; Help >
Check for updates in Studio looks at once. Updating keeps your projects and settings. Set
`AERTAK_NO_UPDATE_CHECK=1` to turn the check off.

Windows may warn about an unknown publisher, because the installer is not signed: choose
**More info > Run anyway**.

### From the source

Double-click `install.bat`. It builds a self-contained Python in `runtime\python` and installs
everything into it; nothing is installed system-wide. For development, with the test tools:

```powershell
.\install.bat -Dev
```

Then `start-aertak.bat` opens Studio or runs it in the background for the web pages, and
`start-studio.bat` opens Studio directly (give it a project folder to open that project):

```powershell
.\aertak new "Survey"
.\aertak add "Survey" "E:\photos\survey"
.\aertak run "Survey" --preset balanced --wait
```

`installer\build.py` makes the installer from an installed copy (`dist\`).

The [guide](docs/studio.md) covers projects, presets, the reconstruction region, the command
line, the web pages, users and the API. The steps from photos to products are described in
[survey mode](docs/survey-plan.md).

## Requirements

- Windows 10 or 11, 64-bit.
- A GPU with Vulkan or Direct3D 12 (Shader Model 6.6); 12 GB of video memory or more is
  recommended for large surveys.

## Layout

| Folder | What |
|---|---|
| `src/aertak` | the service, queue, projects, Studio, web pages and API, the processing steps |
| `src/engine` | the GPU runtime, alignment (`sfm`, `survey`), training, viewer |
| `shaders` | Slang compute shaders |
| `installer` | the Windows installer: `build.py`, the setup program and the launcher (C#) |
| `tests` | `.\runtime\python\python.exe -m pytest -q` |

## Acknowledgements

Aertak Reality Studio builds on the work of others, with thanks:

- **PERF-GS** by Electronic Arts, the Gaussian splat trainer and viewer at the heart of the
  studio, under the licence in [LICENSE](LICENSE).
- **Keystone**, whose GPU alignment from GPS and gimbal angles the alignment follows, ported to Slang (MIT).
- **COLMAP** (ETH Zurich and UNC Chapel Hill), whose SIFT, matching, mapping and undistortion the
  alignment follows (BSD 3-Clause), and whose model format the studio reads and writes.
- **3D Gaussian Splatting** by Inria GRAPHDECO.
- **Slang** and **SlangPy**, **Dear ImGui** through imgui-bundle, **Spark** and **three.js** for
  the browser's 3D view, **GPUSorting**, and **OpenStreetMap** for the background map.

Full licence texts and notices are in [NOTICE.md](NOTICE.md).
