# Linux version: what it needs

Status: feature request. Nothing is implemented yet; this is what a first trial of version 0.3.0 showed.

**Goal.** Install and run Aertak Reality Studio on a Linux PC as on Windows: Studio, the background service, the
web pages and every processing step, on Vulkan, with NVIDIA, AMD and Intel cards.

**Answer.** It is close. Vulkan is already our main graphics API, and the code has many Linux branches. What is
missing is an installer, a handful of fixes, and above all tests on real graphics cards.

It is also easier than the Mac version: no new graphics API, so no new shader language and no work around
missing 64-bit numbers.

## What I tried

Version 0.3.0 in a clean Ubuntu 24.04 Docker container, Python 3.11, the pinned packages (only
`onnxruntime-directml` replaced by `onnxruntime`). No code was changed. Vulkan came from Mesa's *software* driver
(llvmpipe), which runs shaders on the processor: it shows whether things work, not how fast.

| | Result |
|---|---|
| Pinned packages | all have Linux builds |
| Tests without a graphics card | 931 passed, 21 skipped, none failed |
| Command line, background service | start and work (a project made and listed) |
| Alignment of the [baseline survey](baseline.md) | 88 of 88 photos, 2.8 cm median from the Windows reference, 8.6 cm the worst |
| Tests of the shaders | 334 passed, 8 skipped, 86 failed |
| Graphics check (`aertak.gpucheck`), so training and the 3D view | crashes on the software driver |

**The 86 failures.** 62 are crashes of the software driver. The one I traced is a call to address zero inside code
the driver had generated. The smallest tests that crash are those of the radix sort, which drawing and training
depend on. Most of the other 24 are wrong results in the same area (drawing, densification); two are alignment
tests that miss a tight tolerance by a little. The same tests pass on Windows on an RTX 4090. Whether the cause is
the driver, or something in our shaders that only shows there, **is not known yet**. A real card decides it.

**Not tried:** any real graphics card on Linux, training, the Studio window on a real desktop, speed, and
distributions other than Ubuntu 24.04. Docker and WSL on Windows cannot do it: NVIDIA has no Vulkan driver there.

## What has to change

### 1. Fixes, before anyone uses it

| What | Today on Linux | Where |
|---|---|---|
| **Delete** | Studio says "goes to the Recycle Bin", but the files are **deleted for good**. On Mac too. Use the desktop's trash (`gio trash`, or the freedesktop.org folders), and say so when there is none | `projects.py`, `recycle` |
| **Stop** | Ends only the step's main process; the processes it started may go on using the card. On Mac too. Start each step in its own process group and end the group | `queue.py`, `survey/engine.py` |
| Graphics memory in the alignment | Always taken as 8 GB: a 24 GB card is used as an 8 GB one, and a 4 GB card may run out. The code that reads the real value is there, but this step does not ask it | `compute/memory.py`, `free_bytes` |
| Memory of Intel cards | Not read (NVIDIA and AMD are) | `platform/linux.py` |

### 2. Installing and updating

Windows has `install.bat`, a C# installer and updates from inside the program. Linux needs its own of each:

- **From source:** an `install.sh` beside `install.ps1`, with a Python of its own in `runtime/python`, and
  `start-studio.sh`.
- **Pinned packages:** a lock file for Linux, because the sky mask's package is another one.
- **Download:** one `.tar.gz` with everything in it, for the user's own folder (`~/.local/share/aertak`), without
  admin rights, with an entry and icon in the applications menu. It keeps the small code-only updates of Windows.
  An AppImage or Flatpak can follow, if asked for.
- **System libraries:** a bare Ubuntu lacks `libatomic1`, `libx11-6` and `libxext6`, and needs `libvulkan1` and the
  card's driver. The installer should check and print the exact command.
- **Release:** a Linux build beside the Windows one in `release.yml`.

### 3. Smaller differences

- **Sky mask:** runs on the processor. `onnxruntime-gpu` would use NVIDIA cards, but is a 250 MB download.
- **Icon beside the clock:** Windows only. The service works without it.
- **A second start** does not bring the open window to the front.
- **Open and save windows** need `zenity` or `kdialog`; an installer check or our own dialog.
- **Feedback reports** do not name the processor and the graphics driver.
- **Wayland:** to be tried; Studio may run through XWayland.
- **360° panoramas:** faces are cut on Vulkan, because Direct3D 12 does not exist here. On Windows reading back
  over Vulkan was slow, so measure it.

## Which Linux

SlangPy's builds need glibc 2.34 or newer: **Ubuntu 22.04, Debian 12, Fedora 35 and RHEL 9, or later**. I propose to
support Ubuntu 24.04 first, and to treat the others as "should work". Only PCs with Intel or AMD processors (x86_64) at
first; builds of the packages for ARM exist too.

## How to test it

| Where | What for |
|---|---|
| **Docker** | Installing, the program's logic, the alignment, other distributions. Repeatable, and cleaned up by deleting it |
| **GitHub's Linux machines** | The tests without a graphics card on every change, so that Linux does not break unnoticed |
| **A real PC with Linux** | Training, the 3D view, the window, drivers and speed. Ubuntu on a separate SSD is enough |

Cards to cover: NVIDIA with its own driver, AMD and Intel with Mesa. The results have to match the Windows
references of the baseline dataset within the usual limits.

The container of the trial:

```dockerfile
FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git \
    libatomic1 libx11-6 libxext6 libgl1 libvulkan1 mesa-vulkan-drivers \
    libxrandr2 libxinerama1 libxcursor1 libxi6 xvfb xauth
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
RUN uv venv --python 3.11 /venv
ENV VIRTUAL_ENV=/venv PATH=/venv/bin:$PATH PYTHONPATH=/app/src \
    AERTAK_HOME=/tmp/aertak AERTAK_FEEDBACK_URL=http://127.0.0.1:9/none
COPY . /app
WORKDIR /app
RUN sed 's/^onnxruntime-directml.*/onnxruntime/' installer/requirements.lock > /tmp/lock.txt \
    && uv pip install -r /tmp/lock.txt pytest ruff "setuptools>=77"
# python -m pytest -q -m "not gpu"
```

## Order of work

1. The four fixes of section 1, each with a test. They help the Mac version too.
2. The tests without a graphics card on GitHub's Linux machines.
3. `install.sh`, the Linux lock file and `start-studio.sh`.
4. **Ubuntu on a real PC:** the graphics check, all tests, the baseline alignment and training. This decides how
   much shader work is left, so do it as early as possible.
5. AMD and Intel cards, with help from testers.
6. The download, updates and the release build.

## Done when

- One download installs and starts on a clean Ubuntu 24.04, without admin rights beyond the graphics driver.
- Photos become an alignment, a model, an orthophoto and a surface model, in Studio and on the web pages.
- The baseline numbers match Windows on at least one NVIDIA and one AMD card.
- Windows and Mac behave as before.

## To decide

- Is Ubuntu 24.04 on x86_64 the right first target?
- Is the `.tar.gz` enough for the first version, or is an AppImage expected?
- Is a version without a window, for servers, wanted too? The service and the web pages already work that way.
