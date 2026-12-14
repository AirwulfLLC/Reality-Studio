# Changelog

Each release's section here is the top of its release page on GitHub.

## 0.2.2

**New**
- Photos without GPS are processed. They are aligned from the matches alone into a level model in local units, with no coordinate system. The 3D model is made as usual; the orthophoto and surface model need GPS: those steps are skipped with a note.
- Studio shows the Aertak logo on its taskbar button and title bar, and has its own taskbar group.

**Fixed**
- Studio no longer redraws 30 times a second when nothing happens: after 2 s with no input it draws 5 frames a second and wakes at once on the mouse or keyboard.

## 0.2.1

**New**
- On first start (and after a driver or GPU change) the program tests Vulkan and DirectX 12 on this computer in a few seconds and uses one that works. Nothing has to crash first. The choice stays in Settings (Automatic, Vulkan, DirectX 12).

## 0.2.0

**New**
- Installs for all users in Program Files, so the installer asks for admin rights. An older per-user install is removed.
- When the program stops unexpectedly, a window says why, shows the error code and the end of the log, and can copy the details or open the logs folder. After a graphics crash it retries once with the other graphics API.
- Works on integrated graphics, including DirectX 12 only. With more than one GPU the most powerful is used by default, and Settings can pick another.
- A spinner shows while a model, map or photo loads, and the interface stays responsive.
- PNG, TIFF, WebP and BMP photos, besides JPEG.

**Fixed**
- Logs are in a `logs` folder (in `%USERPROFILE%\.aertak` for installed copies) and are named `aertak_<date>.log`.
