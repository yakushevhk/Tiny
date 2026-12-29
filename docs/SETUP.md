# Development setup notes

## Blood

Blood is pinned by `toolchain: "0.0.26"` in `package.blood` and by `package.lock` to upstream package commit `5e39bf1df33b6f948a10ad29dc8060682bf0233d`.

The development VM installed the official GitHub release `blood-0.0.26-linux-x86_64.tar.gz`; `sha256sum -c` against the release `SHA256SUMS.txt` passed before installation. The installed compiler reports:

```text
blood 0.0.26 (#9278c48e, store vintage #33f2e756)
```

The app is built with Clang 19 on this Linux VM:

```bash
export BLOOD_CC=/usr/bin/clang-19
```

## Linux native UI dependency

Blood Linux UI uses `wgpu-native v29`. Development used the official `gfx-rs/wgpu-native` release `v29.0.1.1` asset `wgpu-linux-x86_64-release.zip`. Upstream did not publish a SHA256 checksum asset for that zip; the locally computed pin is:

```text
95a4d90c071005a98d03eab348beaa6b07e16eb00d1dcdb9f8348f75eb97ec5a
```

Do not present this as an upstream-verified checksum. System libraries used on the VM include Wayland/X11, FreeType, HarfBuzz, Fontconfig, xkbcommon, Mesa Vulkan, ALSA development headers (`libasound2-dev`, required by cpal on Linux), and the ffmpeg runtime binary (used only as a controlled fallback decoder).

## Models

Run:

```bash
python3 scripts/download_models.py --dir models
```

The script verifies compressed artifact hashes and uncompressed runtime hashes. Models are optional cache/release assets and are not committed.
