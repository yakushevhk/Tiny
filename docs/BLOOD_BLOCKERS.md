# Official Blood UI/API blockers observed by Tiny

Pinned toolchain: Blood `0.0.26`; official `pkg/ui` package cache commit/content hash as installed by that release. These are upstream capability blockers, not Tiny design choices. Tiny does not substitute Electron, HTML, Rust, Swift, or a private UI fork.

## Cross-platform file picker

**Status:** blocked upstream in Blood v0.0.26.

Evidence: the installed official package exposes native windows, text fields, menus, clipboard, keyboard/pointer input, accessibility, and shell control, but no public cross-platform open-file/save-file picker API was found in `pkg/ui`, `pkg/ui.app`, host ABI, Linux host, macOS host, or Windows host sources. The only “picker” hits are generic in-window segmented/list controls, not OS file dialogs.

Tiny reproducer/impact: there is no symbol to call, so a compiling Tiny reproducer cannot be written without inventing a non-official API. The application therefore uses a genuine native single-line path field. Typing/pasting a path is fully local and clickable; it is not claimed to be a picker.

Actionable upstream need: a `ui`/`ui.app` host capability for open/save panels, with explicit multi-select, cancellation, UTF-8 paths, sandbox/permission semantics, and no blocking of the UI event loop.

## Drag and drop file input

**Status:** blocked upstream in Blood v0.0.26.

Evidence in official package source:

- `pkg/ui/window/caps.blood` defines `CAP_FILE_DROP` as bit 17, but its comment says “Reserved … host OS file-drop event delivery.”
- The same file states that reserved bits “must not advertise” the bit “until its host implementation and ABI header entry land.”
- `CAP_ACTIVE_MASK` is `0x47FFF`; bit 17 (`0x20000`) is not active. `CAP_RESERVED_MASK` is `0x38000` and includes it.
- No implemented file-drop event type or path payload API is exposed by the Linux shell or cross-platform `View`/`Shell` public API.

Tiny reproducer/impact: no host event exists to consume. A drop target cannot be implemented faithfully with the official package, and faking it through another toolkit is explicitly out of scope. The path field accepts multiple semicolon-separated paths instead.

Actionable upstream need: promote bit 17 to active, define drag enter/over/leave/drop events, expose a list of UTF-8/OS-native paths plus drop coordinates/modifiers, and implement it in at least the Linux and macOS shells.

## Multiline editable/selectable transcript document

**Status:** partially blocked upstream in Blood v0.0.26.

Evidence: official single-line `TextField` is implemented and genuine; Tiny uses it and manually verified editing/copying. The richer editor path is `Scene.edit_document`, but high-level `ui.app` callbacks do not expose a `Scene`, and storing linear document/editor ownership inside `ui.app` state violates the state's `Discard` requirement. Tiny's earlier multiline prototype compiled but did not edit/select under real input, so it was removed rather than presented as working.

Actionable upstream need: an officially supported retained multiline editor widget or a documented ownership pattern compatible with `ui.app.Runner` state, including selection, clipboard, undo/redo, IME, keyboard focus, and accessibility.

## Async child-process output in `ui.app`

**Status:** partial upstream API gap in Blood v0.0.26; Tiny has a bounded workaround.

Evidence: `ui.app.Shell` exposes an `fd` wake source, and `std.sys.IoChild` exposes nonblocking-ish `read_stdout_within(..., 0)`, but the installed official `std.sys.IoChild` API does not expose or transfer the child stdout file descriptor for registration with that shell wake source. Tiny therefore cannot make bridge output fully event-driven through the official high-level APIs.

Tiny reproducer/impact: compile-time API absence rather than a runtime crash. The application polls child stdout every 50 ms during initial startup/first-second responsiveness and every 200 ms in steady active operation, then stops polling when the job is terminal. This reduced the measured Linux llvmpipe UI process from roughly 240% CPU active and nonzero idle CPU to roughly 55–60% active and 0% idle in the local realtime injection check, at the cost of up to 200 ms additional steady-state visual update latency.

Actionable upstream need: a safe owned fd accessor or poll-token registration for `IoChild` stdout/stderr, with clear ownership, EOF semantics, cancellation, and cross-platform behavior; or an official `ui.app` child-process integration helper.

## Native OS microphone permission testability

**Status:** not a Blood API blocker; environment blocker.

The VM has no real microphone hardware or permission prompt. cpal device enumeration and virtual/injected capture are validated, but real permission denial, hot-unplug, and microphone capture remain unclaimed.

## FloatingPanel/OverlayHud rendering on the Linux X11 fallback

**Status:** blocked upstream for a true floating/HUD overlay in the tested Linux X11 environment; Tiny ships a compact standard status window instead and does not claim a true overlay.

Reproducer used in this repository on 2026-12-30:

1. In `main.blood`, declare the second `Win.Hud` window as either `WindowKind.OverlayHud` or `WindowKind.FloatingPanel` with size `(540, 104)`, origin `(24, 24)`, `visible: true`, and a simple opaque black/white `draw_overlay` frame.
2. Build with pinned Blood v0.0.26 and run on the Linux X11 desktop.
3. Toggle the window with the local Ctrl+O binding.
4. The OS window appears at the requested geometry with the correct title (`Tiny Live`), but its content remains entirely black even after further frames/theme changes; replacing only the kind with `WindowKind.Standard` makes the same draw callback render correctly. Captured evidence: `docs/screenshots/upstream-panel-black.png`; working standard-window fallback: `docs/screenshots/status-panel-black.png`.

This may be compositor/backend-specific. The official Linux package notes that Wayland layer-shell is optional and X11 fallback behavior differs, so Tiny does not treat the failure as proof that HUDs fail on every Linux compositor. It is proof that the tested X11 fallback cannot currently be claimed.

Actionable upstream need: a documented headless/native smoke test for `FloatingPanel` and `OverlayHud` on both Wayland layer-shell and X11 fallback, plus a public runtime capability/role query so applications can select a working fallback instead of opening a black window.

## System-wide hotkeys on Linux

**Status:** blocked upstream on Linux in Blood v0.0.26; local in-window Ctrl+O/Ctrl+1/Ctrl+2 shortcuts are implemented instead.

Evidence: the official API exposes `Window.register_hotkey` and `KeyIn.Hotkey`, and macOS/Windows host sources contain hotkey slot machinery. In the installed Linux host, both `blood_ui_register_hotkey` and `blood_ui_unregister_hotkey` are capability-gated stubs that ignore their arguments and return `0`; the hotkeys capability bit is not active. Therefore a genuine system-wide hotkey cannot be registered through the official Linux host.

Tiny reproducer/impact: no successful registration is possible; calling the API would return false. Tiny implements keyboard-accessible local shortcuts only: Ctrl+1/2/3 file/live/agent mode, Ctrl+Space local push-to-talk toggle, Ctrl+O compact status window. It does not claim global hotkey support.

Actionable upstream need: implement Linux global shortcut registration where the desktop portal/compositor permits it, expose denial/unsupported distinctly, and document whether X11, Wayland, and sandboxed environments differ.
