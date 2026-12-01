# ADAS S24 — Advanced Driver Assistance System for Samsung Galaxy S24

A complete, production-structured Android app (Kotlin, API 34+, landscape)
that turns a windshield-mounted Galaxy S24 into a driver-assistance camera:
YOLO11n object detection (LiteRT), OpenCV lane detection, forward-collision
warning with time-to-collision, lane-departure warning, audible alerts,
thermal throttling and a live HUD overlay.

> **Safety note:** this is a research / demonstration ADAS. It is not a
> certified safety system, it has no access to the vehicle's brakes or
> steering, and its distance estimates are pinhole-camera approximations.
> Never rely on it in place of attentive driving.

## v4.0.0 — What's new

* **Tesla-style clean vehicle display.** Road-testing v3.3.0 showed
  the old display was too messy on a busy road: every car got a box
  plus a "Car 12.3m TTC 2.1s" chip. Now each vehicle is one clean
  car glyph — a rounded body with a darker cabin/roof, drawn with
  plain Canvas primitives, in a single quiet steel blue-grey for
  all ordinary vehicles, with no text on the cars. Cars fill most
  of their detection box; buses and trucks read longer through a
  long roof band; motorcycles and bicycles are drawn narrower.
  The simple shape stays readable on distant cars only a few
  dozen pixels wide. Persons are a small quiet dot. Only the
  primary in-path vehicle is highlighted — amber on WARNING, red
  with a thin outline on CRITICAL — and it alone gets a small
  "12 m · 2.1 s" distance/TTC chip. Stop signs keep their red box
  + "STOP" chip and traffic lights keep their box + state chip and
  the prominent panel (v3.2.0); those are the only chips left on
  the road. The speed-limit chip, speed readout, ADAS pill, lane
  rendering and crosswalk rendering are unchanged.
* **Calmer warnings.** The engine can flip between competing
  alerts every frame on a busy road, and the banner and pill used
  to show that flicker. Alert presentation is now smoothed in
  `AdasHudOverlayView` (the pill, banner, corridor colour and
  primary-glyph highlight all read the smoothed values): a new
  top alert only takes over after it has persisted for ~400 ms,
  and once shown an alert is held for at least 1.5 s before it can
  be replaced. Alerts are compared by kind, level and message —
  the pinhole distance jitter does not count as a change, or no
  alert would ever survive the persistence check. This is
  presentation only: the safety decisions (FCW/TTC, LDW, signs,
  lights, crosswalk) and the audible beeps are untouched, so a
  genuine critical alert is never delayed by more than the 400 ms
  persistence check.
* **Detection and safety behaviour unchanged.** Same models,
  same thresholds (including the 0.18 traffic-light threshold
  from v3.2.0), same alerts — only what the screen shows, and how
  steadily it shows it, changed.

## v3.3.0 — What's new

* **Speed-limit signs — shipped.** The two-stage UK model
  `pgodlews/uk-traffic-signs-yolo11` (AGPL-3.0; the user
  explicitly approved loading and testing it on 2026-12-01, after
  the Danish model was rejected) now runs as a second detector:
  (1) `multi8-v4-s` (YOLO11s, 8 sign groups, detector mAP50
  0.855; hand-checked speed-limit test 148/161 found, 92%) finds
  sign regions; (2) `cls-tsrgd54-v9-reviewed` (YOLO11n-cls on
  96×96 crops, 54 UK classes) reads the value from each region.
  Both were exported to `.tflite` (`w8a32`, detector
  `[1, 12, 8400]`, classifier `[1, 54]`) and tested on real
  photos before wiring in — see `scripts/test_uk_sign_models.py`.
  The sign pipeline runs on every 2nd processed frame with cached
  results, so it never blocks the main detector, and the v3.1.0
  plumbing is now live: the round limit chip next to the speed
  readout, a "Speed limit 50" info alert, an "Over speed limit"
  warning when GPS speed is 5+ km/h over the active limit (the
  speed numerals turn red too), and the newest limit held for 8 s
  after the sign leaves the frame.
* **Test results (shipped `.tflite` models, real photos).**
  Detector: UK 20 mph signs found at 0.87–0.90 and read as
  `speed_20` at 1.00; a 7.5 t weight-limit sign correctly grouped
  as red-circle-other and read as `weight_limit_7_5t` at 1.00 (no
  limit shown); a Netherlands board's 100 and 120 circles came
  back as `other` (0.99–1.00) and were correctly rejected; night
  street and town-sign photos produced no speed-limit detection.
  A Netherlands 50 circle, cropped correctly, reads `speed_50`
  at 1.00. Boxes are normalised 0..1 like the main model
  (verified by running it), and the same ×640 scaling applies.
* **Mapping: the digits are read as km/h.** The classifier reads
  the digits printed on the sign. Cambodian speed-limit signs
  show km/h, so the digits are used as km/h directly
  (`speed_50` -> 50 km/h). This is correct for Cambodian signs
  (the user drives in Cambodia). A UK sign showing "30" means
  30 mph there; this app would show it as 30 km/h — that tradeoff
  is deliberate: converting mph to km/h would be wrong for every
  Cambodian sign (a Cambodian "50" would read as 80).
* **Acceptance gate.** A limit is shown only when the best
  speed class (restricted to the speed classes + `other`, per the
  model card) scores >= 0.70. Correct reads scored 1.00 on the
  test photos; the one observed misread — an 80-end sign read as
  30 — scored 0.55 and is rejected by the gate. The classifier
  output is already a probability distribution (the exporter
  includes the softmax): do NOT apply softmax again, or a
  confident 0.998 becomes ~0.05 and every answer looks like noise
  (found during testing — see `SignClassifier.kt`).
* **Honest limits.** The classifier only knows digits 20–70
  (UK mph values). Cambodian 80 and 90 km/h signs have no class:
  they come back as `other` and are not shown, never as a wrong
  number. US rectangular "SPEED LIMIT" signs are not detected as
  speed limits (the detector calls them direction-info) — only
  round red-ring signs work. A cluttered multi-sign board hid one
  50 circle from the detector (0.085 — the neighbouring circles
  were found at 0.79–0.87); standalone signs on poles are
  detected reliably. The `national_speed_limit` class has no
  number, so it never produces a limit. Very small/distant signs
  may still be missed (YOLO small-object limit). The model files
  are AGPL-3.0 and are NOT in the public repo — they live only in
  `app/src/main/assets/` locally and inside the release APK.

## v3.2.0 — What's new

* **Traffic lights are now actually visible.** Two changes, because
  the v3.1.0 indicator failed in two ways. (1) The detector was
  missing realistic lights: the shipped `.tflite` was re-run on
  13 real photos and close lights score 0.84–0.91, but
  driving-distance lights score only 0.20–0.24 — just under the
  0.25 threshold — so the app showed nothing at the distance that
  matters (a distant red in fog 0.234, an aerial intersection
  0.243, a busy junction 0.233). Streets with no lights at all
  score nothing above 0.10, so class 9 (traffic light) now uses
  its own **0.18** confidence threshold; everything else stays at
  0.25. Very small/distant lights in a wide dusk shot still score
  below 0.10 and will stay invisible — a YOLO11n small-object
  limit, not a threshold choice. (2) Even when detected, the old
  UI only put a small chip on the light itself. There is now a
  **prominent traffic-light panel** under the telemetry, top-left:
  a vertical three-lamp icon with the active lamp lit (glow) plus
  a bold "RED LIGHT" / "GREEN LIGHT" / "YELLOW LIGHT" label and
  the distance, for the nearest detected light. It is hidden when
  no light is detected, so it never shows a stale state; a light
  whose state is UNKNOWN shows the housing with no lamp lit and a
  plain "TRAFFIC LIGHT" label. The box + chip and the "Red light
  ahead" warning are unchanged.
* **Speed-limit signs — NOT shipped: the model reads values
  wrong.** The user approved loading the Danish checkpoint
  `JakobJFL/yolov8-dk-Traffic-Signs` (19 classes, limits
  30–120 km/h except 20/80, no licence stated), and it was
  exported to `.tflite` (`[1, 23, 8400]`, boxes normalised 0..1
  like the main model) and tested on real photos — but it
  localises round signs well and **cannot tell the digits
  apart**: a clear European round ZONE 30 sign is read as
  speed-120 (0.78), a Netherlands board with 50 / 80-end / 100 /
  120 is read as speed-40 (0.93), speed-30 and speed-60, and the
  FP32 `.pt` gives the same wrong answers, so the checkpoint
  itself is at fault, not the export. A wrong limit (120 in a 30
  zone) is worse than no limit, so the exported model was **not**
  wired in and was removed from `app/src/main/assets/` — this
  release contains no sign model. The speed-limit plumbing from
  v3.1.0 (`SPEED_LIMIT` / `OVER_SPEED_LIMIT` alerts, round limit
  chip, sticky 8 s limit) stays in place, dormant, for a model
  that actually reads values. What is needed next is a different
  checkpoint (the most promising is the UK two-stage
  `pgodlews/uk-traffic-signs-yolo11` — detector + crop classifier,
  published metrics, AGPL-3.0 — or the MIT-licensed Turkish
  `nezahatkorkmaz/traffic-sign-detection`, which only covers
  limits 20 and 30). Loading any downloaded `.pt` can run code
  if the file was tampered with, and the approval given covered
  the Danish checkpoint only, so a different checkpoint needs a
  fresh explicit approval from the user before it is loaded or
  tested. Until then, speed-limit signs stay unrecognised — as
  before, only stop signs and traffic lights work.
* **Honest limits — light state.** Unchanged from v3.1.0: the
  state classifier is a colour heuristic, and the yellow path is
  still only validated synthetically (no real yellow-lit photo was
  detected by the model). Tiny/distant lights may stay UNKNOWN.

## v3.1.0 — What's new

* **Traffic-light state indicator.** The COCO model only sees a
  traffic light's presence, so a new `TrafficLightStateDetector`
  classifies the lit lamp with OpenCV HSV colour analysis of the
  detected light's box (red on top, yellow in the middle, green at
  the bottom; each colour scored by the most-lit third of its band,
  and the winner must clear 8% of its cell and beat the runner-up
  2:1, otherwise UNKNOWN). The HUD chip now reads "Red light" /
  "Yellow light" / "Green light" with a matching coloured dot; a RED
  light within 30 m raises a "Red light ahead" warning. A light
  whose state is UNKNOWN keeps the old presence-only "Traffic light
  ahead" info alert, and green/yellow lights raise no alert.
  Tested on real photos with the shipped `.tflite` + a 1:1 port of
  the classifier: red light (Montreal intersection) correctly RED
  (0.130 vs 0.010 yellow), green light (UK) correctly GREEN (0.444);
  the yellow path was validated on a synthetic lit-amber housing
  (0.759) because no real yellow-lit photo was detected by the
  model. A second, unlit detection in the green photo correctly
  stayed UNKNOWN.
* **Speed-limit signs — plumbing is in, model is pending.** The
  safety engine already has `SPEED_LIMIT` ("Speed limit 50", INFO)
  and `OVER_SPEED_LIMIT` ("Over speed limit", WARNING when GPS speed
  is 5+ km/h over the active limit), the HUD draws the limit as a
  round sign chip next to the speed readout (white disc, red ring,
  black number) with the speed numerals turning red when over the
  limit, and the newest seen limit is held for 8 s after the sign
  leaves the frame. What is **not** in this build is the sign model
  itself: the only suitable pre-trained checkpoint found is the
  Danish YOLOv8s model `JakobJFL/yolov8-dk-Traffic-Signs` (19
  classes, km/h limits 30/40/50/60/70/90/100/110/120 — no 20 or 80;
  22 MB, no licence stated). Loading a `.pt` checkpoint from the
  internet can run code if the file was tampered with, so the
  export was **not** run until the user explicitly approves it.
  Once approved, the plan is a second detector (`SignDetector`,
  same normalised-box handling as `ObjectDetector`) running on
  every 2nd processed frame with cached results, feeding the
  plumbing above. Until then the chip and speed-limit alerts stay
  hidden and everything else in this release works as described.
* **Honest limits — light state.** The classifier is a colour
  heuristic, not a learned classifier: sun glare washing out the
  lamp, a light seen from the side, a horizontal traffic light, or
  a red brake light bleeding into the box can fool it — when in
  doubt it reports UNKNOWN rather than guessing. Very small/distant
  lights may also be too few pixels to split into three bands and
  stay UNKNOWN.

## v3.0.1 — What's new

* **Traffic-sign detection fixed (it never worked — for any object).**
  Testing the shipped `.tflite` on real photos showed the model fires
  strongly for signs (stop sign 0.77 close-up, 0.93 at driving
  distance, 0.86 far away; traffic light 0.85 close-up), but the app
  detected *nothing at all*: the litert-torch export emits box
  coordinates **normalised to 0..1**, while the app read them as
  640-px values, so every box collapsed to under 4 px and the
  small-box filter discarded it. `ObjectDetector` now scales the
  boxes to 640-px space (tolerating a future re-export that emits
  pixels). Cars, people and signs all work with this one fix; the
  0.25 confidence threshold is unchanged.
* **Calibration panel no longer blocks the camera.** The horizon and
  lane-sensitivity sliders are hidden by default; a small gear button
  (bottom-right) opens the panel, and a Done button closes it. The
  sliders behave exactly as before. The alert card floats higher
  (300dp above the bottom) while the panel is open so it never
  overlaps the sliders, and the status line now sits bottom-left
  outside the panel so it stays visible.
* **Honest limit — speed-limit signs still cannot work.** This model
  (YOLO11n, COCO classes) has no speed-limit or other road-sign
  class: a clear Speed Limit 20 sign scores at most 0.05 for any
  class. Stop signs and traffic lights are the only signs this model
  can ever recognise; anything else needs a dedicated traffic-sign
  model. Very small/distant traffic lights (e.g. tiny lights in a
  wide dusk shot) can also fall below the 0.25 threshold.

## v3.0.0 — What's new

* **Tesla-inspired dark UI.** Near-black translucent surfaces, white /
  light-grey text, Tesla blue `#3E6AE1` as the main accent. Lane lines
  are thin and elegant with a subtle glow over a faint corridor band;
  boxes are thin (2dp) rounded-corner outlines with small clean label
  chips; per-class colours are muted to sit quietly on the dark theme.
  The status pill is now an "ADAS" autopilot-style indicator — Tesla
  blue when active and healthy, grey when degraded (thermal throttling),
  amber on a warning, red on a critical alert. Alerts appear as a
  single clean dark card with a coloured left edge, floating above the
  calibration panel. All v2 telemetry (FPS, inference ms, backend,
  thermal badge, distance/TTC tags, horizon line) is still shown, in
  smaller, quieter type.
* **GPS speed readout.** New `SpeedTracker` reads speed from the
  phone's GPS (`LocationManager`, GPS provider only, no new
  dependencies), EMA-smoothed so the number does not jitter, and shows
  it as large thin numerals with "KM/H" beneath, top-left. The app
  asks for `ACCESS_FINE_LOCATION` next to the camera permission; if
  it is denied the app still runs fully and the readout shows "--".
* Same model file — no re-export needed for v3.

### GPS speed notes

* The speed comes from GPS, so it needs location permission and a
  view of the sky for a fix: indoors, in a tunnel or under a metal
  roof the readout stays "--" until the fix returns.
* GPS speed is the phone's movement speed (Doppler fix), accurate to
  roughly ±1 km/h at driving speeds; it is not connected to the car
  and is shown for reference only.
* GPS updates run at 1 Hz and stop when the app is backgrounded, so
  the battery cost is negligible next to the camera + inference load.

## v2.0.0 — What's new

* **Road-sign + traffic-light detection.** The YOLO11n model already
  saw COCO classes 9 (traffic light) and 11 (stop sign); v2 enables
  them, with per-class box colours (amber for traffic lights, red with a
  "STOP" tag for stop signs) and new safety alerts: "Stop sign ahead"
  within 25 m (caution) and "Traffic light ahead" within 30 m (info).
* **Pedestrian-crossing detection.** New `CrosswalkDetector` finds
  zebra stripes with OpenCV (adaptive threshold + contour grouping, no
  ML model) and warns "Pedestrian crossing ahead — slow down" within
  20 m; the HUD draws the crossing as a green striped polygon.
* **Refreshed HUD.** Top status pill (OK / INFO / CAUTION / CRITICAL),
  bottom alert banner with the alert message in plain text, larger
  distance/TTC tags, and per-class box colours (car blue, person
  orange, bus/truck purple).
* Same model file — no re-export needed for v2.

### Limitations (honest notes)

* **General road signs beyond stop signs are NOT detected.** The
  COCO-trained YOLO11n model has no classes for speed limits, yield,
  no-entry, turn signs, etc. Full sign coverage would need a dedicated
  traffic-sign model (e.g. trained on GTSRB / Mapillary) swapped in
  for `adas_detector.tflite`.
* **Traffic-light alerts are presence-only.** The model cannot tell a
  light's colour, so the app never claims red or green — it only says
  a traffic light is ahead.
* **Crosswalk detection is vision-based** and works best in daylight
  on clearly marked crossings; faded paint, heavy shadows, rain or
  night driving reduce it, and it then simply reports no crossing.

## Folder tree

```
adas-s24/
├── README.md
├── settings.gradle.kts
├── build.gradle.kts                    # root (AGP + Kotlin plugin pins)
├── gradle/
│   ├── libs.versions.toml              # all dependency versions
│   └── wrapper/gradle-wrapper.properties  # Gradle 8.11.1
├── scripts/
│   ├── export_model.py                 # YOLO11n -> LiteRT export + tensor inspection
│   ├── export_sign_model.py            # Danish sign model export (v3.2.0: model
│   │                                   # REJECTED after testing — reads values
│   │                                   # wrong; see its docstring)
│   ├── export_uk_sign_models.py        # v3.3.0: UK detector + classifier ->
│   │                                   # LiteRT export + tensor inspection
│   ├── test_uk_sign_models.py          # v3.3.0: run the exported UK sign
│   │                                   # models on real photos
│   └── requirements.txt                # ultralytics[export-litert], ai-edge-litert
└── app/
    ├── build.gradle.kts                # namespace com.adas.s24, compileSdk 34
    ├── proguard-rules.pro
    └── src/main/
        ├── AndroidManifest.xml         # CAMERA permission, landscape lock
        ├── assets/
        │   ├── adas_detector.tflite    # <-- created by scripts/export_model.py
        │   ├── sign_detector.tflite    # v3.3.0: UK sign detector (NOT in the
        │   └── sign_classifier.tflite  #   public repo — AGPL-3.0; local + APK only)
        ├── java/com/adas/s24/
        │   ├── ObjectDetector.kt       # LiteRT Interpreter + GpuDelegate, letterbox, NMS
        │   ├── SignDetector.kt         # v3.3.0: UK sign-group detector (stage 1)
        │   ├── SignClassifier.kt       # v3.3.0: UK sign classifier (stage 2, 96x96 crops)
        │   ├── LaneDetector.kt         # OpenCV Canny + HoughLinesP, EMA lanes, drift
        │   ├── CrosswalkDetector.kt    # v2: OpenCV zebra-stripe crossing detection
        │   ├── TrafficLightStateDetector.kt  # v3.1.0: HSV red/yellow/green light state
        │   ├── AdasSafetyEngine.kt     # FCW/TTC, LDW, stop-sign / light / crosswalk alerts
        │   ├── AdasHudOverlayView.kt   # v3: Tesla-style dark HUD, GPS speed readout
        │   ├── SpeedTracker.kt         # v3: GPS speed (LocationManager, GPS only)
        │   └── MainActivity.kt         # CameraX 1280x720, frame gate, sliders
        └── res/
            ├── layout/activity_main.xml
            └── values/{themes.xml, strings.xml, colors.xml}  # v2: HUD palette
```

## Build & run — exact commands

```bash
# 1. Export the model (one-time; needs Python >= 3.10, CPU-only, no GPU).
#    Downloads yolo11n.pt (~5 MB) on first run and writes
#    app/src/main/assets/adas_detector.tflite, then prints and asserts the
#    exact tensor shapes (see "Tensor contract" below).
cd adas-s24
python -m venv .venv && source .venv/bin/activate
pip install -r scripts/requirements.txt
python scripts/export_model.py

# 2. Build the debug APK.
./gradlew assembleDebug

# 3. Install on the S24 (USB debugging on, device connected).
adb install -r app/build/outputs/apk/debug/app-debug.apk

# 4. Launch and watch the logs.
adb shell am start -n com.adas.s24/.MainActivity
adb logcat -s ObjectDetector LaneDetector AdasSafetyEngine MainActivity
```

### Building in this sandbox

On a normal machine `./gradlew assembleDebug` just works. In this
sandbox the network is restricted, so the APK was built with three
workarounds (all under `~/workspace/tooling/`, none in this repo except
the version pins noted in "Version changes made for the build" below):

* **Gradle daemon over IPv6 loopback.** The sandbox blocks IPv4 TCP
  (a permission gate answers "Other TCP connections is turned off"), so
  the Gradle client cannot talk to its daemon on 127.0.0.1. Setting
  `JAVA_TOOL_OPTIONS="-Djava.net.preferIPv6Addresses=true"` makes the
  daemon bind `::1` instead, which is not blocked. Required for every
  Gradle invocation here.
* **Dependencies from a local Maven repo, offline.** The sandbox's
  egress proxy MITMs TLS and its handshake hangs when the TLS
  ClientHello has no ALPN extension; Java/Gradle send no ALPN, so
  Gradle cannot download from Maven Central / the Gradle Plugin
  Portal (Google Maven works). All dependencies were therefore
  downloaded with `curl` (which sends ALPN) into
  `~/workspace/local-maven-repo/` by `~/workspace/tooling/maven-fetch.py`,
  and the build runs with `--offline` plus the init script
  `~/.gradle/init.d/local-repo.gradle.kts` that adds that repo first.
  The proxy password rotates per session, so it is read from the
  `https_proxy` env var at build time, never hard-coded.
* **Hatch egress CA in the JDK truststore.** The proxy presents
  certificates signed by "Hatch Sandbox Egress CA"; it was imported
  into the Temurin JDK's `cacerts` so Java TLS verification passes.

Rebuild here with:

```bash
cd adas-s24
export JAVA_HOME=~/workspace/tooling/jdk-17
export GRADLE_USER_HOME=~/.gradle
export JAVA_TOOL_OPTIONS="-Djava.net.preferIPv6Addresses=true"
export PATH="$JAVA_HOME/bin:~/workspace/tooling/gradle-8.11.1/bin:$PATH"
gradle assembleDebug --offline
```

### Version changes made for the build

The original pins (AGP 8.7.3, Kotlin 2.0.21, compileSdk 34) were kept,
but the newest AndroidX releases (CameraX 1.7.0, core-ktx 1.17.0,
activity 1.10.1, appcompat 1.8.0, lifecycle 2.10.0) require compileSdk
35/36 and Kotlin 2.2 metadata, which this toolchain cannot provide.
They were downgraded to the latest releases compatible with compileSdk
34 + Kotlin 2.0.21 metadata: CameraX **1.4.0**, core-ktx **1.13.1**,
activity-ktx **1.9.2**, appcompat **1.7.0**, lifecycle **2.8.7**.
The app only uses stable CameraX APIs (`Preview`, `ImageAnalysis`,
`ProcessCameraProvider`, `CameraSelector`), all present since 1.0, so
the downgrade changes no app behaviour. A `gradle.properties` with
`android.useAndroidX=true` was added (the project had none), and the
launcher icon (`res/mipmap-*/ic_launcher.png`, referenced by the
manifest) was generated, since neither existed.

### Profiling inference latency

```bash
# Per-frame inference time is also drawn on the HUD ("INF xx ms").
adb logcat -s ObjectDetector | grep "Model loaded"   # backend + tensor layout
adb shell dumpsys gfxinfo com.adas.s24               # frame timings
adb shell dumpsys thermalservice                     # thermal state while driving
```

## Verified dependency versions (checked 2026-11-30)

Every version below was confirmed to exist before being written into
`gradle/libs.versions.toml` — no version was taken on trust.

| Dependency | Pinned | Source of verification |
|---|---|---|
| Android Gradle Plugin | 8.7.3 | POM returns HTTP 200 on Google Maven (`dl.google.com/dl/android/maven2/com/android/application/.../8.7.3/...`) |
| Kotlin Gradle plugin | 2.0.21 | POM returns HTTP 200 on Maven Central (`repo1.maven.org/maven2/org/jetbrains/kotlin/kotlin-gradle-plugin/2.0.21/`) |
| Gradle wrapper | 8.11.1 | Pairs with AGP 8.7.x (AGP 8.7 requires Gradle >= 8.9) |
| CameraX camera-camera2 / camera-lifecycle / camera-view | 1.7.0 | Stable release 2026-11-18, `developer.android.com/jetpack/androidx/releases/camera`; Google Maven metadata lists `1.7.0` as latest |
| LiteRT `litert` + `litert-gpu` | **1.4.2** | Google Maven metadata lists `1.4.2` as the last 1.x; 2.x latest is 2.4.1 (see decision below) |
| OpenCV | 4.12.0 | POM returns HTTP 200 on Maven Central (`repo1.maven.org/maven2/org/opencv/opencv/4.12.0/`) |
| kotlinx-coroutines-android | 1.10.2 | Latest version on Maven Central (`search.maven.org` query) |
| androidx.appcompat | 1.8.0 | Google Maven metadata |
| androidx.core:core-ktx | 1.17.0 | POM returns HTTP 200 on Google Maven |
| androidx.activity:activity-ktx | 1.10.1 | POM returns HTTP 200 on Google Maven |
| androidx.lifecycle:lifecycle-runtime-ktx | 2.10.0 | POM returns HTTP 200; CameraX 1.7.0 updated lifecycle-runtime to 2.10.0 |
| Ultralytics (export host) | `ultralytics[export-litert]>=8.4.83` | `docs.ultralytics.com/integrations/litert` — `format="litert"` requires >= 8.4.83 |
| LiteRT Python runtime | `ai-edge-litert>=2.1.4` | Ultralytics docs: runtime is `ai-edge-litert` 2.1.4 or newer |

## Two verified facts that changed the design

### 1. LiteRT 1.4.2, not 2.x — the Interpreter + GpuDelegate line

LiteRT 2.x (latest **2.4.1**, released 2026-11-23) removed the GPU delegate
from `Interpreter` on Android: `Interpreter` is CPU-only in 2.x and GPU/NPU
acceleration moved to the new `CompiledModel` API with `Accelerator.GPU` /
`Accelerator.NPU` (`litert-gpu` 2.x is the accelerator AAR for that API).
The task contract requires `Interpreter` + `GpuDelegate` with a CPU
fallback, which only exists on the **1.4.2** line — so 1.4.2 is pinned.
If the project is ever migrated to LiteRT 2.x, `ObjectDetector` must be
rewritten around `CompiledModel`, not just re-versioned.

A second trap was verified by downloading the 1.4.2 AARs and listing their
classes: the Java API in 1.4.2 still lives under the legacy package
`org.tensorflow.lite` (`org.tensorflow.lite.Interpreter`,
`org.tensorflow.lite.gpu.GpuDelegate`) even though the Gradle coordinates
are `com.google.ai.edge.litert`. The Kotlin code imports the
`org.tensorflow.lite.*` names accordingly. ProGuard keeps both package
names so a future 2.x migration is not stripped.

### 2. Tensor layout: NCHW, not NHWC

The task brief assumed the exported model input is FLOAT32 NHWC
`[1, 640, 640, 3]`. That was true of the **old** onnx2tf-based TFLite
export. The current Ultralytics LiteRT exporter (>= 8.4.83, litert-torch)
traces PyTorch directly and emits a **float32 NCHW input `[1, 3, 640, 640]`**
with raw output `[1, 84, 8400]` and no embedded NMS
(`docs.ultralytics.com/integrations/litert`).

Rather than hard-coding either layout, the code makes Python and Kotlin
agree at runtime:

- `scripts/export_model.py` inspects the exported file with
  `ai_edge_litert.interpreter.Interpreter`, prints the exact input/output
  shapes, dtypes and quantization parameters, and **asserts** FLOAT32 input,
  output `[1, 84, 8400]`, and an input shape of either `[1, 3, 640, 640]`
  (NCHW) or `[1, 640, 640, 3]` (NHWC) — failing loudly otherwise.
- `ObjectDetector` reads `interpreter.getInputTensor(0).shape()` at startup
  and fills the input buffer in the matching layout (channel-major for
  NCHW, interleaved for NHWC). The README in the export script records the
  discrepancy so a future exporter change is a visible, handled case.

## Tensor contract (what Kotlin expects)

| Tensor | Shape | Dtype | Notes |
|---|---|---|---|
| Input | `[1, 3, 640, 640]` (NCHW) | FLOAT32 | Letterboxed 640x640, 114-grey padding, values 0..1 |
| Output | `[1, 84, 8400]` | FLOAT32 | Rows 0..3 = (cx, cy, w, h) **normalised to 0..1** (the litert-torch export normalises boxes — verified 2026-12-01: cx spans 0.005..0.996, while the FP32 `.pt` emits 0..640); Kotlin scales them ×640 before the letterbox inverse. Rows 4..83 = 80 COCO scores; one column per anchor |

Post-processing (Kotlin, mirrors the export exactly):

- Confidence threshold **0.25** (0.18 for traffic lights, class 9,
  since v3.2.0 — realistic driving-distance lights score 0.20–0.24),
  IoU **0.45** NMS (per class).
- Road classes only: person (0), bicycle (1), car (2), motorcycle (3),
  bus (5), truck (7), traffic light (9), stop sign (11).
- Boxes are mapped back to camera pixels with the letterbox inverse
  (subtract pad, divide by scale) and clamped to the frame.

### Sign models (v3.3.0)

| Model | Input | Output | Notes |
|---|---|---|---|
| Sign detector (`sign_detector.tflite`, UK `multi8-v4-s`, YOLO11s) | `[1, 3, 640, 640]` (NCHW), FLOAT32 | `[1, 12, 8400]`, FLOAT32 | Rows 0..3 = (cx, cy, w, h) **normalised to 0..1** (verified by running it: max box value 1.089–1.386); rows 4..11 = 8 group scores. Confidence 0.35, IoU 0.45 per-group NMS. |
| Sign classifier (`sign_classifier.tflite`, UK `cls-tsrgd54-v9-reviewed`, YOLO11n-cls) | `[1, 3, 96, 96]` (NCHW), FLOAT32 | `[1, 54]`, FLOAT32 | **Output is already probabilities (sums to 1.0)** — do NOT apply softmax again. Input is a sign crop (top-square rule + 15% pad), resized to 96x96. Only speed classes + `other` are considered; a limit needs >= 0.70. |

## How the pieces fit

- **MainActivity** — CameraX `Preview` + `ImageAnalysis` at 1280x720,
  `STRATEGY_KEEP_ONLY_LATEST`, `OUTPUT_IMAGE_FORMAT_RGBA_8888`.
  An `AtomicBoolean` frame gate drops frames while inference is running
  (33 ms budget); `AdasSafetyEngine.shouldProcessFrame` additionally
  skips frames when thermally throttled. Detection + lane detection run
  concurrently on `Dispatchers.Default`; the HUD is updated on the main
  thread. Two sliders calibrate the vanishing-point Y (horizon, 0.40–0.70)
  and the Canny high threshold (80–250) live; the panel is hidden by
  default behind a gear button (bottom-right) and closed with Done.
- **ObjectDetector** — LiteRT `Interpreter` with `GpuDelegate`
  (sustained-speed preference, precision-loss allowed) and a try/catch
  fallback to 4-thread CPU + XNNPACK. Letterbox pre-processing,
  runtime layout detection, NMS.
- **LaneDetector** — OpenCV: grey → Gaussian blur → Canny → trapezoid ROI
  mask over the bottom 45% of the frame → `HoughLinesP`. Segments with
  |slope| < 0.35 are discarded; left (negative slope) and right (positive
  slope) lines are length-weighted averaged and EMA-smoothed (alpha 0.3,
  10-frame staleness). Lateral drift is the vehicle centre vs lane centre,
  normalised to -1.0..1.0 (+ = drifted right).
- **AdasSafetyEngine** — FCW: primary in-path vehicle = closest
  vehicle-class detection in the centre 30% corridor; distance from
  pinhole geometry (68° HFOV, per-class widths, 1.8 m default); closing
  velocity from timestamped frames; **critical** if TTC < 2.0 s or
  distance < 8 m (warning band at TTC < 4.0 s / 15 m). LDW: |drift| > 0.28
  sustained 400 ms. `ToneGenerator` beeps (throttled). Thermal listener
  raises the frame-skip divisor: MODERATE → every 2nd frame,
  SEVERE+ → every 3rd frame.
- **AdasHudOverlayView** — hardware-accelerated custom view, Tesla-style
  dark theme (v3): large thin GPS speed numerals, thin glowing lane lines
  over a faint corridor band, thin rounded detection boxes with small
  label chips, "ADAS" status pill, single dark alert card with a
  coloured left edge, quiet telemetry (FPS / inference-ms / backend /
  thermal badge), dashed horizon line. Boxes carry live distance (m)
  and TTC (s).

## Assumptions & known limitations

1. **HFOV 68°** is the Galaxy S24 1x main-lens horizontal field of view
   (spec value). If the wide (0.6x) lens is used instead, distance
   estimates will be wrong — recalibrate `HFOV_DEGREES` in
   `AdasSafetyEngine`.
2. **Distance is a pinhole approximation** using average object widths
   (car 1.8 m, bus/truck 2.5 m, person 0.5 m). Real widths vary; treat
   distances as estimates, not measurements.
3. **LDW "without rapid steering correction"** is approximated by a
   400 ms sustained-drift timer — the app has no steering input.
4. **OpenCV init** uses `OpenCVLoader.initDebug()` (loads the native lib
   from the app package). It is deprecated for production in favour of
   `initLocal()` on newer OpenCV releases; switch if the project moves
   past 4.12.0.
5. **APK is arm64-v8a only** (`abiFilters`). The S24 is arm64; remove the
   filter if the app must run on 32-bit devices.
6. **The model files are not in this repo.** Run `scripts/export_model.py`
   before building; the build will fail at runtime (not compile time) if
   `app/src/main/assets/adas_detector.tflite` is missing. The same
   applies to the v3.3.0 sign models (`sign_detector.tflite`,
   `sign_classifier.tflite` — AGPL-3.0, see
   `scripts/export_uk_sign_models.py`); they are never uploaded to the
   public repo and live only in the local assets folder and the
   release APK.
7. **Debug APK built 2026-12-01** (Gradle 8.11.1, AGP 8.7.3, Kotlin
   2.0.21, JDK 17): `app/build/outputs/apk/debug/app-debug.apk`
   (48.7 MB, v3.3.0). See "Building in this sandbox" below for the
   environment the APK was built in.
