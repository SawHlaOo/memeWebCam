# MemeCam

MemeCam is a local webcam application that uses OpenCV and MediaPipe to detect
eight hand gestures and several visible facial actions. It matches the current
action to images that you provide in the `memes/` folder. It does not identify
people, save video, or download memes.

## Project structure

```text
MemeCam/
|-- main.py
|-- config.py
|-- requirements.txt
|-- README.md
|-- detectors/
|   |-- __init__.py
|   |-- face_detector.py
|   |-- hand_detector.py
|   `-- mediapipe_compat.py
|-- core/
|   |-- __init__.py
|   |-- action_recognizer.py
|   |-- meme_cam.py
|   `-- meme_manager.py
|-- memes/
|   `-- __init__.py
`-- tests/
    |-- __init__.py
    |-- test_action_recognizer.py
    |-- test_hand_detector.py
    |-- test_mediapipe_compat.py
    `-- test_meme_manager.py
```

The `memes/` directory is both a Python package and the place for your image
folders. Add one subfolder per action as shown below. Keep your own images in
these folders; MemeCam never downloads them.

```text
memes/
|-- thumbs_up/
|   `-- my-image.jpg
|-- peace_sign/
|   `-- my-image.png
|-- open_palm/
|-- fist/
|-- pointing_finger/
|-- heart_hands/
|-- finger_heart/
|-- mouth_open/
|-- eyes_closed/
|-- eyebrows_raised/
`-- neutral/
```

Supported file extensions are `.jpg`, `.jpeg`, `.png`, `.bmp`, and `.webp`.
If a folder or image is missing, MemeCam logs a warning or shows a helpful
placeholder instead of crashing.

## Install and run on Windows

Use 64-bit Python 3.10, 3.11, or 3.12. MediaPipe is pinned to 0.10.21; this
release has the `mp.solutions.hands` and `mp.solutions.face_mesh` APIs this
project uses. The runtime compatibility check accepts the legacy API range
`>=0.10.14,<0.11` and reports an actionable error if the installed package
does not provide it.

Open PowerShell in the MemeCam project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

If PowerShell blocks activation, allow scripts for this terminal session and
activate again:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

The project does not require an image to start. To show a meme, add a supported
image to the matching action folder and restart MemeCam. Press **Q** or
**Escape** in the video window to quit.

### Run from Visual Studio Code

1. Open the project folder in VS Code.
2. Install the Microsoft Python extension if it is not already installed.
3. Open the Command Palette (`Ctrl+Shift+P`), choose **Python: Select
   Interpreter**, then select `.\.venv\Scripts\python.exe`.
4. Open the integrated terminal (`Ctrl+backtick`) and run:

   ```powershell
   python -m pip install -r requirements.txt
   python main.py
   ```

### Run the unit tests

With the virtual environment active:

```powershell
python -m unittest discover -s tests -v
```

The tests cover action smoothing, MediaPipe API/version checks, and local meme
loading and gesture classification. They do not need a webcam.

## Run with Docker (Linux with X11)

The container needs access to the host display and webcam. Docker's webcam
passthrough support varies by platform; this setup is intended for a Linux host
with X11. Docker Desktop on Windows or macOS generally does not expose a host
webcam to containers, and container GUI/camera forwarding is therefore not
reliable there.

From the project directory:

```bash
xhost +local:docker
docker compose run --rm \
  --device /dev/video0:/dev/video0 \
  memecam
```

If the camera is at another index or device path, pass that path instead (for
example, `/dev/video1:/dev/video1`) and set `camera_index` in `config.py` only
when the device mapping changes the camera numbering seen inside the container.
After use, revoke the temporary X11 permission:

```bash
xhost -local:docker
```

To build the image without starting it:

```bash
docker compose build
```

## What the classes do

- **`Config`** (`config.py`): keeps webcam, detector, smoothing, and meme-folder
  settings together. It checks that its numeric settings make sense.
- **`FaceDetector`** (`detectors/face_detector.py`): uses Face Mesh landmark
  distances to estimate mouth-open, eyes-closed, raised-eyebrow, or neutral.
  Eyebrow height is a visual estimate and can vary with face shape and camera
  angle.
- **`HandDetector`** (`detectors/hand_detector.py`): checks finger landmark
  positions to recognize thumbs up, peace sign, open palm, fist, pointing
  finger, and a two-hand heart gesture.
- **`ActionRecognizer`** (`core/action_recognizer.py`): gives a recognized hand
  gesture priority over a facial action and uses recent frames to reduce
  flickering labels.
- **`MemeManager`** (`core/meme_manager.py`): reads local image files once,
  selects an image for an action, and fits it into the display panel.
- **`MemeCam`** (`core/meme_cam.py`): owns the webcam loop, calls the
  detectors, draws readable labels, and shows the meme panel.

### Class and method guide

Methods with a leading underscore (such as `_load_images`) are helper methods
meant to be used inside their class.

- **`Config.__post_init__`** checks that camera dimensions, confidence values,
  and smoothing settings are valid.
- **`FaceDetector`**
  - `__init__` creates MediaPipe Face Mesh and checks its API version.
  - `detect` reads the face landmarks and returns the most noticeable facial
    action, or `None` if no face is found.
  - `_distance` measures the gap between two landmarks.
  - `_mouth_open_ratio` measures the lip opening relative to mouth width.
  - `_eyes_closed` checks whether both eye openings are small.
  - `_eye_ratio` calculates the opening of one eye relative to its width.
  - `_eyebrows_raised` estimates the brow-to-eye gap relative to face height.
  - `close` releases MediaPipe resources.
- **`HandDetector`**
  - `__init__` creates MediaPipe Hands and checks its API version.
  - `detect` finds a hand and asks the classifier to name its gesture.
  - `_is_heart_hands` checks whether the index and thumb tips of two hands meet
    in the shape of a heart.
  - `_classify_hand` also recognizes a finger heart when the thumb and index
    fingertips meet while the other fingers are curled.
  - `_is_finger_heart` compares the fingertip gap to palm size, so the pinch
    does not need to meet one fixed screen-space distance.
  - `_landmark_distance` measures the distance between two hand landmarks.
  - `_finger_extended` checks whether a fingertip continues mostly straight
    past its joint, so fingers can be recognized even when the hand is rotated.
  - `_thumb_extended` estimates whether the thumb reaches away from its base.
  - `_classify_hand` converts the landmark positions to a supported gesture.
  - `close` releases MediaPipe resources.
- **`ActionRecognizer`**
  - `__init__` creates a fixed-size history of recent actions.
  - `recognize` chooses the current candidate, gives hands priority, and
    changes the stable action only after enough matching votes.
- **`MemeManager`**
  - `__init__` prepares the image lists and loads local files.
  - `_load_images` finds supported files in action folders and warns about
    files OpenCV cannot read.
  - `get_meme` returns the first image for an action, if one is available.
  - `render_panel` draws an action title and a fitted image or a folder hint.
- **`MemeCam`**
  - `__init__` creates the detectors, action recognizer, and meme manager.
  - `_display_label` converts internal names to readable text.
  - `process_frame` mirrors one frame, detects actions, adds labels, and builds
    the combined camera-and-meme display.
  - `run` opens the camera, processes frames, and cleans up on exit.
  - `close` releases both detector models.
- **`check_mediapipe_compatibility`** checks the installed MediaPipe version
  and confirms that the legacy Hands and Face Mesh APIs are available.

### OOP concepts used

- **Classes and objects:** each class groups related data and behavior; `MemeCam`
  creates and uses detector, recognizer, and image-manager objects.
- **Encapsulation:** details such as MediaPipe model instances and recent
  smoothing history stay inside the class that owns them.
- **Composition:** `MemeCam` is built from smaller objects rather than one large
  function. This makes each part easier to test and change.
- **Configuration object:** `Config` collects settings in one validated place.

## Frame-processing flow

1. OpenCV reads a webcam frame and mirrors it for a familiar selfie view.
2. Face Mesh and Hands receive a converted RGB frame and return landmarks.
3. The detectors estimate one face action and one hand gesture; no face/hand is
   reported as not detected.
4. `ActionRecognizer` prefers a valid hand gesture and smooths recent action
   choices with a rolling vote.
5. `MemeManager` looks up a local image for the stable action and fits it beside
   the webcam frame.
6. OpenCV displays both panels and continues until Q or Escape is pressed.

Video frames are processed in memory on the local machine. The app does not
perform facial identity recognition, transmit frames, or write video to disk.

## Add a meme

Create a folder named exactly for an action (for example `memes/fist/`) and put
your image inside. You can add multiple images; the first supported image in
alphabetical filename order is displayed. Use images that you have permission
to use.

## Add a gesture

1. Add a new action name in `HAND_ACTIONS` in
   `core/action_recognizer.py`.
2. Extend `_classify_hand` in `detectors/hand_detector.py` with a rule using
   MediaPipe hand landmark indices. The official landmark numbering is
   documented in the MediaPipe Hands solution documentation.
3. Add a same-named folder under `memes/` and place your image there.
4. Add a unit test for the classification rule. Keep in mind that landmark
   y-coordinates increase downward in an image.

Add facial actions by updating `FACE_ACTIONS` and `FaceDetector.detect` in the
same way. Landmark thresholds are estimates, so test them with different
lighting, camera positions, and faces. Neither detector compares a face to a
stored identity.

## Troubleshooting

- **Webcam could not open:** check Windows camera permission settings, close
  other apps using the camera, and adjust `camera_index` in `config.py`.
- **MediaPipe compatibility error:** use the project's virtual environment and
  reinstall its pinned dependencies with `python -m pip install -r
  requirements.txt`.
- **No meme appears:** check the spelling of the action folder and use one of
  the supported file extensions. MemeCam writes a warning if an image cannot
  be read.
- **Detection flickers:** try a larger `smoothing_window` and raise
  `smoothing_votes` in `Config`; votes must not exceed the window size.
