# Smart Workspace

Run the gesture dashboard with `uv run smart-workspace`. It opens with desktop
control off so you can check hand tracking, pinch detection, and the gesture list.
Click **Start live** or press `c` while the dashboard has focus to enable
desktop control. Move your open hand anywhere in view to steer relative to your
palm size, and pinch to click or drag. Open your fingers to drop. Click
**Stop live** or press `c` again to stop, and press `q` or close the window to
quit.

Available gestures: **Pinch** (quick pinch to click, or pinch and pull anywhere
on an app window to drag it; drop at the left, right, or top screen edge to snap),
**Two-finger swipe** (scroll content), **Open palm swipe** (fast horizontal flick
to switch macOS desktops), and **Closed fist** (open hand then hold fist for 0.5 s
to minimize).

## Record a gesture session

```sh
uv run python -m smart_workspace.record_gestures --participant P01 --session S05 --distance-cm 60
```

Use the same participant ID for all sessions by one person and a different session ID
for their next recording session (vary `--distance-cm`, such as `60` and `120`, to test
distance invariance). For a short pilot, add `--ordinary-seconds 60`.

- **Record pinch / two-finger / open palm / closed fist** starts with two seconds of
  context footage, prompts you to perform and hold the pose briefly, then keeps two
  seconds after release.
- **Record ordinary** records five minutes by default. Move as you normally would at
  your desk. Use **Finish recording** for a shorter clip.
- In review, scrub the timeline to check the clip. Use **Mark start** and
  **Mark release** to correct the suggestions, or **Discard clip** to try again.
  **Save clip** adds the recording to the dataset.

Each saved clip has a directory under `recordings/`. The recorder stores the
unannotated mirrored webcam video in `video.avi`, participant and session
information in `metadata.json`, and one row per video frame in `landmarks.jsonl`.
Use the row's timestamp for elapsed time and its zero-based frame number to locate
it in the video. The video file plays at a constant frame rate.

`labels.json` contains frame ranges and records whether the boundary suggestions
were accepted or edited. Each range includes its start and excludes its end. For
pinch clips, the release frame is the first frame after the pinch interval.
The landmark rows flag missing, multiple, or unusable hand detections so those
frames can be excluded when training gesture recognition.

## Train the pinch model

Run this from the project directory on your Mac:

```sh
PYTHONPATH=src uv run --no-project --python 3.12 --with-requirements requirements-training.txt \
  python -m smart_workspace.train_pinch --test-session S01
```

The trainer uses thumb-to-finger gaps and finger extension distances in units of
palm width. It learns two frame labels, `pinch` and `no_command`. The held-out
session is used for replay only. Review its pinch and release marks by eye
before interpreting agreement with the threshold baseline.

The run saves `pinch_model.pkl` and `evaluation.json` in `models/pinch/`. The report
compares missed grabs, drops more than 250 ms early or late, and accidental grabs
per minute of ordinary footage. A grab counts if it starts within the labeled
pinch or up to 250 ms before it. The replay starts each clip with the pointer
released and cancels held drags when tracking is lost. For another run, pass a
new directory such as `--output-dir models/pinch-v2`.

### Train in Colab

If you prefer Colab, create a zip from the project root using only the source and
the recording sidecars used for training:

```sh
zip pinch-training.zip requirements-training.txt src/smart_workspace/*.py \
  recordings/*/metadata.json recordings/*/labels.json recordings/*/landmarks.jsonl
```

Upload the zip to a Colab CPU runtime and run these cells:

```python
!unzip pinch-training.zip
%pip install -r requirements-training.txt
!PYTHONPATH=src python -m smart_workspace.train_pinch --test-session S01
```

Download the two files from `models/pinch/` when the run finishes. Use the same
scikit-learn version when loading the saved model.

## Train the multi-class gesture model

Once you have recorded clips for any combination of gestures (`pinch`, `two_finger`,
`open_palm`, `closed_fist`, and `ordinary`), train a unified multi-class Random Forest
using the 17-feature rotation- and distance-invariant pose vector:

```sh
PYTHONPATH=src uv run --no-project --python 3.12 --with-requirements requirements-training.txt \
  python -m smart_workspace.train_gestures --test-session S01 --output-dir models/gestures
```

Generate a visual Rule vs. Random Forest comparison dashboard:

```sh
uv run --with-requirements requirements-training.txt python -m smart_workspace.compare_models \
  --gesture-model models/gestures/gesture_model.pkl --output-dir reports/multiclass
```

## Use the trained model live

```sh
# Unified multi-class gesture forest (falls back to pose rules for any untrained classes)
uv run --with-requirements requirements-training.txt smart-workspace \
  --gesture-model models/gestures/gesture_model.pkl

# Or use the legacy binary pinch forest
uv run --with-requirements requirements-training.txt smart-workspace \
  --pinch-model models/pinch/pinch_model.pkl
```

The dashboard shows the forest's live pinch probability and the thresholds from
the loaded model. It also shows held-out grab, drop, and accidental-grab results
when `evaluation.json` is next to the model. The distance-rule mode shows the
finger gap relative to palm width. Show an open hand again after tracking loss
to resume grabbing.
