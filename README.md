# Smart Workspace

Run the hand-tracking preview and desktop controls with `uv run smart-workspace`.

## Record a gesture session

```sh
uv run python -m smart_workspace.record_gestures --participant P01 --session S01 --distance-cm 60
```

Use the same participant ID for all sessions by one person and a different session ID
for their next recording session. Set `--distance-cm` to the approximate distance
from the camera to the hand. For a short pilot, add `--ordinary-seconds 60`.

- **Record pinch trial** starts with two seconds of open-hand footage. Pinch when
  prompted, hold briefly, then release. The recorder keeps two seconds after release.
- **Record ordinary movement** records five minutes by default. Move as you
  normally would at your desk. Use **Finish recording** for a shorter clip.
- In review, scrub the timeline to check the clip. Use **Mark pinch start** and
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
