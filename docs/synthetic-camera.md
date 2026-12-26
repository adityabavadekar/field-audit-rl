# Synthetic camera perception for FieldAudit

Implementation brief for a proposed camera tool. The robot takes a single photograph and receives a short scene description with optional OCR. Generate these from visible simulator state without external model inference. Document the backend as synthetic in the benchmark and tool description.

## Capture contract

Allow the agent to look around without an asset ID. Use the existing robot camera mount. Define yaw relative to the robot heading, positive left, and pitch relative to horizontal, positive up. Zoom narrows the field of view. Derive default framing from the mounted camera. Reject unsupported angles and zoom levels before firing the shutter.

```json
{
  "tool": "capture_snapshot",
  "yaw_deg": 45,
  "pitch_deg": -20,
  "zoom": 2,
  "spotlight": false
}
```

Example response for a Tier 2 episode with four shots available before capture.

```json
{
  "ok": true,
  "snapshot_id": "CAM-014",
  "description": "Two pipes run along the left wall. An irregular patch on the concrete below the lower joint reflects the overhead lights. A red handwheel is partly cut off at the right edge. A yellow tag hangs behind it. A crate blocks the bottom of the frame.",
  "detected_text": [
    {"text": "MV-4?2", "location": "right edge", "confidence": 0.72},
    {"text": "INSPECTED 12/2?", "location": "center", "confidence": 0.54}
  ],
  "image_quality": "Slight motion blur and glare on the pipe.",
  "battery_cost": 3.8,
  "snapshots_remaining": 3
}
```

## Battery and time are part of the decision

Reuse the existing inspect_visual accounting in fieldaudit/sim/controller.py. Route both interfaces through one capture path so neither can bypass the cost, quota or visibility rules.

| Per exposure | Standard | Spotlight |
|---|---:|---:|
| Capture charge in battery units | 3.8 | 4.8 |
| Simulated exposure cycle | ~0.5 s | ~0.5 s |
| Action steps | 1 | 1 |
| Snapshot credits | 1 | 1 |

- Share the episode quota across tools. Current defaults are six shots in Tiers 1 and 2, four in Tier 3. Four spotlight shots cost 19.2 of Tier 3's 74 battery units, about 26% before ordinary simulation drain.
- Show cost and remaining quota before the agent commits. Report remaining battery through the normal observation. OCR is part of the same exposure.
- Check quota and mode-specific battery cost before capture. The existing fixed 4.0 check can admit a 4.8-unit shot. Reject insufficient funds without consuming a snapshot or capture charge. Keep normal action-step accounting.
- Once the shutter fires, charge exactly once even for darkness, glare, an empty frame, unreadable text, a blocked view or a duplicate. No automatic free retries. A poor photograph is a successful capture with limited evidence.
- Advance physics during capture. Account separately for ordinary simulation drain. Avoid duplicate charges for optional PNG rendering or caption generation.

## How to construct the photograph

1. Freeze one exposure state including camera pose, moving objects, equipment positions and illumination. Use the same instant and projection for the caption, evidence and optional PNG.
2. Project scene geometry into the frame. Test multiple points on large objects and labels for occlusion using depth or raycasts. Clip at frame edges. Include walls, racks, doors, crates and moving people as occluders. Never describe a hidden object merely because it shares the room.
3. Build a visibility-filtered scene containing only observable attributes. Include projected location, apparent size, visible surface, lighting, motion and visible text fragments. Keep private asset associations in the verifier. Exclude fault classes, permit validity, task family, intervention targets and hidden IDs from the caption generator.
4. Model viewing conditions. Distance, angle, resolution, glare, motion and shadows affect detail. Spotlight can help in darkness or wash out a reflective plate. Zoom trades coverage for detail and cannot reveal an occluded surface.
5. Generate a concise natural caption with seeded phrasing. Mention foreground, background, relative positions and uncertainty when useful. Include ordinary equipment and persistent clutter. Select details by visual prominence, never by diagnostic importance.

## OCR and realism

Use only surfaces represented in the scene, such as nameplates, maintenance stickers, temporary notices, calibration dates and gauges. Anchor synthetic labels and wear to stable physical locations. Keep them consistent with equipment history. A document in the archive is not automatically visible on a wall.

Return an empty detected_text array when nothing is legible. Permit partial reads, missing characters and plausible confusions such as 0/O or 8/B. Base confidence on projected character size, viewing angle and image quality. Never return the clean ID alongside garbled OCR. Repeated identical views should have correlated errors so retries cannot reconstruct an invisible label.

| View | Example caption |
|---|---|
| Distant | A row of cabinets fills the far wall. The white labels are too small to read. |
| Close | Small droplets cling to the underside of the joint. The insulation below appears darker. |
| Unlit | A faint outline and two bright reflections are visible. The floor is lost in shadow. |
| After operating a valve | The handle is horizontal. A reflective patch remains on the floor below it. |

Describe what a single frame supports. A wet patch cannot identify the liquid or establish an active leak. A still image cannot prove a display is frozen or an intervention succeeded. Leave comparisons across captures to the agent. Include healthy fixtures, old stains, dust and incidental wear where physically present.

## Evidence and integration

- Mint one episode-scoped evidence ID per exposure. Store capture step, simulation time, pose, framing, visibility and supported observations privately. Make snapshot_id usable directly in evidence_refs through the existing proof ledger.
- Validate cited evidence against visible features on the correct asset at capture time. A valid photo ID alone proves no diagnosis. A dark or obstructed shot cannot verify a hidden feature. Require a later observation for post-intervention claims.
- Award no points for taking photos, reading text or repeating a view. Credit verified progress once per objective. Preserve tasks that can be solved without a camera.
- Update tool schemas, prompts, breadcrumbs and baseline consumers together. Remove object lists, pristine labels, hidden coordinates and diagnostic flags from agent-facing results, including legacy inspect_visual. Keep private verifier data separate.
- Use a dedicated deterministic perception random stream. Caption generation must not perturb physics, fault schedules or other sensors.

## Acceptance tests

- Turn away, close a door or move a crate across a tag. Verify both the caption and OCR lose the hidden detail. A partial obstruction hides only the covered portion.
- Approach the same sign, change zoom and illuminate it. Verify that readability responds to the view and the underlying inscription stays fixed.
- Compare worlds with identical visible scenes and different hidden authorizations. The same exposure must produce the same description and OCR.
- Check standard, spotlight, low-battery, exhausted-quota, duplicate and blank exposures. Verify charge, quota, elapsed time and evidence independently, including calls alternating between both tool names.
- Replay a fixed seed and action sequence with optional rendering enabled and disabled. Verify identical text, evidence and rewards.
- Run existing mission baselines after migration. Confirm the agent can obtain required visual proof within the battery and snapshot budgets without privileged target IDs.
