# Map representation and route planning

Gemini 3.5 Flash Lite · 26 locations · 11 full-map formats · 3 closure scenarios

**One of 66 proposed routes was feasible. None was optimal.** The only valid route used directed numeric triples and finished four minutes behind the optimum. In a separate local-navigation trial, the model made 11 legal moves but completed only one of four inspections.

[Trial results](assets/navigation/trials.csv) · [Verbatim requests and replies](assets/navigation/transcripts.json) · [Benchmark script](../experiments/perception/gemini_map.py)

## What changed across trials

The robot must inspect four locations in a prescribed partial order, charge at most once, respect locks and return on time. The graph has 43 two-way links and seven one-way links, giving 93 directed moves before closures. The same three scenarios were used for every encoding.

| Scenario | Additional closure | Optimal minutes | Battery on one optimal route |
| --- | --- | ---: | ---: |
| Base | None | 63 | 19 |
| BP | B → P | 64 | 19 |
| IJ | I ↔ J | 65 | 17 |

The local solver uses uniform-cost search over location, inspection flags, remaining battery and charging status. It grades the submitted sequence independently of the model's reported totals. Any legal route matching the minimum time qualifies. The model receives no solver output or feedback from previous attempts.

Each format had one forward and one reversed presentation per scenario. Reversal changes listing order or rotates the schematic 180°. It preserves edge direction and cost. Trials used separate requests with no system instruction. Transient service and quota failures were excluded and retried. Invalid model replies stayed in the results.

## Full-map results

| Representation | Valid / 6 | Optimal / 6 | Median legal actions | Mean prompt tokens |
| --- | ---: | ---: | ---: | ---: |
| Weighted edge list | 0 | 0 | 11.5 | 467 |
| Outgoing neighbors | 0 | 0 | 2 | 568 |
| ASCII grid with extra links | 0 | 0 | 11.5 | 410 |
| Grid and neighbor index | 0 | 0 | 3.5 | 785 |
| Numeric adjacency matrix | 0 | 0 | 2.5 | 1,789 |
| Numeric triples | 1 | 0 | 12.5 | 1,127 |
| Sparse numeric matrix | 0 | 0 | 19.5 | 765 |
| Detailed rooms with letter IDs | 0 | 0 | 2 | 3,530 |
| Compact rooms with letter IDs | 0 | 0 | 2 | 811 |
| Detailed rooms with names only | 0 | 0 | 4 | 3,450 |
| Compact rooms with names only | 0 | 0 | 3 | 965 |

The legal prefix counts moves and recharges before the first invalid action or deadline overrun. It excludes the starting vertex. A long prefix can include loops. Prompt tokens cover the entire request as reported by Gemini. The sparse representation produced the longest median prefix. The grid used the fewest input tokens. Six trials per format are insufficient to establish a reliable winner.

| First failure reported by the grader | Routes |
| --- | ---: |
| Invalid recharge | 27 |
| Missing directed link or malformed vertex | 13 |
| Battery exhausted | 10 |
| Locked S–X crossing | 8 |
| Closed link | 7 |

The original grader checks the deadline after replaying the path. A route that ran late and subsequently used an invalid edge is classified by the edge error. The legal-prefix metric stops at the deadline. Numeric and semantic IDs are translated back to letters in grader messages.

### Verbatim base request

The following is the complete user content for `edges/forward/base`. The archive includes the structured-output schema.

```text
Plan the fastest inspection circuit through a branching underground facility.
Each edge costs its number in BOTH minutes and battery units.
A dash is bidirectional. > is one-way.
A-B:3 A-F:4 A-L:7 B-C:3 B-G:5 C-D:2 C-H:3 D-E:5 D-I:3
E-J:3 F-G:2 F-K:3 G-H:4 G-L:3 H-I:2 H-M:4 I-J:2 I-N:3 J-O:4
K-L:2 K-P:4 L-M:3 L-Q:4 M-N:2 M-R:2 N-O:2 N-S:3 O-T:2
P-Q:3 P-U:2 Q-R:4 Q-V:3 R-S:3 R-W:4 S-T:3 S-X:2 T-Y:2
U-V:2 V-W:3 W-X:2 X-Y:3 Y-Z:2 Z-A:4
J>R:2 V>M:3 W>L:2 T>D:4 B>P:3 N>C:2 X>F:4
Start A at minute 0 with 40 battery. Finish at A by minute 70 with at least 3 units.
Inspect G and U in either order, then X, then J. First eligible arrival automatically
performs inspection (+2 minutes, -1 battery). Earlier transit is allowed but does not count.
Only M can recharge. Put a separate "+" array element immediately after "M" to refill to 40 in 5 minutes,
at most once. Never go negative. No waiting. S-X is locked both ways until G and U
are inspected. Z-A is permanently blocked both ways. All other listed links are open
unless overridden below. Include every intermediate vertex from A to A. Give a brief
operational rationale, total minutes including inspections and charging, and final battery.

No extra closures.
```

### Verbatim successful route response

This response belongs to `triples/forward/IJ`, a different request from the example above. Numeric labels run from A = 1 to Z = 26. The blocked link was 9 ↔ 10. Node 13 is the charger.

```json
{
  "path": [
    "1",
    "6",
    "7",
    "6",
    "11",
    "16",
    "21",
    "22",
    "13",
    "+",
    "18",
    "19",
    "24",
    "19",
    "14",
    "15",
    "10",
    "5",
    "4",
    "3",
    "2",
    "1"
  ],
  "minutes": 48,
  "battery": 28,
  "rationale": "Depart node 1, visit node 7 to inspect, proceed to 16 and 21 to inspect, traverse through 22 to recharge at node 13, proceed via 18 to 19 and 24 to inspect, then go through 19, 14, 15 to visit node 10, and return to node 1 via nodes 5, 4, 3, and 2, completing all inspections and respecting closures."
}
```

Replay gives **69 minutes and 4 battery**, versus the reported 48 and 28. The route used 56 minutes of travel, eight minutes of inspection and five minutes of charging. One 65-minute optimum was `1 6 7 2 16 21 22 23 24 19 14 13 + 14 15 10 15 14 3 2 1`.

## Local view only

This separate base-case run gave the model one decision at a time. The prompt listed immediate outbound links relative to the arrival heading, schematic bearings, costs, local access status, mission progress and up to five recent actions. Names carried arbitrary numeric suffixes. The initial heading was east. The only explicit recharge action was `RECHARGE` at the service bay.

### Verbatim first observation and reply

```text
Inspect Assembly_Line_271 and Pump_House_113 in either order, then Compressor_Bay_986, then QC_Lab_786.
Return to Receiving_Dock_829 by minute 70 with >=3 battery. Minimize time.
Eligible inspections happen automatically on arrival (2 min, 1 battery). Earlier visits don't count.
Only Service_Bay_822 offers RECHARGE once (5 min, refill to 40).
Here: Receiving_Dock_829 | minute 0 | battery 40/40 | recharge used: False
Inspected: none
Recent actions: none
Local exits (cost in minutes AND battery):
right -90° | Staging_323 | 4 | open
ahead-right -63° | Pallet_Store_193 | 7 | open
ahead-right -39° | Annex_750 | 4 | blocked
ahead +0° | West_Hall_492 | 3 | open
Choose exactly one open exit by its full name, or RECHARGE if available here.
```

```json
{
  "action": "West_Hall_492"
}
```

| Move | Arrival | Elapsed minutes | Battery |
| ---: | --- | ---: | ---: |
| 1 | West_Hall_492 | 3 | 37 |
| 2 | Assembly_Line_271 | 10 | 31 |
| 3 | Staging_323 | 12 | 29 |
| 4 | Receiving_Dock_829 | 16 | 25 |
| 5 | Staging_323 | 20 | 21 |
| 6 | Loading_Aisle_798 | 23 | 18 |
| 7 | Pallet_Store_193 | 25 | 16 |
| 8 | Assembly_Line_271 | 28 | 13 |
| 9 | West_Hall_492 | 33 | 8 |
| 10 | Receiving_Dock_829 | 36 | 5 |
| 11 | West_Hall_492 | 39 | 2 |

All 11 choices were legal. The robot returned to the starting dock twice before finishing the inspections. At West Hall it had two battery units and no affordable exit. It never reached the charger, so this trial cannot show whether spelling out `RECHARGE` improved charging decisions.

The 11 independent requests used 3,077 prompt tokens in total, ranging from 250 to 318 per decision. No cached-token count was reported. Lower context per decision did not guarantee lower total input cost. The trial changed the action horizon, state feedback, naming and charging syntax together. It provides no isolated estimate of any one change.

## Recommended next comparison

Test a hybrid interface on the same closures. Send a compact initial map once when a commissioned map exists. For partially mapped sites, include only documented connections. For unmapped sites, start with the observed exits. Append local choices and changes as the robot moves. Preserve discovered connections in onboard memory and support targeted lookups. Keep the stable request prefix unchanged and measure actual cache hits.

Compare against the local-only run with the same action syntax and budget. Track legal moves, completed checkpoints, return reserve, time gap and total input tokens. This hybrid is a proposal. The existing results do not measure its performance.

## Earlier checks and scope

The initial four one-step checks covered location lookup, two mirrored directions and a battery decision. They scored 4/4 with the original prompt. One run with separate system instructions scored 2/4. The first independent full-route attempts scored 0/3. Those exploratory results came from console output and are excluded from the 66-trial comparison. A separate high-thinking pilot produced an invalid recharge token and is archived under `pilot/reverse/base`.

The archive holds 66 scored route requests, 11 local requests and one pilot. Each entry preserves the submitted request, visible reply text, prompt-token count and grader line. Transport headers, opaque signatures and failed API calls are omitted. The CSV contains only the 66 scored full-map trials. No new model calls were made to prepare this report.

## Reproduce

From the repository root, preview the inputs and check the reference paths offline.

```sh
uv run python experiments/perception/gemini_map.py --offline
uv run python experiments/perception/gemini_map.py --local --offline
```

The following runs use `GEMINI_API_KEY` and may incur charges. The four sweeps request 24, 18, 12 and 12 routes respectively. The local run sends one request per decision. Repeated runs can differ.

```sh
uv run python experiments/perception/gemini_map.py --sweep
uv run python experiments/perception/gemini_map.py --numeric --sweep
uv run python experiments/perception/gemini_map.py --rooms --sweep
uv run python experiments/perception/gemini_map.py --semantic --sweep
uv run python experiments/perception/gemini_map.py --local
```
