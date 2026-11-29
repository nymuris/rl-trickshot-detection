# Dataset schema (version 2)

`rl_mechanics_v2.parquet` has one row per ball touch — one player's contact with the ball —
from ranked-doubles replays on [ballchasing.com](https://ballchasing.com), with a yes/no
label for two mechanics. Build it with `rlm fetch`, `rlm touches`, `rlm export`. Its metadata
stores the dataset version, build date, subtr-actor version and this schema; raise the version
when a column or a label definition changes.

## Conventions

- **Units.** Unreal units for distances (ball radius 92 uu, ceiling 2044 uu), uu/s for speeds,
  seconds for time.
- **Clock.** `time` is the replay clock, not the viewer's: it starts 3.5–19 s in, median 5.5 s
  here. `rlm detect` converts.
- **Car frame.** `ball_forward`, `ball_left` and `ball_up` put the ball along the car's own
  axes, so `ball_up < 0` always means below the car's floor, however it is turned.
- **Windows.** `_m10`, `_m05`, `_p05` and `_p10` are the same value 1 s or 0.5 s before/after
  the contact, one row per 1/30 s; NaN outside the replay.
- **Missing cars.** Between a goal and the next kickoff a car is NaN (position, speed, rotation).
- **Players.** `player` is a salted hash — no names or platform IDs, stable across replays, but
  not anonymous: each replay's ballchasing page lists its players.

Numeric columns are floats except `team` and `frame` (ints) and `jump`, `ceiling_shot`,
`flip_reset` (bools); text columns are strings.

## Columns

**Replay.** `replay_id` is the ballchasing ID (`ballchasing.com/replay/<replay_id>`),
`replay_date` the match date (ISO 8601), `map` the arena code (e.g. `cs_day_p`), and
`min_rank`/`max_rank` the lowest and highest rank in the match — empty after about May 2026,
when ballchasing stopped recording ranks.

**The touch.** `event_id` is `<replay_id>:touch:<frame>:<n>`, unique here. `player` is the
salted hash (`unknown-<slot>` if there is no account ID), `team` is 0 for blue and 1 for
orange, `time` is the contact on the replay clock (about one frame before the parser logs the
touch), and `frame` is the raw replay frame.

**Car and ball**

| Column | Meaning |
|---|---|
| `car_x`, `car_y`, `car_z` | car centre, uu (`car_z` is about 17 on the ground) |
| `car_speed` | uu/s |
| `car_vz` | vertical speed, uu/s, positive up |
| `car_up_z` | how upright: 1 roof up, −1 upside down, 0 on its side or nose up |
| `boost` | 0 to 100 |
| `jump` | a jump or dodge is active |
| `ball_z` | ball centre height, uu |
| `ball_speed` | uu/s |
| `ball_distance` | car centre to ball centre, uu |
| `ball_forward`, `ball_left`, `ball_up` | ball in the car's frame, uu |
| `air_time` | seconds since the car was last below 40 uu; walls and ceiling count as air |
| `ceiling_time` | seconds since it last rode the ceiling wheels-up; NaN if never this replay |
| `since_last_touch` | seconds since this player's previous touch; NaN for the first |

**Window.** The same values also appear with a window suffix: `car_z_<w>`, `car_vz_<w>`,
`car_up_z_<w>`, `car_speed_<w>`, `ball_distance_<w>`, `ball_up_<w>` and `jump_<w>`, where
`<w>` is `m10`, `m05`, `p05` or `p10`; `jump_<w>` is 1 while a jump or dodge is active, 0
otherwise.

**Parser tags.** The parser's own description of the touch; several values join with `|`, and
a tag is empty when it gave none. `action` (boom, clear, pass, save, shot), `contested`
(contested), `dodge_state` (dodge, no_dodge), `height_band` (ground, low_air, high_air), `kind`
(control, medium_hit, hard_hit), `possession` (advance, control), `reception` (first_touch,
continuation), `surface` (air, ground, wall).

## Labels

Both labels come from our rules (`src/rl_mechanics/label.py`), not from a human per row. Hand
reviews: the ceiling rule finds 54 of the 56 real detector shots, and all 11 shots only it
found were real; the flip-reset rule was right on 8 of 9, the detector on 7 of 10. Few "no"
verdicts were reviewed, so borderline errors are loosely known.

| Column | Meaning |
|---|---|
| `ceiling_shot` | the car rode the ceiling wheels-up for at least 0.1 s, then hit the ball after leaving it and before landing. Every touch on the way down counts; a brief touch of the ceiling without a ride does not. Changed in version 2: version 1 counted only the first touch after leaving |
| `flip_reset` | in the air, with the ball's centre more than 80 uu below the car and inside the wheel footprint (Octane hitbox plus 30 uu); touches less than 0.5 s after the same player's previous wheel touch belong to the same reset and are false |

Both labels are computed from columns above, so a model fed everything partly learns the
rules back: `ball_up`, `ball_forward` and `ball_left` reproduce `flip_reset` on 99.4% of
touches, and a ceiling shot is nearly "`ceiling_time` shorter than `air_time`". Leave the
rule's inputs out to test anything beyond the rules — `rlm train` drops the ball offsets and
`ceiling_time` but keeps `air_time`.
