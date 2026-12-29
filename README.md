# copter-patrol

A copter that patrols a route, comes home when something is wrong, and lands on an ArUco marker.
The onboard code is Python on ROS 2 Jazzy and talks to PX4 1.18 through MAVROS. It flies in the
Gazebo simulator, in seven scenarios. In six of them something goes wrong.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/low-battery-dark.png">
  <img alt="Map, altitude and landing of one flight: the battery runs low behind the building, the copter goes back around the building and lands 6 cm from the centre of the marker" src="docs/low-battery.png">
</picture>

*The battery runs low behind the building. The straight way home is blocked, so the copter takes
the shortest one inside the fence. `flight_report` draws this from the recording of a flight.*

## Run it

Docker with Compose, an x86-64 machine and 4 free CPU cores. No GPU and no display needed.

```sh
make build    # PX4 is compiled from source, so the first time takes a while
make fly      # one patrol; its recording, report and picture are in out/last/
make test     # all tests, in the image that flies
make sitl     # the seven scenarios below
```

While it flies, from another terminal:

```sh
# what it is doing
docker compose exec patrol /entrypoint.sh ros2 topic echo /patrol/phase
# come home now
docker compose exec patrol /entrypoint.sh \
    ros2 service call /patrol/return std_srvs/srv/Trigger
```

## When something goes wrong

Each row is a flight in a simulator of its own (`sitl/run.py`). The recording also holds the true
positions from Gazebo, which nothing on board can see. The flight is judged by those: where it went,
how high, how fast it touched down and where.

| What happens | What the copter has to do | What it did |
|---|---|---|
| Nothing, two laps | Visit every waypoint, land on the marker | 10 of 10 waypoints, landed 5 cm from the centre |
| Wind of 8 m/s | The same | 5 of 5 waypoints, landed 3 cm from the centre |
| The pad is carried 1.5 m away | Land on it in its new place | Landed 4 cm from the centre |
| The pad is gone | Look for it for 10 s, then land where it took off | Landed 6 cm from there |
| The battery falls to 35% behind the building | Go home at once, around the building | Turned back on leg 3, landed 6 cm from the centre |
| A pilot switches to Hold | Let go, and never take the copter back | Stood down; the copter stayed in the pilot's mode |
| The onboard program is killed | PX4 comes home alone, above the building | Crossed it 3.9 m above the roof, landed 5 cm from home |

One flight each, so the last centimetres are luck: in twelve more flights, five of them in the wind, it came down 2 to 15 cm from the centre.

## How it is put together

```mermaid
flowchart TB
  subgraph sim ["sim (stands in for the real world)"]
    gazebo[Gazebo] <--> px4[PX4]
  end
  subgraph board [on board]
    detector[pad_detector]
    mavros[MAVROS]
    patrol[patrol]
  end
  px4 <-- MAVLink --> mavros
  gazebo -- camera --> detector
  mavros -- "where the copter was, tf" --> detector
  detector -- "where the pad is" --> patrol
  mavros -- "position, mode, battery" --> patrol
  patrol -- "setpoints, mode, arming" --> mavros
```

Gazebo and PX4 share a container, every other box has its own, and one more records the flight:
see `compose.yaml`. The code is in `onboard/copter_patrol/copter_patrol/`:

| File | What is in it |
|---|---|
| `mission.py` | Every decision, as a state machine. **Start reading here** |
| `motion.py` | Setpoints that speed up, cruise and brake |
| `area.py`, `route.py` | The fence, the shortest way home, the route file and its checks |
| `marker.py`, `pad.py` | Marker in a picture to a position; many sightings to one worth flying to |
| `patrol_node.py`, `pad_detector_node.py` | ROS: they only translate for the files above |
| `report.py` | A recording to numbers and the picture above |

## Decisions

**The logic does not know about ROS.** `Mission.step(time, vehicle, pad)` returns what to send.
So a whole flight with any fault in it is a unit test that takes milliseconds. Sixty more flights have
random trouble at random moments. The simulator is left for what only it can show.

**No timer.** The mission makes one step for each position from PX4. If positions stop, setpoints
stop too, PX4 notices within a second and comes home. A timer would keep sending setpoints computed
from a position that is no longer true.

**Two layers of safety.** The program goes home early and carefully: around the building, with a
third of the battery left. PX4 has its own, simpler rules (`PX4_PARAM_*` in `compose.yaml`) that work
when the program or the whole computer is dead: climb above everything, fly straight home, land. The
program leaves the way home to them as well if the copter gets no closer, say in too strong a wind.

**Hands off for good.** When PX4 leaves offboard mode, a pilot or a failsafe has the copter. The
program never asks for it back, not even if the switch returns. The same on the ground: it asks for
offboard mode once, and if somebody switches back, that is an answer. Restarted in the air, it does
not take over either: an armed copter it has not started itself is not its own.

**It asks only right after PX4 has reported.** PX4 says which mode it is in once a second, and obeys the
last request, whoever has taken over since. A request made on an old report could take the copter back
from a pilot the program does not know about yet. So every request waits for the next report. What is
left is the time the two messages are on their way, instead of a whole second.

**The landing is a funnel.** The copter goes lower only while it is over the marker, and the allowed
error shrinks with the height. The pad's position is the median of the last second, so single bad
frames change nothing. The height comes from the camera, not from PX4's altitude, which drifts.
Marker lost: stop, climb back, look again, three times at most. The last 1.2 m are PX4's: closer than
that the marker may no longer fit the picture.

**Without the marker it lands only where it took off.** No other ground is known to be free. And not
every marker is the pad: one that is more than 5 m from home, that seems to lie metres below the ground
(as a smaller print of it does), or that has a corner of the fence in the way is left alone, and the
log says why. Two at once: neither is trusted.

![The camera's view during the landing: the marker is outlined in green](docs/marker.jpg)

## Frames and altitudes

- MAVROS speaks ENU (x east, y north, z up), PX4 speaks NED. MAVROS converts, so everything here is
  ENU. `FRAME_LOCAL_NED` in a setpoint is only the name MAVLink gives to the local frame.
- PX4's local frame starts where PX4 was switched on. Routes are in metres from **home**, the point of
  takeoff, and `mission.py` adds the difference.
- All altitudes are above home: not above sea level, and not above the ground under the copter,
  which PX4 cannot know without a rangefinder.
- The camera sees the pad relative to itself. To put it on the map, `pad_detector` asks tf where the
  copter was and how it leaned **when the picture was taken**. At 6 m, 5° of lean is half a metre.

## Mistakes found on the way

- **The first flight landed without the marker, with the marker in full view.** The setting that
  picks the clock was on MAVROS's main node, but MAVROS runs every plugin as a node of its own, and
  ROS ignores parameters nobody has declared. Positions were stamped by one clock and pictures by
  another, so no sighting could be put on the map. Now the setting is on the plugin, a test keeps it
  there, and the detector warns when sightings pile up.
- **PX4 was 20 cm ahead of itself on average, up to 40 cm.** It subtracts 110 ms of GPS delay, and the
  simulated GPS has none. With `SENS_GPS0_DELAY` at 0 the average error is 7 cm.
- **The same marker code was off by 17 cm on one OpenCV and by 1 cm on another.** Ubuntu 24.04 ships
  4.6, whose corner search with the default window snaps to the wrong edges of a small marker. Tests
  against the newest OpenCV passed; the same tests in the image that flies did not.
- **Restarted in the air, the program could have taken the sky for its home.** Until MAVROS has heard
  from PX4 it publishes "not connected, not armed", which looks exactly like a copter waiting on the
  ground. Now nothing counts without the connection.
- **A flight ended in the air because the unit tests in another terminal were done.** Docker Compose
  labels the images it builds, so a container started from one with plain `docker run` counts as a part
  of the flight, and the flight ends as soon as one of its parts does. Now those containers have a label
  of their own.
- **Five flights of twelve needed a second try at the landing, and every check was green.** The copter
  came down to 0.8 m and had to wait there for PX4's next report before it could ask PX4 to land. By
  then the marker had left the picture: the camera sits 12 cm ahead of the copter's centre. The
  scenarios looked only at where it had landed. Now the wait does not need the marker, it begins higher
  up, and a second try fails the scenario.

## On a real copter

It has not flown on one yet. What would change:

- No `sim` service. The onboard services use the computer's own network (`network_mode: host`).
- `FCU_URL` is the autopilot's serial port, and `CLOCK=computer`.
- A camera driver publishes `/camera/image_raw` and a calibrated `/camera/camera_info`. How the camera
  is mounted is set in `config/patrol.yaml`.
- PX4 gets the parameters from `compose.yaml`, except the ones marked as only for the simulator.

## What it cannot do

- It does not see obstacles. All it knows about the building is the fence around it.
- The battery limit is the same everywhere: 35%, however far home is.
- The only wind it has flown in is a steady one of 8 m/s. In unit tests it is also shaken by gusts.
- It believes PX4 about where the copter is. If that estimate jumps, it does not notice.
- A marker seen less than four times a second, or half a second late, does not count as seen.
- PX4 has a precision landing of its own (`AUTO.PRECLAND`), which takes the pad's position from a
  companion computer. That would be the first thing to try on a product. Here the descent is in
  Python, so that the rules for giving up can be read and tested in one place.
