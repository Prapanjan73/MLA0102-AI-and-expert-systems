"""Hospital delivery robot: utility-based agent with A* search (small simulation)."""
import heapq, math

# node: (x, y) position in metres
POS = {"Pharmacy": (0, 0), "J1": (10, 0), "J2": (20, 0), "Lift": (30, 0), "ICU": (40, 0),
       "J3": (10, 10), "J4": (20, 10), "J5": (30, 10)}
# (a, b): (length in metres, kind)
EDGES = {("Pharmacy", "J1"): (10, "flat"), ("J1", "J2"): (10, "flat"), ("J2", "Lift"): (10, "flat"),
         ("Lift", "ICU"): (10, "lift"), ("J1", "J3"): (10, "flat"), ("J3", "J4"): (10, "flat"),
         ("J4", "J5"): (10, "flat"), ("J2", "J4"): (10, "flat"), ("J5", "ICU"): (20, "ramp")}
WEIGHTS = {"routine": {"time": 1, "energy": 1.0}, "urgent": {"time": 2, "energy": 0.2}}
CROWD_WEIGHT = 10          # safety weight: same for routine and urgent
P_LIFT, FAIL_WAIT = 0.5, 60  # assumed values when lift state is unknown

def key(a, b):
    return (a, b) if (a, b) in EDGES else (b, a)

def edge_values(a, b, world):
    """Return (time s, energy units, crowd level) or None if the edge cannot be used."""
    e = key(a, b)
    length, kind = EDGES[e]
    if e in world["blocked"]:
        return None
    crowd = world["crowd"].get(e, 0)
    if crowd >= 3:                      # hard safety rule
        return None
    time = length * (2 if crowd == 2 else 1)   # slow down near many people
    energy = length * (1.5 if kind == "ramp" else 0.5)
    if kind == "lift":
        if world["lift"] == "down":
            return None
        time += 5 if world["lift"] == "ok" else P_LIFT * 5 + (1 - P_LIFT) * FAIL_WAIT
    return time, energy, crowd

def neighbours(n):
    for a, b in EDGES:
        if n == a: yield b
        elif n == b: yield a

def astar(start, goal, world, mode):
    """A* search. h(n) = straight-line distance x time weight (never over-estimates)."""
    w = WEIGHTS[mode]
    h = lambda n: math.dist(POS[n], POS[goal]) * w["time"]
    frontier, best, expanded = [(h(start), 0, start, [start])], {start: 0}, 0
    while frontier:
        _, g, node, path = heapq.heappop(frontier)
        if g > best[node]:
            continue
        if node == goal:
            return path, g, expanded
        expanded += 1
        for nxt in neighbours(node):
            v = edge_values(node, nxt, world)
            if v is None:
                continue
            t, en, crowd = v
            new_g = g + w["time"] * t + w["energy"] * en + CROWD_WEIGHT * crowd
            if new_g < best.get(nxt, float("inf")):
                best[nxt] = new_g
                heapq.heappush(frontier, (new_g + h(nxt), new_g, nxt, path + [nxt]))
    return None, float("inf"), expanded

def run(name, mode, world, deadline, events=None):
    """Sense -> update -> plan -> move one edge, repeated until goal or safe stop."""
    events = dict(events or {})          # {node: change seen on reaching that node}
    world = {"blocked": set(world["blocked"]), "crowd": dict(world["crowd"]), "lift": world["lift"]}
    pos, time, energy, crowd_total, replans = "Pharmacy", 0.0, 0.0, 0, 0
    route, trace, plan = [pos], [], None
    print(f"\n=== {name} (mode={mode}, deadline={deadline}s) ===")
    while pos != "ICU":
        if pos in events:
            change = events.pop(pos)
            world["blocked"] |= change.get("blocked", set())
            world["lift"] = change.get("lift", world["lift"])
            print(f"  t={time:.1f}s at {pos}: new percept {change}")
        new_plan, cost, expanded = astar(pos, "ICU", world, mode)
        if new_plan is None:
            print(f"  t={time:.1f}s: no safe route. STOP and call staff.")
            break
        if plan is None or new_plan != plan:
            if plan is not None:
                replans += 1
            print(f"  t={time:.1f}s plan: {' > '.join(new_plan)} (cost {cost:.1f}, {expanded} nodes expanded)")
        nxt = new_plan[1]
        t, en, crowd = edge_values(pos, nxt, world)
        time += t; energy += en; crowd_total += crowd
        pos, plan = nxt, new_plan[1:]
        route.append(pos)
    ok = pos == "ICU" and time <= deadline
    print(f"  result: reached={pos == 'ICU'} time={time:.1f}s on_time={ok} energy={energy:.1f} "
          f"crowd_exposure={crowd_total} replans={replans}")

BASE = {"blocked": set(), "crowd": {("J1", "J2"): 1}, "lift": "ok"}

if __name__ == "__main__":
    run("Case 1: normal operation", "routine", BASE, 90)
    run("Case 2: unexpected obstacle", "routine", BASE, 90, {"J1": {"blocked": {("J1", "J2")}}})
    unsure = {"blocked": set(), "crowd": {("J1", "J2"): 1}, "lift": "unknown"}
    run("Case 3a: lift unknown, routine delivery", "routine", unsure, 65)
    run("Case 3b: lift unknown, urgent delivery", "urgent", unsure, 65)
    run("Case 4: no safe route", "urgent",
        {"blocked": {("J5", "ICU")}, "crowd": {}, "lift": "down"}, 65)
