import csv, collections, json, sys
p = r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\scripts\demo\bridge_eval_1000\maze_10k_1000_bridge.csv"
rows = list(csv.DictReader(open(p, newline="")))
print("rows", len(rows))
def b(v): return str(v).strip().lower() in ("true","1")
def i(v):
    try: return int(float(v))
    except: return 0
agg = collections.defaultdict(lambda: collections.Counter())
for r in rows:
    st = r["pair_status"] or "?"
    a = agg[st]
    a["n"] += 1
    if not b(r["start_covered"]): a["start_miss"] += 1
    if not b(r["goal_covered"]): a["goal_miss"] += 1
    if not b(r["start_to_goal_connected"]): a["disconnected"] += 1
    if not b(r["ok"]): a["not_ok"] += 1
    if r["endpoint_failures"].strip() not in ("[]",""): a["endpoint_fail"] += 1
    if i(r["gap_count_after"]) > 0: a["gaps_after"] += 1
for st, a in sorted(agg.items(), key=lambda kv: -kv[1]["n"]):
    print(st, dict(a))
# station counts for endpoint failures
sp = [i(r["station_count"]) for r in rows if r["endpoint_failures"].strip() not in ("[]","")]
sn = [i(r["station_count"]) for r in rows if r["endpoint_failures"].strip() in ("[]","")]
print("stations endpoint_fail p10/p50/p90 max", sorted(sp)[len(sp)//10], sorted(sp)[len(sp)//2], sorted(sp)[9*len(sp)//10], max(sp))
print("stations ok p10/p50/p90 max", sorted(sn)[len(sn)//10], sorted(sn)[len(sn)//2], sorted(sn)[9*len(sn)//10], max(sn))
# sample of failures
fails = [r for r in rows if r["endpoint_failures"].strip() not in ("[]","")]
print("fail examples")
for r in fails[:5]:
    print(r["sample_id"], r["pair_status"], "st", r["station_count"], "sc", r["start_covered"], "gc", r["goal_covered"], "ep", r["endpoint_failures"], "conn", r["start_to_goal_connected"])
