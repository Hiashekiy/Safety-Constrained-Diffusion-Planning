import csv, json
from pathlib import Path

p = Path("demo/bridge_eval_chain2/sample_data_72_bridge.csv")
rows = list(csv.DictReader(p.open(encoding="utf-8")))
bad = [r for r in rows if int(float(r["failed_intersections"] or 0)) > 0]
print("failed-pair samples:", len(bad))
for r in bad:
    print(r["sample_id"], "| int_b", r["internal_gap_count_before"], "int_a", r["internal_gap_count_after"],
          "| fail_pairs", r["failed_intersections"], "| blocked_gap", r["blocked_gap_count"],
          "| br", r["bridge_region_count"], "| min_overlap", r["min_overlap_area"])
    print("   gaps:", r["gap_failures"][:300])
base = Path("demo/bridge_eval/sample_data_72_bridge.csv")
if base.exists():
    br = list(csv.DictReader(base.open(encoding="utf-8")))
    print("baseline sum_internal_before", sum(int(float(x["internal_gap_count_before"])) for x in br),
          "after", sum(int(float(x["internal_gap_count_after"])) for x in br),
          "fail_pairs", sum(int(float(x["failed_intersections"] or 0)) for x in br),
          "min_overlap", min(float(x["min_overlap_area"] or 0) for x in br))
