"""Generate the benchmark certificate rows independently of attack-score availability."""
import csv
from pathlib import Path
from controls import BASE, write_csv

PARTITIONS = {"celeba":"CelebA","cifar":"CIFAR","acs_race":"ACS race","acs_sex":"ACS sex"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    output = BASE / "results"
    table = []
    existing_scores = {(r["dataset"],r["group"]):r for r in read(output/"rq2_summary.csv")
                       if r["view"]=="informed"}
    for ds, name in PARTITIONS.items():
        path = output / (ds+"_floors.csv")
        if not path.exists():
            table.append([name,"---","---","---","---"])
            continue
        uniform = [r for r in read(path) if float(r["ratio"])==1 and r["estimator"] in ("pairs","catalog")]
        pooled = next(float(r["floor"]) for r in uniform if r["group"]=="pooled")
        for r in uniform:
            group = r["group"]
            if group == "pooled":
                continue
            score = existing_scores.get((ds,group))
            label = group.replace("_"," ")
            table.append([name,label,f'{pooled:.4f}',f'{float(r["floor"]):.4f}',
                          f'{float(score["attack"]):.4f}' if score else "---"])
    write_csv(output/"benchmark_table.csv",["source","group","pooled","floor","mse"],table)
    schedule = output / "cifar_schedules.csv"
    if schedule.is_file():
        columns = ["ratio","spread","minfloor","sigma","weightedfloor"]
        write_csv(output/"cifar_schedule_table.csv",columns,
                  ([row[c] for c in columns] for row in read(schedule)))


if __name__ == "__main__":
    main()
