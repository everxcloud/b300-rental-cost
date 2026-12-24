"""Price a job on an NVIDIA B300 288GB before you rent it.

Reads prices.csv (EverXCloud prices, dated) and prints, for one job, the cost of
every way to rent a B300: full card (Marketplace, interruptible, Premium) and
isolated MIG slices. Usage:

    python b300_cost.py --gpu-hours 40 --mem-gb 120 --lost 0.10

--gpu-hours  hours the job needs on ONE FULL B300 (measure it on a short run)
--mem-gb     peak GPU memory the job needs, in GB
--lost       share of work you expect to redo after interruptions (0.10 = 10 %)
"""
import argparse
import csv

TOTAL_COMPUTE = 7  # B300 MIG: a 1g slice has 1/7 of the compute, 3g has 3/7


def load(path="prices.csv"):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def price_job(rows, gpu_hours, mem_gb, lost):
    out = []
    for r in rows:
        mem = float(r["memory_gb"])
        if mem < mem_gb:
            continue
        share = int(r["compute_sevenths"]) / TOTAL_COMPUTE
        hours = gpu_hours / share
        on_demand = float(r["usd_per_hour"]) * hours
        out.append((r["option"], mem, round(hours, 1), round(on_demand, 2), "no"))
        if r["interruptible_usd_per_hour"]:
            spot_hours = hours / (1 - lost)
            spot = float(r["interruptible_usd_per_hour"]) * spot_hours
            out.append((r["option"] + " (interruptible)", mem,
                        round(spot_hours, 1), round(spot, 2), "yes"))
    return sorted(out, key=lambda x: x[3])


def break_even(rows):
    """Largest share of lost work at which interruptible still costs less."""
    res = {}
    for r in rows:
        if r["interruptible_usd_per_hour"]:
            res[r["option"]] = 1 - float(r["interruptible_usd_per_hour"]) / float(r["usd_per_hour"])
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu-hours", type=float, required=True)
    p.add_argument("--mem-gb", type=float, required=True)
    p.add_argument("--lost", type=float, default=0.10)
    p.add_argument("--prices", default="prices.csv")
    a = p.parse_args()
    rows = load(a.prices)
    print(f"Prices read on {rows[0]['read_utc']} (source column in prices.csv)")
    print(f"{'option':42} {'mem GB':>6} {'hours':>7} {'USD':>9} interruptible")
    for o in price_job(rows, a.gpu_hours, a.mem_gb, a.lost):
        print(f"{o[0]:42} {o[1]:>6.0f} {o[2]:>7} {o[3]:>9.2f} {o[4]}")
    print("\nInterruptible stays cheaper while lost work is below:")
    for k, v in break_even(rows).items():
        print(f"  {k:40} {v:.1%}")
