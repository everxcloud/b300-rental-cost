# b300-rental-cost

**What a job on an NVIDIA B300 288GB costs before you rent it, and which of the six ways to rent one costs least for that job.** One Python file, one dated CSV, no dependencies.

> **Update 2026-12-30 (price feed read 13:38 UTC).** Marketplace and MIG slice prices below are unchanged, but Marketplace stock is out right now. Premium moved: **19.79 USD per hour** for 1 card (12.55 for an 8-card node in US Central, 19.63 in Europe and US West), and a Premium interruptible rate now exists at **8.21 USD per hour**. The Premium row in the 24 December table (9.11) is out of date. Live prices and stock: [B300 288GB page](https://everxcloud.ai/en/gpu/b300-288gb?utm_source=github&utm_medium=parasite&utm_campaign=ps-b300-prix-heure).

Prices in `prices.csv` were read from [EverXCloud's public price feed](https://everxcloud.ai/pricing.json?utm_source=github&utm_medium=parasite&utm_campaign=ps-b300-prix-heure) on 24 December 2026 at 00:01 UTC. They move with stock, so re-read them before you budget (the script reads the CSV, edit it in one minute).

Price right now: [B300 price per hour, live](https://everxcloud.ai/en/guides/b300-price-per-hour?utm_source=github&utm_medium=social&utm_campaign=b300_2612)

## The short answer

| How you rent it | Memory | Compute | USD per hour | Interruptible | USD per month, 24/7 (730 h) |
|---|---|---|---|---|---|
| Full card, Marketplace | 288 GB | 7/7 | 7.70 | 5.18 | 5,621.00 |
| Full card, Premium | 288 GB | 7/7 | 9.11 | n/a | 6,650.30 |
| MIG 3g.135gb slice | 135 GB | 3/7 | 4.62 | 3.10 | 3,372.60 |
| MIG 2g.67gb slice | 67 GB | 2/7 | 2.70 | 1.81 | 1,971.00 |
| MIG 1g.34gb slice | 34 GB | 1/7 | 1.75 | 1.17 | 1,277.50 |

Two rules fall out of this table:

1. **Batch work (training, fine-tuning, offline inference): rent the full card.** You pay for compute. Per seventh of compute, the full Marketplace card costs 7.70 / 7 = 1.10 USD an hour; the 1g slice costs 1.75, the 2g 1.35, the 3g 1.54. A slice finishes the same job later and costs more.
2. **Always-on work (an endpoint, a notebook, a dev box): rent the smallest slice whose memory fits.** You pay for wall-clock hours, not compute. A 34 GB slice running all month is 1,277.50 USD; the full card is 5,621.00 USD whether it is busy or idle.

The mistake we see most is the reverse: a team rents a full card for a small endpoint that is idle 80 % of the time, or a slice for a fine-tune that then runs seven times longer.

## Use it

```bash
git clone https://github.com/everxcloud/b300-rental-cost
cd b300-rental-cost
python b300_cost.py --gpu-hours 40 --mem-gb 120 --lost 0.10
```

- `--gpu-hours`: hours the job needs on one **full** B300. Measure it: run 1 % of your data and multiply.
- `--mem-gb`: peak GPU memory (weights + activations or KV cache + framework overhead).
- `--lost`: share of work you expect to redo because an interruptible machine was taken back. 0.10 means 10 %.

Output for a 40-hour fine-tune that needs 120 GB, expecting 10 % of work lost to interruptions:

```text
Prices read on 2026-12-24T00:01Z (source column in prices.csv)
option                                     mem GB   hours       USD interruptible
B300 288GB full card Marketplace (interruptible)    288    44.4    230.22 yes
B300 288GB full card Marketplace              288    40.0    308.00 no
B300 MIG 3g.135gb slice (interruptible)       135   103.7    321.48 yes
B300 288GB full card Premium                  288    40.0    364.40 no
B300 MIG 3g.135gb slice                       135    93.3    431.20 no

Interruptible stays cheaper while lost work is below:
  B300 288GB full card Marketplace         32.7%
  B300 MIG 3g.135gb slice                  32.9%
  B300 MIG 2g.67gb slice                   33.0%
  B300 MIG 1g.34gb slice                   33.1%
```

The 1g and 2g slices are not listed: 34 GB and 67 GB are below the 120 GB the job needs.

## How the numbers are computed

- **Hours on a slice** = full-card hours / (g / 7). A 3g slice has 3 of the 7 compute units, so a 40-hour job takes 93.3 hours. This assumes your job scales with compute, which is true for most batch work and false for small-batch inference (see below).
- **Interruptible hours** = hours / (1 - lost). Lost work is the time between your last checkpoint and the interruption, plus restart time.
- **Break-even** = 1 - interruptible price / on-demand price. On the full Marketplace card that is 1 - 5.18 / 7.70 = 32.7 %. If you checkpoint every 30 minutes and restarts take 5 minutes, you would need to be interrupted more than once an hour on average to lose a third of your work; checkpoint often and interruptible is the lowest line for batch jobs.
- **Premium** is a separate tier (managed, no interruptible option). On 24 December it cost 9.11 against 7.70 for the Marketplace full card; on 30 December it is 19.79 for one card (see the update at the top).

## When the compute model is wrong

Small-batch inference rarely uses all 7 compute units of a B300. A 13B model serving a handful of users is limited by memory bandwidth and request rate, not compute. In that case a slice does **not** take 7 times longer: it takes about as long, and you should compare monthly prices, not job prices. That is why rule 2 exists.

Quick memory check for an endpoint (bf16 weights = 2 bytes per parameter, fp8 = 1):

| Model | Weights in fp8 | Smallest slice that fits with room for a KV cache |
|---|---|---|
| 8B | about 8 GB | 1g.34gb |
| 32B | about 32 GB | 2g.67gb |
| 70B | about 70 GB | 3g.135gb |
| 120B-class MoE | about 60-65 GB (4-bit) to 120 GB (fp8) | 2g.67gb or 3g.135gb |

These are weight sizes only. Add the KV cache (it grows with users times context length) and 2-4 GB of framework overhead, then pick the slice.

## Files

- `b300_cost.py`: the calculator (Python 3.8+, standard library only).
- `prices.csv`: one row per way to rent a B300, with `read_utc` and `source` on every row.

## Data and licence

Prices are EverXCloud's public listed prices, read from the public JSON feed at the date in each row; a new row set is a new commit, old prices stay in the history. Code and data: MIT.

## Where the prices come from

The live list, with stock and region, is the [B300 288GB page on EverXCloud](https://everxcloud.ai/en/gpu/b300-288gb?utm_source=github&utm_medium=parasite&utm_campaign=ps-b300-prix-heure). New accounts get $5 of free GPU credit after a card check (nothing is charged), which is about 2 hours and 50 minutes on a 34 GB slice: enough to measure `--gpu-hours` and `--mem-gb` on your own job before you trust any table, including this one.

Questions or a wrong number: open an issue.

Zachary Astruc, EverXCloud
