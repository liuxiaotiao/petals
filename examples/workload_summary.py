"""One-screen summary of a workload run, in the same shape as the comparison tables used for
other frameworks on this cluster:

  python3 examples/workload_summary.py ~/wl-results/2026-10-06/r5_shared_2048
  python3 examples/workload_summary.py RUN_DIR --markdown        # as a Markdown table

Everything is computed from the run directory alone (wl.*.log, gpu.csv, RUN.txt,
settings/cluster/nodes.txt), so it works on any archived run.

Definitions
  generation latency, TTFT, TPOT   per request, from the REC lines; percentiles are nearest-rank
  window        first request sent -> last request finished (model loading excluded)
  throughput    all output tokens / window, and requests / window: the whole cluster, all
                chains together (unlike REPORT.txt, which divides by summed request time)
  GPU util      nvidia-smi utilization.gpu, mean over the window, over the GPUs of the chains
                (the servers that took requests); the all-GPU mean is shown too
  compute       achieved FLOP/s / nominal fp16 tensor peak of those same GPUs (an MFU estimate;
                FLOPs = 2 x active params x tokens, attention not counted)
  memory        per node, the peak memory.used within the window; summed over every node and
                compared with the summed memory.total. GB = MiB / 1000, the convention of the
                other tables (334.8 GB is this cluster's 334,848 MiB)
"""
import argparse
import glob
import json
import math
import os
import re
import sys

# Nominal dense fp16 tensor-core peaks (TFLOP/s), from the vendor spec sheets.
PEAK_TFLOPS = {"A30": 165.0, "RTX 6000": 130.5, "T4": 65.0}


def pct(values, p):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)] if ordered else float("nan")


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def load_records(run_dir):
    recs, meta = [], {}
    for path in sorted(glob.glob(os.path.join(run_dir, "wl.*.log"))):
        for line in open(path, encoding="utf-8", errors="replace").read().replace("\r", "\n").splitlines():
            if line.startswith("REC "):
                recs.append(json.loads(line[4:]))
            elif line.startswith("RUN ") and not meta:
                meta = json.loads(line[4:])
    latest = {}
    for rec in recs:  # a retried request counts once, as its last attempt
        latest[(rec.get("tag"), rec["id"])] = rec
    return list(latest.values()), meta


def chain_nodes(run_dir):
    text = open(os.path.join(run_dir, "RUN.txt"), encoding="utf-8").read() if os.path.exists(
        os.path.join(run_dir, "RUN.txt")) else ""
    found = re.search(r"^chains=(.*)$", text, re.M)
    spec = found.group(1) if found else "A:N01,N05,N03,N07,N02,N06 B:N11,N08,N09,N13,N04,N10"
    return {node for chain in spec.split() for node in chain.split(":", 1)[1].split(",")}


def gpu_names(run_dir):
    names, node = {}, None
    path = os.path.join(run_dir, "settings", "cluster", "nodes.txt")
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.startswith("== "):
                node = line.split()[1]
            elif line.startswith("gpu:") and node:
                names[node] = line.split(":", 1)[1].split(",")[0].strip()
    return names


def peak_for(name):
    for key, value in PEAK_TFLOPS.items():
        if key in (name or ""):
            return value
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()

    recs, meta = load_records(args.run_dir)
    ok = [r for r in recs if "latency" in r]
    if not ok:
        sys.exit(f"no finished requests in {args.run_dir}")
    lat = [r["latency"] for r in ok]
    ttft = [r["ttft"] for r in ok]
    tpot = [(r["latency"] - r["ttft"]) / (r["output_tokens"] - 1) for r in ok if r["output_tokens"] > 1]
    out_tokens = sum(r["output_tokens"] for r in ok)
    all_tokens = sum(r["output_tokens"] + r["prompt_tokens"] for r in ok)
    start = min(r["submitted"] for r in ok)
    end = max(r["submitted"] + r["latency"] for r in ok)
    window = end - start

    active = meta.get("active_params", 3.3e9)
    flops_per_s = 2 * active * all_tokens / window

    chains = chain_nodes(args.run_dir)
    names = gpu_names(args.run_dir)
    util_chain, util_all, mem_peak, mem_total = [], [], {}, {}
    gpu_csv = os.path.join(args.run_dir, "gpu.csv")
    if os.path.exists(gpu_csv):
        for line in open(gpu_csv, encoding="utf-8"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 5:
                continue
            try:
                t, node, used, total, util = float(parts[0]), parts[1], float(parts[2]), float(parts[3]), float(parts[4])
            except ValueError:
                continue
            if not start <= t <= end:
                continue
            util_all.append(util)
            if node in chains:
                util_chain.append(util)
            mem_peak[node] = max(mem_peak.get(node, 0.0), used)
            mem_total[node] = total
    gpu_note = "测试窗口内没有 GPU 采样" if os.path.exists(gpu_csv) else "没有 gpu.csv"
    peaks = [peak_for(names.get(node)) for node in chains]
    peak_sum = sum(p for p in peaks if p) * 1e12 if peaks and all(peaks) else None

    rows = [
        ("平均生成时延", f"{mean(lat):.1f}s（p50 {pct(lat, 50):.1f}s，p90 {pct(lat, 90):.1f}s）"),
        ("平均 TTFT", f"{mean(ttft):.2f}s（p50 {pct(ttft, 50):.2f}s）"),
        ("99 分位", f"生成时延 p99 {pct(lat, 99):.1f}s，TTFT p99 {pct(ttft, 99):.2f}s"),
        ("吞吐", f"{out_tokens / window:.2f} 输出 token/s，{60 * len(ok) / window:.2f} 请求/分钟"
                 f"（{window / 60:.{0 if window >= 600 else 1}f} 分钟输出 {out_tokens} 个 token，平均每条约 {out_tokens / len(ok):.0f} 个）"),
        ("资源：计算",
         (f"计算占用均值 {100 * flops_per_s / peak_sum:.3f}%" if peak_sum else "计算占用均值 n/a（缺 GPU 型号）")
         + (f"，GPU 利用率均值 {mean(util_chain):.1f}%（链上 {len(chains)} 张；全部 {len(mem_total)} 张 {mean(util_all):.1f}%）"
            if util_chain else f"，GPU 利用率 n/a（{gpu_note}）")),
        ("资源：显存",
         f"峰值合计 {sum(mem_peak.values()) / 1000:.1f} / {sum(mem_total.values()) / 1000:.1f} GB"
         f"（{100 * sum(mem_peak.values()) / sum(mem_total.values()):.0f}%）" if mem_total else f"n/a（{gpu_note}）"),
        ("TPOT", f"均值 {1000 * mean(tpot):.0f} ms（p50 {1000 * pct(tpot, 50):.0f}，"
                 f"p90 {1000 * pct(tpot, 90):.0f}，p99 {1000 * pct(tpot, 99):.0f} ms）"),
    ]
    header = (f"{os.path.basename(os.path.normpath(args.run_dir))}: {len(ok)} 条请求，"
              f"max_new_tokens {meta.get('max_new_tokens')}，测试窗口 {window / 60:.1f} 分钟")
    if args.markdown:
        print(f"**{header}**\n\n| 指标 | 结果 |\n|---|---|")
        for name, value in rows:
            print(f"| {name} | {value} |")
    else:
        print(header)
        for name, value in rows:
            print(f"{name}\t{value}")


if __name__ == "__main__":
    main()
