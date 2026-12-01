"""Per-GPU layer counts: T4 (16 GB) cards get --small layers, 24 GB cards get --big layers.
  --exact: every node in the chain gets exactly its count (subset of nodes chosen so the sum is LAYERS)
  default: counts are maximums; the fastest cards are filled first.
  python3 plan_caps.py topo.json --model-config glm45air_config.json --big 4 --small 3 [--exact] --out p.json"""
import argparse, itertools, json, math
import plan_topology as P
ap = argparse.ArgumentParser()
ap.add_argument("topology"); ap.add_argument("--model-config", required=True)
ap.add_argument("--big", type=int, default=4); ap.add_argument("--small", type=int, default=3)
ap.add_argument("--big-quant", default="none"); ap.add_argument("--small-quant", default="int8")
ap.add_argument("--exact", action="store_true"); ap.add_argument("--shard-gb", type=float, default=5.0)
ap.add_argument("--out", default="plan_caps.json")
a = ap.parse_args()
nodes, delay, bw = P.load(a.topology)
blk = {}
for q in (a.small_quant, a.big_quant):
    info = P.configure_from_model(a.model_config, q); blk[q] = P.BLOCK_GIB
L = P.LAYERS
is_big = lambda n: nodes[n]["memory_capacity"] >= 20
cap = {n: a.big if is_big(n) else a.small for n in nodes}
quant = {n: a.big_quant if is_big(n) else a.small_quant for n in nodes}
ids = sorted(nodes); best = None
for k in range(1, len(ids) + 1):
    for members in itertools.combinations(ids, k):
        if sum(cap[m] for m in members) < L: continue
        if a.exact and sum(cap[m] for m in members) != L: continue
        al, left = {}, L
        for m in sorted(members, key=lambda m: P.t_layer(nodes[m])):  # fastest first
            al[m] = min(cap[m], left); left -= al[m]
        if any(v == 0 for v in al.values()): continue
        for c in members:
            hops = {s: P.hop_ms(c, s, al[s], nodes, delay, bw) for s in members}
            tot = P.C_CLIENT_MS + sum(hops.values())
            if best is None or tot < best[0] - 1e-9: best = (tot, c, al, hops)
tot, client, al, hops = best
order = [client] + sorted((m for m in al if m != client), key=lambda m: (delay[client, m], m))
spans, start = [], 0
for s in order:
    spans.append(dict(node=s, gpu=nodes[s]["role"], layers=f"{start}:{start+al[s]}", n_layers=al[s], quant=quant[s],
                      mem_gib=round(P.FIXED_GIB + al[s] * blk[quant[s]], 1),
                      disk_gb=(math.ceil(al[s] * P.LAYER_GB_BF16 / a.shard_gb) + 1) * a.shard_gb,
                      one_way_delay_ms=0.0 if s == client else delay[client, s], hop_ms=round(hops[s], 2)))
    start += al[s]
idle = [n for n in ids if n not in al]
net = sum(2 * delay[client, s] for s in al if s != client)
out = dict(model=info, rule=dict(big=a.big, small=a.small, exact=a.exact), client=client, tpot_ms=round(tot, 1),
           network_ms=round(net, 2), servers=spans, idle=idle, CHAINS="A:" + ",".join(s["node"] for s in spans),
           hosts_blocks=[f"{s['node']}  blocks={s['layers']}  # {s['gpu']} {s['quant']} | chain A" for s in spans]
           + [f"{n}  # {nodes[n]['role']} | idle" for n in idle])
json.dump(out, open(a.out, "w"), indent=2)
print(f"{'exact' if a.exact else 'max'}: {len(al)} nodes, client {client}, est {tot:.0f} ms/token ({1000/tot:.2f} tok/s), network {net:.1f} ms, idle {idle}")
for s in spans:
    print(f"  {s['node']:4} {s['gpu']:8} {s['layers']:6} n={s['n_layers']} {s['quant']:5} ~{s['mem_gib']} GiB disk<={s['disk_gb']:.0f} GB delay {s['one_way_delay_ms']:.3f} hop {s['hop_ms']}")
print('CHAINS="%s"' % out["CHAINS"])
