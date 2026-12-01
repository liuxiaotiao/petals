"""Fixed layers per node: every node gets N layers; the remainder goes to the fastest cards.
   python3 plan_fixed.py topo.json --model-config glm45air_config.json --per-node 3 --out plan.json
Uses plan_topology.py's cost model. Per-node precision: 24 GB cards bf16, 16 GB cards --small-quant."""
import argparse, itertools, json, math
import plan_topology as P

ap = argparse.ArgumentParser()
ap.add_argument("topology"); ap.add_argument("--model-config", required=True)
ap.add_argument("--per-node", type=int, default=3); ap.add_argument("--big-quant", default="none")
ap.add_argument("--small-quant", default="int8"); ap.add_argument("--shard-gb", type=float, default=5.0)
ap.add_argument("--out", default="plan_fixed.json")
a = ap.parse_args()
nodes, delay, bw = P.load(a.topology)
blk = {}
for q in {a.big_quant, a.small_quant}:
    info = P.configure_from_model(a.model_config, q); blk[q] = P.BLOCK_GIB
L, fixed = P.LAYERS, P.FIXED_GIB
quant = {n: (a.big_quant if nodes[n]["memory_capacity"] >= 20 else a.small_quant) for n in nodes}
need = math.ceil(L / a.per_node)
ids = sorted(nodes)
k = min(need, len(ids))
best = None
for members in itertools.combinations(ids, k):
    alloc = {m: a.per_node for m in members}
    extra = L - sum(alloc.values())
    fast = sorted(members, key=lambda m: P.t_layer(nodes[m]))
    i = 0
    while extra > 0:
        alloc[fast[i % len(fast)]] += 1; extra -= 1; i += 1
    while extra < 0:  # fewer layers than nodes*N: trim from the slowest
        s = fast[-1 - (i % len(fast))]; alloc[s] -= 1; extra += 1; i += 1
    # the 4-layer slot: try every 24 GB card for it, not just the first in the sort
    alts = [alloc]
    if L % a.per_node and k * a.per_node < L:
        alts = []
        for big in [m for m in members if nodes[m]["memory_capacity"] >= 20]:
            al = {m: a.per_node for m in members}; al[big] += L - a.per_node * k; alts.append(al)
    for al in alts:
        for client in members:
            hops = {s: P.hop_ms(client, s, al[s], nodes, delay, bw) for s in members}
            tot = P.C_CLIENT_MS + sum(hops.values())
            if best is None or tot < best[0] - 1e-9:
                best = (tot, client, al, hops)
tot, client, al, hops = best
order = [client] + sorted((m for m in al if m != client), key=lambda m: (delay[client, m], m))
spans, start = [], 0
for s in order:
    lgb = al[s] * P.LAYER_GB_BF16
    spans.append(dict(node=s, gpu=nodes[s]["role"], layers=f"{start}:{start+al[s]}", n_layers=al[s], quant=quant[s],
                      mem_gib=round(fixed + al[s] * blk[quant[s]], 1),
                      disk_gb=(math.ceil(lgb / a.shard_gb) + 1) * a.shard_gb,
                      one_way_delay_ms=0.0 if s == client else delay[client, s], hop_ms=round(hops[s], 2)))
    start += al[s]
net = sum(2 * delay[client, s] for s in al if s != client)
idle = [n for n in ids if n not in al]
out = dict(model=info, per_node=a.per_node, nodes_needed=need, nodes_available=len(ids), client=client,
           tpot_ms=round(tot, 1), network_ms=round(net, 2), servers=spans, idle=idle,
           CHAINS="A:" + ",".join(s["node"] for s in spans),
           hosts_blocks=[f"{s['node']}  blocks={s['layers']}  # {s['gpu']} {s['quant']} | chain A" for s in spans])
json.dump(out, open(a.out, "w"), indent=2)
print(f"need {need} nodes at {a.per_node}/node, have {len(ids)}; client {client}; est {tot:.0f} ms/token "
      f"({1000/tot:.2f} tok/s); network {net:.1f} ms; idle {idle}")
for s in spans:
    print(f"  {s['node']:4} {s['gpu']:8} {s['layers']:6} n={s['n_layers']} {s['quant']:5} ~{s['mem_gib']} GiB  "
          f"disk<= {s['disk_gb']:.0f} GB  delay {s['one_way_delay_ms']:.3f}  hop {s['hop_ms']}")
print('CHAINS="%s"' % out["CHAINS"])
