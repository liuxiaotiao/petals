"""Plan a pinned Petals placement (which layers on which node, which nodes form a chain,
where each chain's client sits) from a network topology file.

  python3 plan_topology.py topo_fabric_mbps1.json [--out plan.json]

Topology: nodes {id, compute_capacity (GFLOP/s), memory_capacity (GB), role} and edges
{u, v, bandwidth (Mbit/s), propagation_delay (ms, one way)}.

Cost model (per generated token, one request in flight per chain). In this Petals build the
client drives every hop itself (client -> server -> client), so a chain's cost is
    C_client + sum over its servers of [ H + 2*delay(client, s) + 2*msg/bandwidth(client, s)
                                         + layers(s) * t_layer(s) ]
with constants calibrated on run r5 (chain A: 6 hops x 8 A30 layers, 293 ms/token):
    H        = 28 ms   fixed per-hop cost (RPC, serialization, Petals' 18 ms step delay)
    t_layer  = 0.375 ms per layer on an A30, scaled by compute_capacity for other GPUs
    C_client = 107 ms  client-side work per token (fp32 embeddings and lm_head on CPU)
    msg      = 4 KiB   one token's hidden state (2048 x fp16) each way
Memory: a block is 1.30 GiB (weights 1.17 + KV cache budget at 65536 tokens) plus 1.786 GiB
fixed per server; usable memory is the card's real total (24 GB nominal -> 22.5 GiB, the
smaller of A30/RTX 6000; 16 GB -> 14.6 GiB), giving at most 15 layers on 24 GB, 9 on 16 GB --
the same limits qwen_cluster.sh plan reported on the real cluster.
"""
import argparse
import itertools
import json
import math

LAYERS = 48
H_MS, T_LAYER_A30_MS, C_CLIENT_MS = 28.0, 0.375, 107.0
A30_GFLOPS = 165000.0
MSG_BITS = 4096 * 8
BLOCK_GIB, FIXED_GIB = 1.30, 1.786
USABLE_GIB = {24: 22.5, 16: 14.6}  # free memory on an idle card, as preflight measured it


def load(path):
    topo = json.load(open(path))
    nodes = {n["id"]: n for n in topo["nodes"]}
    delay, bw = {}, {}
    for e in topo["edges"]:
        for a, b in ((e["u"], e["v"]), (e["v"], e["u"])):
            delay[a, b] = e["propagation_delay"]
            bw[a, b] = e["bandwidth"]
    return nodes, delay, bw


LAYER_CAP = None  # --max-layers: a policy cap on top of what memory allows
DISK_CAP = None   # layers a node's disk can hold (whole bf16 shards are downloaded), if known
QWEN3_ACTIVE_PER_LAYER = 2048*32*128 + 2*2048*4*128 + 32*128*2048 + 8*3*2048*768 + 128*2048


MLA_CACHE = "full"  # MLA models: "full" = HF-style decompressed K/V per head, "latent" = compressed cache


def configure_from_model(cfg_path, quant, cache_tokens=65536):
    """Set the model constants from a Hugging Face config.json (Qwen3-MoE or GLM4-MoE style)."""
    global LAYERS, BLOCK_GIB, FIXED_GIB, T_LAYER_A30_MS, C_CLIENT_MS, MSG_BITS, LAYER_GB_BF16
    c = json.load(open(cfg_path))
    H, hd = c["hidden_size"], c.get("head_dim", c["hidden_size"] // c["num_attention_heads"])
    nh, kv = c["num_attention_heads"], c["num_key_value_heads"]
    inter = c["moe_intermediate_size"]
    full_every = 1  # hybrid models: only every n-th layer has a per-token KV cache
    if c.get("linear_num_key_heads"):  # Qwen3-Next: Gated DeltaNet layers + every n-th layer gated full attention
        full_every = c["full_attention_interval"]
        kd = c["linear_num_key_heads"] * c["linear_key_head_dim"]
        vd = c["linear_num_value_heads"] * c["linear_value_head_dim"]
        lin = (H * (2 * kd + 2 * vd) + H * 2 * c["linear_num_value_heads"] + (2 * kd + vd) * c["linear_conv_kernel_dim"]
               + 2 * c["linear_num_value_heads"] + c["linear_value_head_dim"] + vd * H)
        full = H * nh * hd * 2 + 2 * H * kv * hd + nh * hd * H + 2 * hd  # q_proj carries the output gate too
        attn = (lin * (full_every - 1) + full) / full_every
        kv_bytes_tok = 2 * kv * hd * 2  # full-attention layers only; DeltaNet keeps a fixed-size state
    elif c.get("kv_lora_rank"):  # MLA (DeepSeek-V3 / GLM-4.7-Flash style)
        ql, kl = c.get("q_lora_rank"), c["kv_lora_rank"]
        nope, rope, vd = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
        qd = nope + rope
        q = (H * ql + ql + ql * nh * qd) if ql else H * nh * qd
        attn = q + H * (kl + rope) + kl + kl * nh * (nope + vd) + nh * vd * H
        kv_bytes_tok = (nh * qd + nh * vd) * 2 if MLA_CACHE == "full" else (kl + rope) * 2
    else:
        attn = H * nh * hd + 2 * H * kv * hd + nh * hd * H
        if c.get("attention_bias"):
            attn += nh * hd + 2 * kv * hd
        kv_bytes_tok = 2 * kv * hd * 2
    experts = c.get("n_routed_experts", c.get("num_experts"))
    shared = c.get("n_shared_experts", 0) or 0
    shared_p = shared * 3 * H * inter
    if c.get("shared_expert_intermediate_size"):  # Qwen3-Next: one shared expert of its own size + a sigmoid gate
        shared, shared_p = 1, 3 * H * c["shared_expert_intermediate_size"] + H
    layer = attn + 2 * H + experts * 3 * H * inter + shared_p + experts * H
    active = attn + 2 * H + c["num_experts_per_tok"] * 3 * H * inter + shared_p + experts * H
    LAYERS = c["num_hidden_layers"]
    LAYER_GB_BF16 = layer * 2 / 1e9
    bytes_per_param = {"none": 2.0, "int8": 1.0 + 0.02, "nf4": 0.5 + 0.0625}[quant]
    kv_gib = kv_bytes_tok * cache_tokens / 2**30 / full_every
    if full_every > 1:  # a span can hold one more full-attention layer than the average says, plus DeltaNet states
        kv_gib += (kv_bytes_tok * cache_tokens / 2**30) / 8 + 2.0 / 1024 * 16 / 8  # ~16 sessions x 2 MiB per layer
    BLOCK_GIB = layer * bytes_per_param * 1.01 / 2**30 + kv_gib
    FIXED_GIB = 0.286 * H / 2048 + 1.5
    ratio = active / QWEN3_ACTIVE_PER_LAYER
    T_LAYER_A30_MS = 0.375 * ratio
    lm = c["vocab_size"] * H / (151936 * 2048)
    C_CLIENT_MS = 107.0 * (0.5 + 0.5 * lm)  # assume half of the client's time scales with the lm_head
    MSG_BITS = H * 2 * 8
    return dict(layers=LAYERS, layer_gb_bf16=round(LAYER_GB_BF16, 3), layer_params_m=round(layer / 1e6, 1),
                active_params_m=round(active / 1e6, 1), kv_bytes_per_token_layer=kv_bytes_tok, cache_tokens=cache_tokens, block_gib=round(BLOCK_GIB, 3),
                fixed_gib=round(FIXED_GIB, 3), kv_gib_per_layer=round(kv_gib, 3), active_ratio_vs_qwen3=round(ratio, 2),
                t_layer_a30_ms=round(T_LAYER_A30_MS, 3), client_ms=round(C_CLIENT_MS, 1), quant=quant)


def disk_layers(free_gb, max_disk_gb, shard_gb, layer_gb):
    budget = min(free_gb - 5.0, max_disk_gb)
    n = 0
    while (math.ceil((n + 1) * layer_gb / shard_gb) + 1) * shard_gb <= budget:
        n += 1
    return n


def max_layers(node):
    usable = USABLE_GIB.get(int(node["memory_capacity"]), node["memory_capacity"] * 0.94)
    limit = int((usable - FIXED_GIB) // BLOCK_GIB)
    for cap in (LAYER_CAP, DISK_CAP):
        if cap:
            limit = min(limit, cap)
    return limit


def t_layer(node):
    return T_LAYER_A30_MS * A30_GFLOPS / node["compute_capacity"]


def split_layers(members, nodes):
    """Spread 48 layers over the members: as even as the speeds allow, never above a card's cap."""
    caps = {m: max_layers(nodes[m]) for m in members}
    if sum(caps.values()) < LAYERS:
        return None
    speed = {m: 1 / t_layer(nodes[m]) for m in members}
    share = {m: min(caps[m], LAYERS * speed[m] / sum(speed.values())) for m in members}
    alloc = {m: int(share[m]) for m in members}
    while sum(alloc.values()) < LAYERS:  # hand out the remainder to the fastest node with room
        m = max((m for m in members if alloc[m] < caps[m]), key=lambda m: (speed[m], -alloc[m]))
        alloc[m] += 1
    return alloc


def hop_ms(client, server, layers, nodes, delay, bw):
    net = 0.0 if client == server else 2 * delay[client, server] + 2 * MSG_BITS / (bw[client, server] * 1e3)
    return H_MS + net + layers * t_layer(nodes[server])


def evaluate(members, nodes, delay, bw):
    alloc = split_layers(members, nodes)
    if alloc is None:
        return None
    best = None
    for client in members:
        hops = {s: hop_ms(client, s, alloc[s], nodes, delay, bw) for s in members}
        total = C_CLIENT_MS + sum(hops.values())
        # Ties within 0.5 ms go to the strongest card: the client's own CPU work does not care,
        # but the layer-0 server then is not the slowest one in the chain.
        better = best is None or total < best["tpot_ms"] - 0.5 or (
            abs(total - best["tpot_ms"]) <= 0.5 and nodes[client]["compute_capacity"] > nodes[best["client"]]["compute_capacity"])
        if better:
            # layer order: client first (it serves layer 0, as in r5), then the rest by speed
            order = [client] + sorted((m for m in members if m != client), key=lambda m: t_layer(nodes[m]))
            spans, start = [], 0
            for s in order:
                spans.append(dict(node=s, gpu=nodes[s]["role"], layers=f"{start}:{start + alloc[s]}",
                                  n_layers=alloc[s], max_layers=max_layers(nodes[s]),
                                  mem_gib=round(alloc[s] * BLOCK_GIB + FIXED_GIB, 1),
                                  one_way_delay_ms=0.0 if s == client else delay[client, s],
                                  bandwidth_mbps=None if s == client else bw[client, s],
                                  hop_ms=round(hops[s], 2)))
                start += alloc[s]
            best = dict(client=client, servers=spans, tpot_ms=round(total, 1),
                        network_ms=round(sum(2 * delay[client, s] for s in members if s != client), 2))
    return best


def plan(nodes, delay, bw, max_chain_nodes=None):
    if max_chain_nodes is None:
        max_chain_nodes = math.ceil(LAYERS / min(max_layers(n) for n in nodes.values())) + 1
    ids = sorted(nodes)
    cands = []
    for k in range(math.ceil(LAYERS / max(max_layers(n) for n in nodes.values())), max_chain_nodes + 1):
        for members in itertools.combinations(ids, k):
            ev = evaluate(members, nodes, delay, bw)
            if ev:
                cands.append((ev["tpot_ms"], members, ev))
    cands.sort(key=lambda c: c[0])
    cands = cands[:600]
    best = (0, float("inf"), float("inf"), [])
    def search(start, used, chosen):
        nonlocal best
        if chosen:
            key = (len(chosen), -max(c[0] for c in chosen), -sum(c[0] for c in chosen))
            cur = (best[0], -best[1], -best[2])
            if key > cur:
                best = (len(chosen), max(c[0] for c in chosen), sum(c[0] for c in chosen), list(chosen))
        for i in range(start, len(cands)):
            tp, members, ev = cands[i]
            if used & set(members):
                continue
            search(i + 1, used | set(members), chosen + [cands[i]])
    search(0, set(), [])
    return [c[2] for c in best[3]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("topology")
    ap.add_argument("--out", default="plan.json")
    ap.add_argument("--max-layers", type=int, default=None, help="cap layers per node (e.g. 8)")
    ap.add_argument("--model-config", default=None, help="config.json of another model (default: Qwen3-30B-A3B constants)")
    ap.add_argument("--quant", default="none", choices=["none", "int8", "nf4"])
    ap.add_argument("--cache-tokens", type=int, default=65536, help="attention cache budget per server (65536 in our runs)")
    ap.add_argument("--mla-cache", default="full", choices=["full", "latent"], help="MLA models: what the KV cache stores")
    ap.add_argument("--disk-free-gb", type=float, default=None, help="free disk per node; limits layers (bf16 shards)")
    ap.add_argument("--max-disk-gb", type=float, default=30.0, help="MAX_DISK_SPACE of the servers")
    ap.add_argument("--shard-gb", type=float, default=5.0, help="size of one safetensors shard")
    ap.add_argument("--baseline", default="A:N01,N05,N03,N07,N02,N06 B:N11,N08,N09,N13,N04,N10",
                    help="a layout to cost for comparison (r5's chains, 8 layers each)")
    args = ap.parse_args()
    nodes, delay, bw = load(args.topology)
    global LAYER_CAP, DISK_CAP
    LAYER_CAP = args.max_layers
    model_info = None
    if args.model_config:
        global MLA_CACHE
        MLA_CACHE = args.mla_cache
        model_info = configure_from_model(args.model_config, args.quant, args.cache_tokens)
        print("model:", model_info)
    if args.disk_free_gb:
        layer_gb = LAYER_GB_BF16 if args.model_config else 1.26
        DISK_CAP = disk_layers(args.disk_free_gb, args.max_disk_gb, args.shard_gb, layer_gb)
        print(f"disk: {args.disk_free_gb} GB free, MAX_DISK_SPACE {args.max_disk_gb} GB, shards {args.shard_gb} GB "
              f"-> at most {DISK_CAP} layers per node")

    chains = plan(nodes, delay, bw)
    used = {s["node"] for c in chains for s in c["servers"]}
    tags = "ABCDEFGH"
    print(f"{len(chains)} chains; per-token estimates assume one request in flight per chain\n")
    for tag, c in zip(tags, chains):
        print(f"chain {tag}: client on {c['client']}, {len(c['servers'])} hops, "
              f"est. {c['tpot_ms']} ms/token ({1000 / c['tpot_ms']:.2f} tok/s), network {c['network_ms']} ms")
        for s in c["servers"]:
            print(f"   {s['node']:4} {s['gpu']:8} layers {s['layers']:6} ({s['n_layers']:2}/{s['max_layers']} max, "
                  f"~{s['mem_gib']} GiB)  delay {s['one_way_delay_ms']:7.4f} ms  hop {s['hop_ms']} ms")
    idle = [n for n in sorted(nodes) if n not in used]
    print(f"\nnot in any chain: {', '.join(f'{n} ({nodes[n]['role']})' for n in idle) or 'none'}")
    print("cluster throughput, sequential per chain: "
          f"{sum(1000 / c['tpot_ms'] for c in chains):.1f} tok/s")

    # The baseline, costed with the same model on this topology.
    base = []
    if not args.model_config:
        print("\nbaseline (r5 layout, 8 layers per server) on this topology:")
    for spec in (args.baseline.split() if not args.model_config else []):
        tag, members = spec.split(":")
        members = members.split(",")
        client = members[0]
        total = C_CLIENT_MS + sum(hop_ms(client, s, 8, nodes, delay, bw) for s in members)
        net = sum(2 * delay[client, s] for s in members if s != client)
        base.append(dict(chain=tag, client=client, nodes=members, tpot_ms=round(total, 1), network_ms=round(net, 2)))
        print(f"   chain {tag}: {total:.0f} ms/token (network {net:.1f} ms) via {' '.join(members)}")

    hosts = [f"{s['node']}  blocks={s['layers']}  # {s['gpu']} | chain {tag}"
             for tag, c in zip(tags, chains) for s in c["servers"]]
    hosts += [f"{n}  blocks={max_layers(nodes[n])}  # {nodes[n]['role']} | spare, not in a chain" for n in idle]
    print(f"\nlayer cap per node: {LAYER_CAP or 'memory only'}")
    chains_env = " ".join(f"{tag}:" + ",".join(s["node"] for s in c["servers"]) for tag, c in zip(tags, chains))
    json.dump(dict(model=model_info or dict(layers=LAYERS, block_gib=BLOCK_GIB, fixed_gib=FIXED_GIB),
                   limits=dict(max_layers=LAYER_CAP, disk_layers=DISK_CAP, max_disk_gb=args.max_disk_gb,
                               disk_free_gb=args.disk_free_gb),
                   constants=dict(hop_ms=H_MS, t_layer_a30_ms=T_LAYER_A30_MS, client_ms=C_CLIENT_MS),
                   chains={tag: c for tag, c in zip(tags, chains)}, idle=idle, baseline=base,
                   CHAINS=chains_env, hosts_blocks=hosts),
              open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"\nCHAINS=\"{chains_env}\"")
    print("hosts.txt blocks:")
    for line in hosts:
        print("   " + line)
    print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    main()
