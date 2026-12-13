#!/usr/bin/env python3
"""Export the HADES v4 supply-network graph for visual exploration.

Reads the graph tables of one generated v4 world and writes, under OUT:
  data/nodes.csv, data/edges.csv           flat tables (any tool)
  gephi/hades_v4_graph.gexf                whole graph for Gephi / Gephi Lite
  gephi/hades_v4_sample.gexf               readable sample for Gephi / Gephi Lite
  sigma/graph-data.js, sample/sample-data.js  data for the browser viewers
  neo4j/*.csv                              import files for Neo4j

Graph definition = ml/data/loader.py build_graph(): 4 node types (channel, supplier, part, plant),
core relations channel->supplier, channel->part, channel->plant (each also a reverse edge in the model),
plus supplier->supplier (depends_on), part->supplier (alt_sourced_from), part->plant (stocked_at).
Only forward edges are written; the reverse core edges are implied.

Usage:  python build_vis.py CSV_DIR OUT_DIR [--no-layout] [--reuse-layout]
Needs:  pandas, networkx (and python-igraph for the layout; positions are pre-computed in the shipped files)
"""
import json, os, sys, math, hashlib
import numpy as np
import pandas as pd
import networkx as nx

CSV, OUT = sys.argv[1], sys.argv[2]
DO_LAYOUT = '--no-layout' not in sys.argv
os.makedirs(os.path.join(OUT, 'data'), exist_ok=True)
for d in ('gephi', 'sigma', 'sample', 'neo4j'):
    os.makedirs(os.path.join(OUT, d), exist_ok=True)

rd = lambda n: pd.read_csv(os.path.join(CSV, n + '.csv'))
ch, su, pa, pl = rd('sourcing_channels'), rd('suppliers'), rd('parts'), rd('plants')
up, al, pp = rd('supplier_upstream'), rd('alternate_sources'), rd('part_plant')
manifest = json.load(open(os.path.join(CSV, 'manifest.json'))) if os.path.exists(os.path.join(CSV, 'manifest.json')) else {}

def clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ''
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return round(float(v), 4)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v

# ---------------------------------------------------------------- nodes
nodes = []   # dicts with id, label, type, attrs
for r in ch.itertuples():
    nodes.append(dict(id=r.channel_id, label=r.channel_id, type='channel', attrs=dict(
        supplier_id=r.supplier_id, part_id=r.part_id, plant_id=r.plant_id, approval_status=r.approval_status,
        is_approved=bool(r.is_approved), transport_mode=r.transport_mode,
        contracted_lead_time_days=clean(r.contracted_lead_time_days), transport_distance_km=clean(r.transport_distance_km))))
for r in su.itertuples():
    nodes.append(dict(id=r.supplier_id, label=r.supplier_name, type='supplier', attrs=dict(
        supplier_group=r.supplier_group_id, tier=r.supplier_tier, supplier_type=r.supplier_type, business_class=r.business_class,
        country=clean(r.country), state=clean(r.state), msme=bool(r.msme_flag), payment_terms_days=clean(r.payment_terms_days))))
for r in pa.itertuples():
    nodes.append(dict(id=r.part_id, label=r.part_number, type='part', attrs=dict(
        part_name=r.part_name, category=r.part_category, material=r.material_type, is_critical=bool(r.is_critical),
        standard_lead_time_days=clean(r.standard_lead_time_days), shelf_life_days=clean(r.shelf_life_days))))
for r in pl.itertuples():
    nodes.append(dict(id=r.plant_id, label=r.plant_name, type='plant', attrs=dict(
        city=r.city, state=r.state, capacity_units_per_day=clean(r.capacity_units_per_day))))
ids = {n['id'] for n in nodes}
assert len(ids) == len(nodes), 'duplicate node ids'

# ---------------------------------------------------------------- edges
edges = []
def add(s, t, rel, **a):
    if s in ids and t in ids:
        edges.append(dict(source=s, target=t, relation=rel, attrs=a))
for r in ch.itertuples():
    add(r.channel_id, r.supplier_id, 'sourced_from')
    add(r.channel_id, r.part_id, 'supplies')
    add(r.channel_id, r.plant_id, 'delivers_to')
for r in up.itertuples():
    add(r.supplier_id, r.upstream_supplier_id, 'depends_on', dependency_type=r.dependency_type, criticality=r.criticality,
        is_sole_source=bool(r.is_sole_source), confidence=r.confidence)
for r in al.itertuples():
    add(r.part_id, r.supplier_id, 'alt_sourced_from', plant_id=r.plant_id, qualification_status=r.qualification_status,
        qualification_lead_days=clean(r.qualification_lead_days))
for r in pp.drop_duplicates(['part_id', 'plant_id']).itertuples():
    add(r.part_id, r.plant_id, 'stocked_at', safety_stock_qty=clean(r.safety_stock_qty), reorder_point_qty=clean(r.reorder_point_qty))

deg = {n['id']: 0 for n in nodes}
for e in edges:
    deg[e['source']] += 1; deg[e['target']] += 1
for n in nodes:
    n['degree'] = deg[n['id']]

# ---------------------------------------------------------------- layout
pos = {}
_cache = os.path.join(OUT, 'data', 'nodes.csv')
if '--reuse-layout' in sys.argv and os.path.exists(_cache):
    _c = pd.read_csv(_cache, usecols=['id', 'x', 'y'])
    pos = {r.id: (float(r.x), float(r.y)) for r in _c.itertuples()}
elif DO_LAYOUT:
    # Entities (supplier, part) are laid out by how many channels they share; plants sit on an outer ring;
    # every channel is placed between its supplier, part and plant. This keeps the picture structured
    # instead of one hairball.
    import igraph as ig
    sp = ch.groupby(['supplier_id', 'part_id']).size().reset_index(name='w')
    ents = list(su.supplier_id) + list(pa.part_id)
    eidx = {e: i for i, e in enumerate(ents)}
    g = ig.Graph(n=len(ents), edges=[(eidx[a], eidx[b]) for a, b in zip(sp.supplier_id, sp.part_id)])
    lay = np.array(g.layout_drl(weights=list(sp.w.astype(float))).coords)
    lay = lay - np.median(lay, axis=0)
    lay = lay / (np.percentile(np.hypot(lay[:, 0], lay[:, 1]), 97) or 1) * 800.0
    for e, (x, y) in zip(ents, lay):
        pos[e] = (float(x), float(y))
    plist = list(pl.plant_id)
    for k, p in enumerate(plist):
        ang = 2 * math.pi * k / len(plist)
        pos[p] = (1000.0 * math.cos(ang), 1000.0 * math.sin(ang))
    rng = np.random.default_rng(7)
    for r in ch.itertuples():
        sx, sy = pos[r.supplier_id]; px, py = pos[r.part_id]; lx, ly = pos[r.plant_id]
        pos[r.channel_id] = (0.42 * sx + 0.42 * px + 0.16 * lx + rng.normal(0, 9), 0.42 * sy + 0.42 * py + 0.16 * ly + rng.normal(0, 9))
    pos = {k: (round(v[0], 2), round(v[1], 2)) for k, v in pos.items()}
else:
    rng = np.random.default_rng(0)
    for n in nodes:
        pos[n['id']] = (float(rng.uniform(-1000, 1000)), float(rng.uniform(-1000, 1000)))

COLOR = {'channel': (46, 125, 79), 'supplier': (47, 109, 181), 'part': (176, 122, 16), 'plant': (107, 79, 163)}
def size_of(n):
    if n['type'] == 'channel': return 2.0
    if n['type'] == 'plant': return 30.0
    return 4.0 + 2.2 * math.log1p(n['degree'])

# ---------------------------------------------------------------- flat tables
attr_cols = sorted({k for n in nodes for k in n['attrs']})
nd = pd.DataFrame([{**dict(id=n['id'], label=n['label'], type=n['type'], degree=n['degree'], x=pos[n['id']][0], y=pos[n['id']][1]),
                    **{k: n['attrs'].get(k, '') for k in attr_cols}} for n in nodes])
nd.to_csv(os.path.join(OUT, 'data', 'nodes.csv'), index=False)
eattr = sorted({k for e in edges for k in e['attrs']})
ed = pd.DataFrame([{**dict(source=e['source'], target=e['target'], relation=e['relation']), **{k: e['attrs'].get(k, '') for k in eattr}} for e in edges])
ed.to_csv(os.path.join(OUT, 'data', 'edges.csv'), index=False)

# ---------------------------------------------------------------- sample
def pick_sample():
    chp = ch.groupby('part_id').size()
    crit = set(pa.loc[pa.is_critical.astype(str).str.lower().isin(['true', '1']), 'part_id'])
    upsup = set(up.supplier_id) | set(up.upstream_supplier_id)
    best, best_score = None, None
    for p, c in chp.items():
        if p not in crit: continue
        sups = set(ch.loc[ch.part_id == p, 'supplier_id'])
        score = (-len(sups & upsup), abs(c - 26), p)   # prefer a part whose suppliers have tier-2 links
        if best_score is None or score < best_score:
            best, best_score = p, score
    return best
seed_part = pick_sample()
sc = ch[ch.part_id == seed_part]
keep = {seed_part} | set(sc.channel_id) | set(sc.supplier_id) | set(sc.plant_id)
extra = []
for s in sorted(set(sc.supplier_id)):                    # one more hop: other channels of each supplier (max 4)
    others = ch[(ch.supplier_id == s) & (ch.part_id != seed_part)].sort_values('channel_id').head(4)
    extra.append(others)
extra = pd.concat(extra)
keep |= set(extra.channel_id) | set(extra.part_id) | set(extra.plant_id)
keep |= set(up[up.supplier_id.isin(keep)].upstream_supplier_id)   # tier-2 suppliers the sampled suppliers depend on
sample_nodes = [n for n in nodes if n['id'] in keep]
sample_edges = [e for e in edges if e['source'] in keep and e['target'] in keep and e['relation'] != 'stocked_at']
# alt_sourced_from only repeats each channel's own part-supplier link in this world, so the sample leaves it out
sample_edges = [e for e in sample_edges if e['relation'] != 'alt_sourced_from']
sdeg = {n['id']: 0 for n in sample_nodes}
for e in sample_edges:
    sdeg[e['source']] += 1; sdeg[e['target']] += 1

# ---------------------------------------------------------------- GEXF
def to_nx(ns, es, dg, positions):
    G = nx.MultiDiGraph()
    for n in ns:
        r, g_, b = COLOR[n['type']]
        sx, sy = positions[n['id']]
        G.add_node(n['id'], label=n['label'], node_type=n['type'], degree=dg[n['id']],
                   **{k: (v if v != '' else '') for k, v in n['attrs'].items()},
                   viz={'color': {'r': r, 'g': g_, 'b': b, 'a': 1.0}, 'size': size_of({**n, 'degree': dg[n['id']]}),
                        'position': {'x': sx, 'y': sy, 'z': 0.0}})
    for e in es:
        G.add_edge(e['source'], e['target'], relation=e['relation'], **{k: v for k, v in e['attrs'].items() if v != ''})
    return G

nx.write_gexf(to_nx(nodes, edges, deg, pos), os.path.join(OUT, 'gephi', 'hades_v4_graph.gexf'), version='1.2draft')

# sample gets its own tidy layout
import igraph as ig
sidx = {n['id']: i for i, n in enumerate(sample_nodes)}
sg = ig.Graph(n=len(sample_nodes), edges=[(sidx[e['source']], sidx[e['target']]) for e in sample_edges])
sl = np.array(sg.layout_fruchterman_reingold(niter=800).coords)
sl = (sl - sl.mean(0)) / (np.abs(sl).max() or 1) * 500.0
spos = {n['id']: (round(float(x), 2), round(float(y), 2)) for n, (x, y) in zip(sample_nodes, sl)}
nx.write_gexf(to_nx(sample_nodes, sample_edges, sdeg, spos), os.path.join(OUT, 'gephi', 'hades_v4_sample.gexf'), version='1.2draft')

# ---------------------------------------------------------------- sigma data files
TYPES = ['channel', 'supplier', 'part', 'plant']
RELS = ['sourced_from', 'supplies', 'delivers_to', 'depends_on', 'alt_sourced_from', 'stocked_at']
def js_payload(ns, es, dg, positions, name):
    idx = {n['id']: i for i, n in enumerate(ns)}
    payload = dict(
        meta=dict(dataset=manifest.get('dataset_version', ''), seed=manifest.get('seed', ''),
                  note='HADES v4 generated world; graph as built by ml/data/loader.py', types=TYPES, relations=RELS,
                  counts={t: sum(1 for n in ns if n['type'] == t) for t in TYPES},
                  edge_counts={r: sum(1 for e in es if e['relation'] == r) for r in RELS}),
        nodes=[[n['id'], n['label'], TYPES.index(n['type']), positions[n['id']][0], positions[n['id']][1], dg[n['id']], n['attrs']] for n in ns],
        edges=[[idx[e['source']], idx[e['target']], RELS.index(e['relation'])] for e in es])
    return f'window.{name}=' + json.dumps(payload, separators=(',', ':'), default=str) + ';'
open(os.path.join(OUT, 'sigma', 'graph-data.js'), 'w').write(js_payload(nodes, edges, deg, pos, 'HADES_GRAPH'))
open(os.path.join(OUT, 'sample', 'sample-data.js'), 'w').write(js_payload(sample_nodes, sample_edges, sdeg, spos, 'HADES_GRAPH'))

# ---------------------------------------------------------------- Neo4j files
nd_dir = os.path.join(OUT, 'neo4j')
for t in TYPES:
    rows = [{'id:ID(' + t + ')': n['id'], 'name': n['label'], **n['attrs'], 'degree:int': n['degree']} for n in nodes if n['type'] == t]
    pd.DataFrame(rows).to_csv(os.path.join(nd_dir, f'nodes_{t}.csv'), index=False)
tmap = {n['id']: n['type'] for n in nodes}
for r in RELS:
    rows = [{':START_ID(' + tmap[e['source']] + ')': e['source'], ':END_ID(' + tmap[e['target']] + ')': e['target'], **e['attrs']} for e in edges if e['relation'] == r]
    pd.DataFrame(rows).to_csv(os.path.join(nd_dir, f'rels_{r}.csv'), index=False)

# ---------------------------------------------------------------- summary
summary = dict(seed_part=seed_part, nodes=len(nodes), edges=len(edges),
               node_counts={t: sum(1 for n in nodes if n['type'] == t) for t in TYPES},
               edge_counts={r: sum(1 for e in edges if e['relation'] == r) for r in RELS},
               sample_nodes=len(sample_nodes), sample_edges=len(sample_edges),
               sample_node_counts={t: sum(1 for n in sample_nodes if n['type'] == t) for t in TYPES})
json.dump(summary, open(os.path.join(OUT, 'data', 'summary.json'), 'w'), indent=1)
print(json.dumps(summary, indent=1))
