# HADES v4 – graph visualisation kit (`vis/`)

Four ways to look at the HADES v4 sourcing graph (generated world, seed 1002).

| Folder | What | Open with |
|---|---|---|
| `gephi/hades_v4_graph.gexf` (~28 MB) | Whole graph, positions + colours + sizes included | Gephi desktop, or Gephi Lite (lite.gephi.org → Open graph file) |
| `gephi/hades_v4_sample.gexf` (~0.3 MB) | The sample slice (below) | same |
| `sigma/index.html` | Whole graph in the browser (WebGL, sigma.js), filter by plant / supplier / part | Serve the folder: `cd sigma && python3 -m http.server 8000` → http://localhost:8000 |
| `sample/hades_v4_sample.html` (~0.4 MB) | Readable slice, draggable, single self-contained file | Double-click; can be e-mailed or hosted as is |
| `neo4j/` | CSVs + Docker kit for a Neo4j database | `cd neo4j && ./import.sh` (needs Docker) |
| `data/` | `nodes.csv`, `edges.csv`, `summary.json` | any tool |

## Graph contents (seed 1002)
- 17,119 nodes: 16,072 channels, 420 suppliers, 620 parts, 7 plants.
- 68,888 edges: `sourced_from` (channel→supplier) 16,072; `supplies` (channel→part) 16,072; `delivers_to` (channel→plant) 16,072; `depends_on` (supplier→supplier, tier-2 → tier-1) 260; `alt_sourced_from` (part→supplier) 16,072; `stocked_at` (part→plant) 4,340.
- Node colour = type; the full-graph pages can colour channels by plant.

## Sample slice
Critical part **P00217** and its 142 channels, their 45 suppliers (incl. upstream tier-2), 107 parts reached through those channels (a supplier's other channels are capped at 4), and 7 plants: 301 nodes, 453 edges. `stocked_at` and `alt_sourced_from` are left out of the sample.

## Gephi / Gephi Lite
1. Open the `.gexf`. Positions are pre-computed (DRL layout: suppliers/parts clustered, plants on a ring, channels at the centroid of their supplier and part).
2. Useful: Filters → Attributes (`type`, `plant_id`, `tier`, `category`, `is_critical`); Layout → ForceAtlas 2 (use "Prevent overlap" + "LinBlog" on the full graph) or Noverlap; Statistics → Average Degree, Modularity, PageRank, Betweenness (slow on 17k nodes; run on the sample or on a suppliers-only filter).
3. Edge attribute `relation` carries the relationship name; filter on it to hide the very large channel edges and keep `depends_on`.

## Full-graph page (`sigma/`)
Needs the local server above because it loads `vendor/` scripts. Left panel: search, node-type and relation toggles, plant / tier / category / critical filters, hover tooltip, click for details and neighbour chips. Edges are hidden by default except `depends_on`; hovering or selecting a node always shows its edges.

## Sample page
Same panel, all libraries and data inlined. Nodes are draggable; "Layout" runs ForceAtlas2 for a few seconds.

## Neo4j
```
cd neo4j
./import.sh        # bulk import into a fresh volume, starts the server, creates indexes
```
Browser: http://localhost:7474, user `neo4j`, password `hades-viewer-1` (set in `docker-compose.yml`). Queries to try: `neo4j/queries.md`. Labels `Channel/Supplier/Part/Plant`; relationship types are the upper-case names above.
**Status: written but not run** – there was no Docker in the build environment. If `import.sh` fails, the CSV headers follow the neo4j-admin import format and can be loaded with `LOAD CSV` instead.

## Rebuild
```
python3 build_vis.py <seed_dir> <out_dir>     # exports data, gephi, neo4j, sigma/sample data (flags: --no-layout, --reuse-layout)
python3 build_pages.py <out_dir>              # regenerates the two HTML pages from viewer_template.html
```
Needs networkx, igraph, numpy, pandas. `<seed_dir>` is `db/gen_v8/seed_1002`.

## Caveats
- Part count is 620 in seed 1002; the project report says 618 – check which is intended before quoting.
- `alt_sourced_from` rows are identical to the part–supplier pairs already implied by channels, so they add no information in this seed (kept for schema parity; hidden by default).
- Layout is a visual aid; distances have no quantitative meaning.
- Label this as the v4 data world (seed 1002) when presenting.
