#!/usr/bin/env bash
# Bulk-load the HADES v4 graph into a fresh Neo4j 5 database, then start the server.
# Needs Docker. Run from this folder:  ./import.sh
set -euo pipefail
cd "$(dirname "$0")"
IMG=neo4j:5.26-community

docker compose down 2>/dev/null || true
docker volume rm hades_neo4j_data 2>/dev/null || true
docker volume create hades_neo4j_data >/dev/null

docker run --rm \
  -v hades_neo4j_data:/data \
  -v "$PWD":/import:ro \
  "$IMG" neo4j-admin database import full neo4j \
    --overwrite-destination \
    --nodes=Channel=/import/nodes_channel.csv \
    --nodes=Supplier=/import/nodes_supplier.csv \
    --nodes=Part=/import/nodes_part.csv \
    --nodes=Plant=/import/nodes_plant.csv \
    --relationships=SOURCED_FROM=/import/rels_sourced_from.csv \
    --relationships=SUPPLIES=/import/rels_supplies.csv \
    --relationships=DELIVERS_TO=/import/rels_delivers_to.csv \
    --relationships=DEPENDS_ON=/import/rels_depends_on.csv \
    --relationships=ALT_SOURCED_FROM=/import/rels_alt_sourced_from.csv \
    --relationships=STOCKED_AT=/import/rels_stocked_at.csv

docker compose up -d
echo "Waiting for Neo4j..."
for i in $(seq 1 40); do
  if docker exec hades-neo4j cypher-shell -u neo4j -p hades-viewer-1 "RETURN 1" >/dev/null 2>&1; then break; fi
  sleep 3
done

# the import already uses the CSV ids; these indexes make lookups by id/name instant
docker exec hades-neo4j cypher-shell -u neo4j -p hades-viewer-1 "
CREATE INDEX channel_id IF NOT EXISTS FOR (n:Channel) ON (n.id);
CREATE INDEX supplier_id IF NOT EXISTS FOR (n:Supplier) ON (n.id);
CREATE INDEX part_id IF NOT EXISTS FOR (n:Part) ON (n.id);
CREATE INDEX plant_id IF NOT EXISTS FOR (n:Plant) ON (n.id);
"
echo "Done. Open http://localhost:7474  (user neo4j / password hades-viewer-1)"
echo "Sanity check: MATCH (n) RETURN labels(n)[0] AS type, count(*) ORDER BY type;"
