# Example Cypher queries

Labels: `Channel`, `Supplier`, `Part`, `Plant`.
Relationships: `(Channel)-[:SOURCED_FROM]->(Supplier)`, `(Channel)-[:SUPPLIES]->(Part)`,
`(Channel)-[:DELIVERS_TO]->(Plant)`, `(Supplier)-[:DEPENDS_ON]->(Supplier)`,
`(Part)-[:STOCKED_AT]->(Plant)`, `(Part)-[:ALT_SOURCED_FROM]->(Supplier)`.

In the Neo4j Browser use the graph view for results that return nodes/paths.

## Sanity check
```cypher
MATCH (n) RETURN labels(n)[0] AS type, count(*) AS n ORDER BY type;
```
Expected: Channel 16072, Part 620, Plant 7, Supplier 420.

## Everything connected to one supplier (1 hop)
```cypher
MATCH p = (s:Supplier {id:'SUP00381'})-[*1]-(x) RETURN p LIMIT 300;
```

## A supplier's footprint: channels, parts, plants
```cypher
MATCH (s:Supplier {id:'SUP00381'})<-[:SOURCED_FROM]-(c:Channel)
MATCH (c)-[:SUPPLIES]->(p:Part)
MATCH (c)-[:DELIVERS_TO]->(pl:Plant)
RETURN s, c, p, pl LIMIT 200;
```

## Counts per plant for a supplier
```cypher
MATCH (s:Supplier {id:'SUP00381'})<-[:SOURCED_FROM]-(c)-[:DELIVERS_TO]->(pl:Plant)
RETURN pl.name AS plant, count(c) AS channels ORDER BY channels DESC;
```

## Tier-2 chain: who feeds this supplier, and who does it feed
```cypher
MATCH p = (up:Supplier)-[:DEPENDS_ON*1..2]->(s:Supplier {id:'SUP00028'}) RETURN p;
MATCH p = (s:Supplier {id:'SUP00028'})-[:DEPENDS_ON*1..2]->(down:Supplier) RETURN p;
```
(Direction of DEPENDS_ON is "depends on", i.e. start needs end.)

## Part exposure: every supplier and plant behind one part
```cypher
MATCH (p:Part {id:'P00217'})<-[:SUPPLIES]-(c:Channel)-[:SOURCED_FROM]->(s:Supplier)
OPTIONAL MATCH (s)-[:DEPENDS_ON]->(up:Supplier)
MATCH (c)-[:DELIVERS_TO]->(pl:Plant)
RETURN p, c, s, up, pl;
```

## Single points of failure: critical parts with exactly one supplier
```cypher
MATCH (p:Part)<-[:SUPPLIES]-(:Channel)-[:SOURCED_FROM]->(s:Supplier)
WHERE p.is_critical = 'True'
WITH p, collect(DISTINCT s) AS sups
WHERE size(sups) = 1
RETURN p.id, p.part_name, sups[0].id AS only_supplier;
```

## Blast radius: if this supplier fails, what is affected (incl. downstream via DEPENDS_ON)
```cypher
MATCH (s:Supplier {id:'SUP00028'})
OPTIONAL MATCH (d:Supplier)-[:DEPENDS_ON*0..2]->(s)
WITH collect(DISTINCT d) + [s] AS hit
UNWIND hit AS h
MATCH (h)<-[:SOURCED_FROM]-(c:Channel)-[:SUPPLIES]->(p:Part)
RETURN count(DISTINCT c) AS channels, count(DISTINCT p) AS parts;
```

## Busiest suppliers
```cypher
MATCH (s:Supplier) RETURN s.id, s.name, s.tier, s.degree ORDER BY s.degree DESC LIMIT 20;
```

## Suppliers shared across the most plants
```cypher
MATCH (s:Supplier)<-[:SOURCED_FROM]-(:Channel)-[:DELIVERS_TO]->(pl:Plant)
RETURN s.id, count(DISTINCT pl) AS plants ORDER BY plants DESC LIMIT 20;
```

## Plant neighbourhood (sampled)
```cypher
MATCH p = (pl:Plant {id:'PL01'})<-[:DELIVERS_TO]-(c:Channel)-[:SOURCED_FROM]->(s:Supplier)
RETURN p LIMIT 150;
```

Note: property values like `is_critical` were loaded as text ('True'/'False').
