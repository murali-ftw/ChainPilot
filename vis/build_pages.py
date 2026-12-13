#!/usr/bin/env python3
"""Assemble the two browser viewers from viewer_template.html and the exported data.
  sigma/index.html            whole graph (loads vendor/*.js and graph-data.js next to it)
  sample/hades_v4_sample.html one self-contained file: libraries and sample data inlined
Usage: python build_pages.py VIS_DIR [LIB_DIR]   (default LIB_DIR = VIS_DIR/sigma/vendor, which holds sigma, graphology, graphology-library)"""
import sys, os, json, shutil
V = sys.argv[1]
L = sys.argv[2] if len(sys.argv) > 2 else os.path.join(V, 'sigma', 'vendor')
T = open(os.path.join(V, 'viewer_template.html'), encoding='utf-8').read()
libs = {'__LIB_GRAPHOLOGY__': 'graphology.umd.min.js', '__LIB_GRAPHOLOGY_LIBRARY__': 'graphology-library.min.js', '__LIB_SIGMA__': 'sigma.min.js'}
rels_sample = ['sourced_from', 'supplies', 'delivers_to', 'depends_on']
rels_full = ['depends_on']
os.makedirs(os.path.join(V, 'sigma', 'vendor'), exist_ok=True); os.makedirs(os.path.join(V, 'sample'), exist_ok=True)
for f in libs.values():
    if os.path.abspath(L) != os.path.abspath(os.path.join(V, 'sigma', 'vendor')):
        shutil.copy(os.path.join(L, f), os.path.join(V, 'sigma', 'vendor', f))

# whole graph: external scripts
h = T.replace('__TITLE__', 'HADES v4 supply network – whole graph')
for ph, f in libs.items():
    h = h.replace('<script>' + ph + '</script>', '<script src="vendor/' + f + '"></script>')
h = h.replace('<script>__DATA__</script>', '<script src="graph-data.js"></script>')
h = h.replace('__LAYOUT_BUTTON__', '').replace('__DRAG_HINT__', ' · click a node to focus it')
h = h.replace('__CONFIG__', json.dumps(dict(drag=False, layoutButton=False, defaultRels=rels_full)))
open(os.path.join(V, 'sigma', 'index.html'), 'w', encoding='utf-8').write(h)

# sample: everything inline
s = T.replace('__TITLE__', 'HADES v4 supply network – sample view')
for ph, f in libs.items():
    s = s.replace(ph, open(os.path.join(L, f), encoding='utf-8').read().replace('</script>', '<\\/script>'))
s = s.replace('__DATA__', open(os.path.join(V, 'sample', 'sample-data.js'), encoding='utf-8').read())
s = s.replace('__LAYOUT_BUTTON__', '<button id="bLayout" class="primary">Re-run layout</button>').replace('__DRAG_HINT__', ' · drag a node to move it')
s = s.replace('__CONFIG__', json.dumps(dict(drag=True, layoutButton=True, defaultRels=rels_sample)))
open(os.path.join(V, 'sample', 'hades_v4_sample.html'), 'w', encoding='utf-8').write(s)
print('ok')
