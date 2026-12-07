"""Probe (negative result, 2026-12-07): core transplant with corner-lattice refill. See docs/research-notes.md."""
import math
import sys
import time

import numpy as np

from sqpack.construct.diagonal_band import _corner_lattice
from sqpack.core import geometry
from sqpack.core.packing import Packing
from sqpack.store.best_store import BestStore

GAP=1e-12
s=BestStore()
def fill(core, side, mode):
    placed=core
    for corner in ("BL","TR","TL","BR"):
        cand=_corner_lattice(side,corner,GAP)
        if mode=='voronoi':
            cx={'BL':(0,0),'TR':(side,side),'TL':(0,side),'BR':(side,0)}
            d=np.stack([(cand.x-a)**2+(cand.y-b)**2 for a,b in cx.values()],1)
            own=np.array(list(cx)).take(d.argmin(1))==corner
            cand=cand.subset(own)
        if cand.n==0: continue
        allp=Packing.concat([placed,cand]); c=allp.corners()
        pairs=geometry.candidate_pairs(c,pad=GAP); ok=np.ones(cand.n,bool)
        if pairs.shape[0]:
            ov=geometry.pair_min_overlap(c,allp.theta,pairs); nb=placed.n
            for a,b in pairs[ov>-GAP/2]:
                if b>=nb: ok[b-nb]=False
                if a>=nb: ok[a-nb]=False
        placed=Packing.concat([placed,cand.subset(ok)])
    return placed
for dn in [int(a) for a in sys.argv[1:]]:
    t0=time.time(); d=s.packing(dn).canonical(); Ld=d.side()
    tilt=np.abs(np.mod(d.theta,math.pi/2))>1e-9
    core=d.subset(tilt)
    # sanity: refill at the donor's own side
    found={}
    for mode in ('voronoi','none'):
        for anchor in ('BL','centre'):
            for L in np.arange(Ld-0.05, Ld+1.01, 0.005):
                c=core if anchor=='BL' else core.translated((L-Ld)/2,(L-Ld)/2)
                p=fill(c,L,mode)
                if p.n>1000: continue
                if L < s.side(p.n)-1e-9 and L<found.get(p.n,(9e9,))[0]: found[p.n]=(L,mode,anchor)
    self_n=fill(core,Ld+3e-12,'voronoi').n
    gain=sum((s.side(k)-v[0])/math.sqrt(k) for k,v in found.items())
    print(f"donor n={dn} side={Ld:.4f} core={core.n} refill@own side={self_n}  improvements: {len(found)} gain={gain:.4f} {sorted(found)[:8]} ({time.time()-t0:.0f}s)",flush=True)
