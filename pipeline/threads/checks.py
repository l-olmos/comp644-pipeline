"""Post-hoc checks for thread_links.py: C scoring consistency, top-5 composition, personal-only control, random."""
import sys, numpy as np
if len(sys.argv) < 3:
    raise SystemExit("usage: python checks.py DATA.json CACHE_DIR")
import thread_links as T
from pathlib import Path
from chatscale.data import GENERIC_PREFIXES
pool=T.load_pool([sys.argv[1]]); cache=T.EmbedCache(Path(sys.argv[2]),"BAAI/bge-small-en-v1.5-c2000")
H=T.build_all(pool,pool.questions,T.SIZES,0,"shared")
needed=sorted({k for h in H.values() for k in h[100000]})
st=T.Store(pool,needed,cache); del cache
ms=[q for q in pool.questions if q.qtype=="multi-session"]
order=T.filler_order(pool,ms[0],0,"shared")
size=100000
L=max(len(H[q.qid][size])-len(q.evidence_keys) for q in ms); filler=order[:L]
blk=T.Block(st,filler)
gen=np.array([k.lower().startswith(GENERIC_PREFIXES) for k in filler])
print("100K filler sessions:",L,"generic share",gen.mean().round(3))
# 1. C consistency
q=ms[0]; seed=q.evidence_keys[0]; S=st.user_vec[seed]
a=blk.pair_scores(S)[:50]; b=T.seed_pair_scores_vs_sessions(st,S,filler[:50])
print("C block vs direct max abs diff:",float(np.nanmax(np.abs(np.where(np.isfinite(a),a,0)-np.where(np.isfinite(b),b,0)))))
# 2. top-5 composition for C and B, and personal-only control
comp={"C":np.zeros(3),"B":np.zeros(3)}; ctrl={"C":[],"B":[]}
rng=np.random.default_rng(0); randr=[]
for q in ms:
    ev=q.evidence_keys; nf=len(H[q.qid][size])-len(ev)
    g=gen[:nf]
    for seed in ev:
        others=[k for k in ev if k!=seed]
        for m in ["C","B"]:
            if m=="C":
                fs=blk.pair_scores(st.user_vec[seed])[:nf]; ts=T.seed_pair_scores_vs_sessions(st,st.user_vec[seed],others)
            else:
                fs=blk.B[:nf]@st.cent_user[seed]; ts=np.array([st.cent_user[k]@st.cent_user[seed] for k in others])
            allsc=np.concatenate([ts,fs]); lab=np.concatenate([np.zeros(len(ts),int),np.where(g,2,1)])
            top=np.argsort(-allsc)[:5]
            for t in top: comp[m][lab[t]]+=1
            # personal-only control: drop generic filler
            fsp=fs[~g]
            ranks=[int(np.sum(fsp>=t))+int(np.sum(np.delete(ts,j)>t))+1 for j,t in enumerate(ts)]
            ctrl[m].append((q.qid,np.mean(np.array(ranks)<=5)))
        # random scores sanity
        fr=rng.random(nf); tr=rng.random(len(others))
        randr.append(np.mean([int(np.sum(fr>=t))+int(np.sum(np.delete(tr,j)>t))+1<=5 for j,t in enumerate(tr)]))
for m in comp: print(m,"top-5 slots: target / personal filler / generic filler =",(comp[m]/comp[m].sum()).round(3))
for m in ctrl:
    d={}
    for qid,v in ctrl[m]: d.setdefault(qid,[]).append(v)
    print(m,"Link R@5 with generic filler removed (personal sessions only):",round(np.mean([np.mean(v) for v in d.values()]),3))
print("random scores R@5:",round(float(np.mean(randr)),4))
