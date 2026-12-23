"""Post-hoc archive measurements behind the paper's archive-anatomy, coverage and growth figures.

Zero LLM calls, CPU only. Needs the LongMemEval-V2 download and the compiled atomic stores:
    python archive_stats.py --research-root /path/to/research_repo --out archive_stats.json
Reports, per domain: the state-length distribution and the share of characters past the 6,000-char
prefix; what the denoiser removes; candidate windows -> exact dedup -> bigram gate, cumulatively per
trajectory; measured line and bigram coverage of the stored ui_units (the empirical check of
Theorem 1 on the frozen run); and how many gold answer strings are visible under prefix truncation.
"""
import sys,json,re,math,argparse,collections,statistics as st
ap=argparse.ArgumentParser(); ap.add_argument("--research-root",required=True); ap.add_argument("--out",default="archive_stats.json")
args=ap.parse_args(); R=args.research_root.rstrip("/")+"/"
sys.path.insert(0,R)
from ram_vnext.v2_bench import load_v2_small
from ram_vnext import v6_memcompile as M
from ram_vnext.v6_memcompile import _denoise_state_lines,_LINE_NO_RE,_BOUNDARY_ROLES,_route_key,_norm_sig
out={}
for dom in ("enterprise","web"):
    qs,tb=load_v2_small(R+"data/_downloads/longmemeval_v2",domains=(dom,),text_only=True)
    trajs=tb[dom]; o=out[dom]={}
    L=sorted(len(s.axtree) for t in trajs for s in t.states)
    o["n_states"]=len(L); o["len_q"]={p:L[int(p/100*(len(L)-1))] for p in (1,5,10,25,50,75,90,95,99,100)}
    o["frac_gt6000"]=sum(x>6000 for x in L)/len(L); o["mean_len"]=st.mean(L)
    o["frac_chars_past6000"]=sum(max(0,x-6000) for x in L)/sum(L)
    xs=[int(round(10**(3+i*(math.log10(330000)-3)/60))) for i in range(61)]+[6000]
    o["cdf"]=[(x, sum(v<=x for v in L)/len(L)) for x in sorted(set(xs))]
    o["lines_over_200"]=sum(len(re.sub(r"^\s*\[[\w-]+\]\s*","",ln.strip()))>200 for t in trajs for s in t.states for ln in s.axtree.splitlines())
    # gold answer-string visibility (phrase-type deterministic questions, all splits)
    nz=lambda x: re.sub(r"\s+"," ",re.sub(r"[^\w\s]"," ",x.casefold().replace("-"," ").replace("_"," "))).strip()
    full=" \n ".join(nz(s.axtree) for t in trajs for s in t.states)
    trunc=" \n ".join(nz(s.axtree[:6000]) for t in trajs for s in t.states)
    vis=[]
    for q in qs:
        if q.is_abstention or not q.eval_function.startswith("norm_phrase_set_match"): continue
        ph=[nz(p) for p in re.split(r"[,;]",q.answer) if nz(p)]
        if not ph: continue
        vis.append(dict(qid=q.qid,qtype=q.question_type,n_phrases=len(ph),full=all(p in full for p in ph),trunc=all(p in trunc for p in ph)))
    o["gold_vis"]=vis
    o["gold_vis_summary"]=dict(n=len(vis),in_archive=sum(v["full"] for v in vis),in_6k_prefix=sum(v["trunc"] for v in vis))
    # denoise accounting + coverage vs stored units
    store=json.load(open(R+f"outputs/ram_vnext_v6/{dom}/{dom}_v6_atomic.json"))
    units=store["units"] if "units" in store else store
    kinds=collections.Counter(u["kind"] for u in units); o["unit_kinds"]=dict(kinds)
    o["unit_chars_by_kind"]={k:sum(len(u["text"]) for u in units if u["kind"]==k) for k in kinds}
    norm=lambda s: re.sub(r"\s+"," ",_LINE_NO_RE.sub("",s)).strip().casefold()
    unit_lines=collections.defaultdict(set); unit_bg=collections.defaultdict(set)
    for u in units:
        if u["kind"]!="ui_unit": continue
        ls=[norm(x) for x in u["text"].split("\n")[1:]]
        unit_lines[u["route"]].update(ls); unit_bg[u["route"]].update(zip(ls,ls[1:]))
    raw_lines=kept=raw_chars=den_chars=0; trunc200=0
    uniq=set(); uniq_cov=set(); occ=occ_cov=0; ubg=set(); ubg_cov=set()
    # growth curve simulation
    seenL=collections.defaultdict(set); seenB=collections.defaultdict(set); sigs=set(); sigs_ln=set()
    cand=emit=emit_exact=emit_exact_ln=0; growth=[]; cum_raw=0; cum_emit_chars=0
    for ti,(tid,traj) in enumerate(sorted({t.traj_id:t for t in trajs}.items())):
        for s in traj.states:
            rk=_route_key(s.canonical_route or "")
            rl=s.axtree.splitlines(); raw_lines+=len(rl); raw_chars+=len(s.axtree); cum_raw+=len(s.axtree)
            cl=_denoise_state_lines(s.axtree,skip_chrome=True); kept+=len(cl); den_chars+=sum(len(x[2])+1 for x in cl)
            # 200-char cut detection
            ns=[norm(x[2]) for x in cl]
            for a in ns:
                occ+=1; uniq.add((rk,a))
                if a in unit_lines[rk]: occ_cov+=1; uniq_cov.add((rk,a))
            for bg in zip(ns,ns[1:]):
                ubg.add((rk,bg))
                if bg in unit_bg[rk]: ubg_cov.add((rk,bg))
            n=len(cl); pos=0
            while pos<n:
                end=min(n,pos+36)
                if end<n:
                    for look in range(max(pos+16,end-14),end):
                        if cl[look][1] in _BOUNDARY_ROLES: end=look; break
                ch=cl[pos:end]
                if not ch: break
                body="\n".join(x[2] for x in ch); cand+=1
                sig=_norm_sig(rk+"\n"+body)
                if body not in sigs_ln: sigs_ln.add(body); emit_exact_ln+=1   # exact incl. line numbers
                if sig not in sigs:
                    sigs.add(sig); emit_exact+=1
                    nn=[norm(x[2]) for x in ch]; bb=set(zip(nn,nn[1:]))
                    if any(a not in seenL[rk] for a in nn) or any(b not in seenB[rk] for b in bb):
                        seenL[rk].update(nn); seenB[rk].update(bb); emit+=1; cum_emit_chars+=min(2200,len(body)+120)
                if end>=n: break
                pos=max(pos+1,end-5)
        growth.append((ti+1,cum_raw,cand,emit_exact_ln,emit_exact,emit,cum_emit_chars))
    o.update(raw_lines=raw_lines,kept_lines=kept,raw_chars=raw_chars,den_chars=den_chars,
             cand=cand,emit_exact_with_lineno=emit_exact_ln,emit_exact=emit_exact,emit_bigram=emit,
             uniq_lines=len(uniq),uniq_lines_cov=len(uniq_cov),occ=occ,occ_cov=occ_cov,uniq_bg=len(ubg),uniq_bg_cov=len(ubg_cov),growth=growth)
    o["ui_text_capped_2200"]=sum(len(u["text"])>=2200 for u in units if u["kind"]=="ui_unit")
    o["n_routes"]=len(unit_lines)
    # raw removed categories
    # add store visibility for gold strings
    utext=" \n ".join(nz(u["text"]) for u in units)
    by={q.qid:q for q in qs}
    for v in vis:
        ph=[nz(p) for p in re.split(r"[,;]",by[v["qid"]].answer) if nz(p)]
        v["units"]=all(p in utext for p in ph)
    o["gold_vis_summary"]["in_compiled_units"]=sum(v["units"] for v in vis)
    print(dom,{k:v for k,v in o.items() if k not in("growth","cdf","gold_vis")},flush=True)
json.dump(out,open(args.out,"w"))
