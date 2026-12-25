"""Research prototype, not used by any bot: sampled simultaneous-move tree search on the Gen 8 net.

Kept as the starting point for the training idea in docs/search_gap_experiments_2026-12-25.md. No confirmed gain over
hydra_beam. Settings tested there: SGS(model=net, uni=1) and SGS(model=net, uni=1, sims=50, k=8, c_scale=1.0).
"""
import math,numpy as np,torch,torch.nn.functional as F
from galcon.gen8_mcts import GalconGen8BeamSearchAgent,_Action
from galcon.fast_sim_cpp import FastGalconCppSim
from galcon.gen8_model import (augment_gen8_batch,compute_dynamic_legal_targets,compute_gen8_sel_extra_batch,GEN8_MAX_FLEETS,GEN8_MAX_SUBORDERS,
  _extract_gen8_cpp_one,decode_gen8_suborders_to_orders,GEN8_OPENING_SWAP_T)
from galcon.gen8_train import _obs_slice_to_tensors,_make_ar_step_summary,_apply_sequential_deduction_batch
class N:
    __slots__=("h","tick","v","term","acts","lg","P","n","w","nn","ww","kids","enc","vis")
    def __init__(s,h): s.h=h; s.term=False; s.v=0.; s.acts=None; s.enc=[None,None]; s.kids={}; s.vis=0
class SGS(GalconGen8BeamSearchAgent):
    def __init__(s,*a,sims=14,k=4,root_k=None,c_scale=.5,c_visit=50.,gamma=.998,step=1,cpuct=1.25,temp=1.,alpha=.35,ptemp=1.,sym=False,seedx=0,vsharp=1.,interior_k=None,opp_first=False,uni=0,**kw):
        super().__init__(*a,**kw); s.sims,s.k,s.root_k,s.cs,s.cv,s.gam,s.stp,s.cp,s.temp,s.alpha,s.ptemp,s.sym,s.seedx=sims,k,root_k or k,c_scale,c_visit,gamma,step,cpuct,temp,alpha,ptemp,sym,seedx
        s.uni=uni; s.evals=0; s.ovr=0; s.calls=0
    def encode_rows(s,nodes,seats):
        """Encode (node,seat) pairs; caches (bt row, tok8, h_cls, h_ent) on nodes, returns values from each seat's view."""
        obs=s._extract([n.h for n in nodes],seats,[s.mir[p-1] for p in seats],s.mp,s.diag,s.spd); B=len(nodes)
        bt=_obs_slice_to_tensors(obs,np.arange(B),s.device)
        tok8,glob8,pair=augment_gen8_batch(bt["tok"],bt["coords"],bt["ftgt"],bt["glob"],bt["tok_mask"],bt["planet_mask"],bt["raw_ships"],bt["raw_x"],bt["raw_y"],bt["raw_p_rad"],bt["raw_p_ships"],bt["raw_p_own_sign"],bt["map_diag"],bt["fleet_speed"])
        hc,he=s.net.encode(tok8,pair,glob8,bt["tok_mask"]); v=s.net.decode_value_only(hc,he,bt["tok_mask"]).float().numpy(); s.evals+=B
        pack=(obs,bt,tok8,hc,he)
        for i,(n,p) in enumerate(zip(nodes,seats)): n.enc[p-1]=(pack,i)
        return v
    def sample(s,node,seat,K): return s.sample_many([(node,seat)],K)[0]
    def sample_many(s,req,K):
        """K joint actions for each (node,seat): row 0 greedy, the rest sampled. Returns [(unique actions, prior logits)]."""
        m=len(req); mp=s.mp; km=GEN8_MAX_SUBORDERS; E=[n.enc[p-1] for n,p in req]; fcs=[int(pk[0]["f_cnts"][i]) for pk,i in E]; T=mp+max(fcs); R=m*K; it=1./s.temp; net=s.net
        def row(x,i,W):
            y=x[i:i+1]
            if y.dim()>1 and y.shape[1]==W and W!=mp:
                y=y[:, :T]
                if y.shape[1]<T: y=torch.cat([y,torch.full((1,T-y.shape[1],*y.shape[2:]),0,dtype=y.dtype)],1)
            return y
        def gather(f): return torch.cat([row(f(pk),i,pk[4].shape[1]) for pk,i in E]).repeat_interleave(K,0)
        b={k:gather(lambda pk,k=k:pk[1][k]) for k in E[0][0][1]}; t8,hc,he=gather(lambda pk:pk[2]),gather(lambda pk:pk[3]),gather(lambda pk:pk[4])
        rem=b["raw_ships"].clone(); own=b["raw_p_own_sign"]; init=(rem[:,:mp]*(own>.5).float()).sum(1).clamp(min=1.)
        ut=torch.zeros((R,mp),dtype=torch.bool); uf=torch.zeros((R,T),dtype=torch.bool); com=torch.zeros((R,mp)); osm=torch.exp(-b["glob"][:,0]*6.)
        kc=torch.where(b["glob"][:,1]>.5,s.opening_k_max,s.midgame_k_max)
        g=torch.zeros(R,dtype=torch.bool); g[::K]=True; alive=torch.ones(R,dtype=torch.bool); lp=torch.zeros(R)
        own_h=net.sel_own_proj(he); acts=[_Action(km,mp,GEN8_MAX_FLEETS) for _ in range(R)]
        for r,x in enumerate(acts):
            fc=fcs[r//K]; pk,i=E[r//K]
            if fc>0: x.fids[:fc]=pk[0]["f_ids"][i,:fc]
            x.fcnt=fc
        for k in range(int(kc.max())):
            lt=compute_dynamic_legal_targets(b["planet_mask"],b["sel_mask"],rem,ut,uf,b["ftgt"],mp); can=alive&lt.any(-1)&(k<kc)
            ck=net.make_step_cls(hc,k,_make_ar_step_summary(rem,own,init,com,lt,osm,mp))
            gl,tl=net.decode_gate_and_target(ck,he,b["planet_mask"],lt,k,committed_to_tgt=com,used_tgt=ut)
            act=can&torch.where(g,torch.sigmoid(gl)>=s.gate_threshold,torch.rand(R,generator=s.G)<torch.sigmoid(gl*it))
            lp+=torch.where(can,torch.where(act,F.logsigmoid(gl),F.logsigmoid(-gl)),torch.zeros(R)); alive=act
            if not bool(act.any()): break
            a=act.nonzero().squeeze(-1); r=torch.arange(len(a)); ga=g[a]; ta=tl[a]; ls=F.log_softmax(ta*it,-1)
            ts=torch.where(ga,ta.argmax(-1),torch.multinomial(ls.exp(),1,generator=s.G).squeeze(-1)); lp[a]+=F.log_softmax(ta,-1)[r,ts]
            xa,leg=compute_gen8_sel_extra_batch(ts,rem[a],b["raw_ships"][a],b["raw_x"][a],b["raw_y"][a],b["raw_p_rad"][a],b["raw_p_ships"][a],own[a],b["ftgt"][a],b["sel_mask"][a],uf[a],t8[a],com[a],b["map_diag"][a],b["fleet_speed"][a],mp)
            hl=leg.any(-1); pl,sl=net.decode_sources(ck[a],he[a],ts,xa,leg,mp,h_own=own_h[a]); pls=F.log_softmax(pl*it,-1)
            pr=torch.where(ga,pl.argmax(-1),torch.multinomial(pls.exp(),1,generator=s.G).squeeze(-1))
            sm=leg.clone(); sm[r,pr]=False; sp=torch.sigmoid(sl); thr=torch.full((T,),s.sel_threshold); thr[mp:]=s.redir_threshold
            sb=sm&torch.where(ga[:,None],sp>=thr,torch.rand(sl.shape,generator=s.G)<torch.sigmoid(sl*it))
            slp=(torch.where(sb,F.logsigmoid(sl),F.logsigmoid(-sl))*sm).sum(-1)/sm.sum(-1).clamp(min=1); sb[r,pr]=hl
            pc=net.decode_pct(ck[a],he[a],ts,pr,xa); pcs=F.log_softmax(pc*it,-1); pb=torch.where(ga,pc.argmax(-1),torch.multinomial(pcs.exp(),1,generator=s.G).squeeze(-1))
            hs=sb[:,:mp].any(-1); lp[a]+=s.alpha*(F.log_softmax(pl,-1)[r,pr]+slp+F.log_softmax(pc,-1)[r,pb]*hs)
            al,hn,tn,pn,sn=a.tolist(),hl.tolist(),ts.tolist(),pb.tolist(),sb.numpy()
            for j,x in enumerate(al):
                if hn[j]: acts[x].tgt[k]=tn[j]; acts[x].pct[k]=pn[j]; acts[x].sel[k,:T]=sn[j]
            _apply_sequential_deduction_batch(rem,ut,uf,com,a,ts,pb,sb,max_p=mp)
        out=[]; lp=lp.tolist()
        for q in range(m):
            U=[];L=[];cnt=[];seen={}
            for x in range(q*K,q*K+K):
                sg=acts[x].sig()
                if sg in seen: cnt[seen[sg]]+=1; continue
                seen[sg]=len(U); cnt.append(1); U.append(acts[x]); L.append(lp[x]/s.ptemp)
            L=np.log(np.array(cnt,float)) if s.uni else np.array(L); L-=L.max(); L-=math.log(np.exp(L).sum()); out.append((U,L))
        return out
    def expand(s,nodes):
        miss=[(n,p) for n in nodes for p in(1,2) if n.enc[p-1] is None]
        if miss: s.encode_rows([m[0] for m in miss],[m[1] for m in miss])
        root=len(nodes)==1 and nodes[0] is s.root
        if root and s.root_k!=s.k: Z=[s.sample(nodes[0],s.me,s.root_k),s.sample(nodes[0],3-s.me,s.k)]
        else: Z=s.sample_many([(n,p) for n in nodes for p in(s.me,3-s.me)],s.k)
        for q,n in enumerate(nodes):
            (A,La),(B,Lb)=Z[2*q],Z[2*q+1]; n.acts=(A,B); n.lg=(La,Lb); n.P=(np.exp(La),np.exp(Lb)); a,b=len(A),len(B)
            n.n=np.zeros(a); n.w=np.zeros(a); n.nn=np.zeros((a,b)); n.ww=np.zeros((a,b)); n.enc=[None,None]
    @staticmethod
    def puct(P,n,w,sgn,c):
        m=n>0; q=np.where(m,sgn*w/np.maximum(n,1),0.); fpu=(q[m].sum()-1.)/(m.sum()+1); q=np.where(m,q,fpu)
        return int(np.argmax(q+c*P*math.sqrt(max(n.sum(),0.))/(1.+n)+1e-9*P))
    def sims_batch(s,firsts):
        """One simulation per given root action, walked level by level so expansions and leaf values are batched."""
        new=[]; S=[[s.root,f,[],None] for f in firsts]; live=S
        while live:
            nxt=[]; mk=[]
            for z in live:
                x,i=z[0],z[1]
                if i is None: i=s.puct(x.P[0],x.n,x.w,1.,s.cp)
                j=s.puct(x.P[1],x.nn[i],x.ww[i],-1.,s.cp); x.n[i]+=1; x.nn[i,j]+=1; x.w[i]-=1; z[2].append((x,i,j)); c=x.kids.get((i,j))
                if c is None: c=x.kids[(i,j)]=N(x.h.clone()); mk.append((c,x.acts[0][i],x.acts[1][j])); z[3]=c
                elif c.term or c.vis==0: z[3]=c
                else: z[0],z[1]=c,None; nxt.append(z)
            if mk:
                s._step_handles_inplace([q[0].h for q in mk],[q[1] for q in mk],[q[2] for q in mk],s.mp,s.me,s.stp)
                for c,_,_ in mk:
                    _,dn,win=s._read_meta(c.h)
                    if dn: c.term=True; c.v=1. if win==s.me else 0. if win==0 else -1.
                    else: new.append(c)
            need=[]; [need.append(z[0]) for z in nxt if z[0].acts is None and z[0] not in need]
            if need: s.expand(need)
            live=nxt
        paths=[(z[2],z[3]) for z in S]
        if new:
            if s.sym:
                v=s.encode_rows(new*2,[s.me]*len(new)+[3-s.me]*len(new)); m=len(new); v=(v[:m]-v[m:])/2
            else: v=s.encode_rows(new,[s.me]*len(new))
            for c,q in zip(new,v): c.v=float(q); c.vis=1
        for path,c in paths:
            v=c.v
            for x,i,j in reversed(path): v*=s.gam; x.w[i]+=1+v; x.ww[i,j]+=v
    def close(s,n):
        st=[n]
        while st:
            x=st.pop(); st.extend(x.kids.values()); x.h.close()
    @torch.no_grad()
    def act(s,sim,player):
        s.net=s.active_model(sim); s.me=player; s.mir=(s._get_mirror(sim,1),s._get_mirror(sim,2)); s.diag=float(math.hypot(sim.width,sim.height)); s.spd=float(sim.fleet_speed)
        if not any(p.owner==player for p in sim.planets.values()) and not any(f.owner==player for f in sim.fleets.values()): return []
        s.mp=len(sim.planets); s.G=torch.Generator(); s.G.manual_seed((int(sim.tick)*1000003+int(sum(p.ships for p in sim.planets.values())*100)*7+player+s.seedx)&0x7fffffff)
        s.root=R=N(FastGalconCppSim.from_sim(sim))
        try:
            s.expand([R]); A=R.acts[0]; m=len(A); pick=0; s.calls+=1
            if m>1:
                act=list(range(m)); left=s.sims; ph=max(1,math.ceil(math.log2(m)))
                score=lambda i:R.lg[0][i]+(s.cv+R.n.max())*s.cs*(R.w[i]/R.n[i] if R.n[i]>0 else -1.)
                for f in range(ph):
                    per=max(1,left//((ph-f)*len(act)))
                    for _ in range(per):
                        if left<=0: break
                        q=act[:left]; left-=len(q); s.sims_batch(q)
                    act=sorted(act,key=lambda i:-score(i))
                    act=act[:max(1,(len(act)+1)//2)] if f<ph-1 else act[:1]
                pick=act[0]
            s.ovr+=pick!=0; s.last=(R.n.copy(),R.w/np.maximum(R.n,1),R.lg[0],pick)
            a=A[pick]; enc=_extract_gen8_cpp_one(sim,player,*s.mir[player-1]); T=s.mp+a.fcnt
            return decode_gen8_suborders_to_orders(sim,enc,[(int(a.tgt[k]),int(a.pct[k]),a.sel[k,:T].astype(bool)) for k in range(len(a.tgt)) if a.tgt[k]>=0])
        finally: s.close(R); s.root=None
