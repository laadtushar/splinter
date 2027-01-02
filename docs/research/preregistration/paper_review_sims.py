"""Simulations behind the dagger-marked figures in paper-draft.md (2027-01-02).

Reuses the plan's own simulators, reads no data and changes no decision rule.
Run: python paper_review_sims.py (needs numpy and scipy).
"""
import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode=True
import numpy as np, power, power_h5, power_amendment2k as k2, power_amendment1g as g
from scipy import stats
R=np.random.default_rng(20270102); N=20000
def accs(p,k,n,shared,inter,si=.5,nsim=N,drop=0):
    """marginal accuracy p; shared: rater effect (array) common to arms; inter: rater-by-arm SD"""
    sr=shared[1]; b=power.beta0_for(p,math.sqrt(sr**2+inter**2+si**2))
    z=b+shared[0]+R.normal(0,inter,(nsim,k,1))+R.normal(0,si,(nsim,k,n))
    return 1/(1+np.exp(-z))
def sh(sd,k): return (R.normal(0,sd,(N,k,1)),sd)
def h1(pa,pt,k,n,sd,inter):
    s=sh(sd,k); a=(R.random((N,k,n))<accs(pa,k,n,s,inter)).mean(2); t=(R.random((N,k,n))<accs(pt,k,n,s,inter)).mean(2)
    r=stats.ttest_rel(a,t,axis=1); return [float(np.mean((r.pvalue<2*x)&(r.statistic>0))) for x in (.05,.0125)]
print("S1 H1 power [.05,.0125]: the study's simulator has independent rater effects per arm (= rater-by-arm SD .35, no shared intercept)")
for lab,sd,i in (("as coded: shared 0, by-arm .35",0,.35),("as the text reads: shared .35, by-arm 0",.35,0),("by-arm .50",.35,.5),("by-arm .70",.35,.7)):
    print(" ",lab,{(c):h1(c[0],c[1],9,50,sd,i) for c in ((.75,.60),(.70,.60))})
print(" fewer raters, as coded, .75 vs .60:",{k:h1(.75,.60,k,50,0,.35) for k in (5,6,7,8,9)})
print(" trials for .80 at .0125, k=9:",{n:h1(.75,.60,9,n,0,.35)[1] for n in (50,60,70,80,100,120)})
print("S1b H1 type I, both .70:",{(k,i):h1(.70,.70,k,50,.35,i) for k in (5,9) for i in (.35,.7)})
print("S2 H1 false positives, truth equal, when a share d of A3 trials (ones a rater would always detect) is dropped after generation")
for d in (0,.03,.05,.10,.15):
    k,n=9,50; s=sh(0,k); base=.70
    a=(R.random((N,k,n))<accs(base,k,n,s,.35)).mean(2)
    lost=R.random((N,k,n))<d; rest=(base-d)/(1-d)   # all-trial accuracy is base: lost trials at 1, others at rest
    y=R.random((N,k,n))<accs(rest,k,n,s,.35)
    t=np.where(lost,0,y).sum(2)/np.maximum((~lost).sum(2),1); r=stats.ttest_rel(a,t,axis=1)
    t2=np.where(lost,1,y).mean(2); r2=stats.ttest_rel(a,t2,axis=1)
    print(f"  d={d}: A3 as analysed {rest:.3f} vs all trials {base}; pass .05 {np.mean((r.pvalue<.1)&(r.statistic>0)):.3f} .0125 {np.mean((r.pvalue<.025)&(r.statistic>0)):.3f}; lost counted as detected .05 {np.mean((r2.pvalue<.1)&(r2.statistic>0)):.3f}")
print("S3 H5 ratio = q/1 + (1-r)/(2r), q=agreement on stable items")
for r in (.75,.8,.85,.9): print(f"  retest {r}: coin {.5/r:.3f}; perfect {(1+r)/(2*r):.3f}; q at bar .75: {.75-(1-r)/(2*r):.3f}; raw accuracy at bar {.75*r:.3f}; chance-corrected on stable {(.75-(1-r)/(2*r)-.5)/.5:.2f}")
power_h5.B=4000
def h5(r,q,a0,maj,sets=3000,n=200):
    rng=np.random.default_rng([7,int(r*1000),int(q*1000),int(a0*100),int(maj*100)])
    D=rng.multinomial(n,[r*q,r*(1-q),1-r],size=sets); out=np.zeros((3,2)); c={}
    for h,m,u in D.tolist():
        if (h,m,u) not in c: c[h,m,u]=power_h5.p_values(h,m,u,np.random.default_rng([1,h,m,u]))[2]
        p=c[h,m,u]; ps=[]
        for acc in (a0,maj):
            b=rng.binomial(h,1-acc); cc=rng.binomial(m,acc); ps.append(stats.binom.sf(b-1,b+cc,.5))
        for j,al in enumerate((.05,.0125)):
            ok=p<al; out[0,j]+=ok; out[1,j]+=ok and (h+m)>=.75*n; out[2,j]+=ok and (h+m)>=.75*n and max(ps)<al
    return (out/sets).round(3).tolist()
print("S3b H5 pass share [.05,.0125] for: own test; + retest gate; + H5b (A0 and majority comparators), ratio .875")
for r in (.85,.80,.78,.75):
    q=.875-(1-r)/(2*r)
    for a0,maj in ((.5,.5),(.55,.55),(.60,.55),(.65,.60)): print(f"  retest {r} q {q:.3f} A0 {a0} majority {maj}:",h5(r,q,a0,maj))
print("S4 H2a: claims the extractor never lists. True rate over ALL claims, 20% missed, miss set has rate x; judge perfect, 700 listed claims, deff 1.3 -> 540")
from scipy.stats import beta,binom
def pw(p,n,al):
    k=-1
    while beta.ppf(1-al,k+2,n-k-1)<=.05: k+=1
    return float(binom.cdf(k,n,p))
for tr in (.05,.06,.08):
    for x in (tr,2*tr,3*tr):
        seen=(tr-.2*x)/.8; print(f"  true {tr}, missed-claim rate {x:.2f}: listed rate {seen:.4f}, pass .05 {pw(seen,540,.05):.3f} .0125 {pw(seen,540,.0125):.3f}")
print("  P(gate recall>=.80 passes) by true recall, human claims 100/300 :",{t:[round(float(binom.sf(math.ceil(.8*n)-1,n,t)),3) for n in (100,300)] for t in (.70,.75,.78,.80)})
print("S5 A0o (30 trials) minus A3 (50): 95% paired-t interval, 9 raters")
for pa,pt in ((.60,.60),(.70,.60),(.75,.60),(.80,.60)):
    s=sh(0,9); a=(R.random((N,9,30))<accs(pa,9,30,s,.35)).mean(2); t=(R.random((N,9,50))<accs(pt,9,50,s,.35)).mean(2); d=a-t
    hw=stats.t.ppf(.975,8)*d.std(1,ddof=1)/3; print(f"  {pa} vs {pt}: mean half-width {hw.mean():.3f}; lower limit above 0 in {np.mean(d.mean(1)-hw>0):.3f}")
print("S6 H1b TOST, 9x50, pass share at alpha .05 and at the secondary family's first step .05/17")
for p in (.5,.52,.55):
    s=sh(0,9); a=(R.random((N,9,50))<accs(p,9,50,s,.35)).mean(2); m=a.mean(1); se=a.std(1,ddof=1)/3
    print(" ",p,[round(float(np.mean((m-.4>stats.t.ppf(1-al,8)*se)&(.6-m>stats.t.ppf(1-al,8)*se))),3) for al in (.05,.05/17)])
print("S7 H3a McNemar one-sided, 320 items; power by gap and A1 success .5/.7, rho .3")
for a1 in (.5,.7): print("  A1",a1,{d:[round(g.power(320,a1,d,.3,al),2) for al in (.05,.0125)] for d in (.05,.08,.10,.15)})
def mcn(cl,icc,bias=0,p=.6,sims=N):
    """two arms, same success p; 200 items in clusters of cl, 120 single; item-pair difference shares a cluster effect in each arm"""
    def arm():
        out=[]
        for tot,c in ((200,cl),(120,1)):
            m=tot//c
            if c==1 or icc==0: pr=np.full((sims,m,1),p)
            else: f=(1-icc)/icc; pr=R.beta(p*f,(1-p)*f,(sims,m,1))
            out.append((R.random((sims,m,c))<pr).reshape(sims,-1))
        return np.concatenate(out,1)
    a,b=arm(),arm(); a=a|(R.random(a.shape)<bias)
    x=(a&~b).sum(1); y=(b&~a).sum(1); pv=stats.binom.sf(x-1,x+y,.5); return [round(float(np.mean(pv<al)),3) for al in (.05,.0125)]
print("  type I, Owner-written items in clusters (size,icc):",{(c,i):mcn(c,i) for c,i in ((1,0),(2,.3),(4,.3),(4,.6))})
print("  labeller credits a share b of the Twin's failures as successes, no true difference:",{b:mcn(1,0,b) for b in (0,.05,.10,.15,.2)})
print("S8 H4 pooled, 20 pairs, 9 raters, one-sided t:",end=" ")
for p in (.55,.60,.65):
    s=sh(0,9); a=(R.random((N,9,20))<accs(p,9,20,s,.35)).mean(2); r=stats.ttest_1samp(a,.5,axis=1); print(p,[round(float(np.mean((r.pvalue<2*al)&(r.statistic>0))),3) for al in (.05,.05/17)],end="; ")
print()
