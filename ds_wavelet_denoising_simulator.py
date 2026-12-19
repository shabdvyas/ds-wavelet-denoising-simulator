#!/usr/bin/env python3
"""Haar wavelet denoising simulator: multi-level decomposition, thresholding and reconstruction of a noisy signal."""
import math, random
random.seed(42)

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def variance(xs):
    m=mean(xs); return sum((x-m)**2 for x in xs)/len(xs) if xs else 0.0
def std(xs): return math.sqrt(variance(xs))
def rmse(a,b): return math.sqrt(mean([(x-y)**2 for x,y in zip(a,b)]))
def mae(a,b): return mean([abs(x-y) for x,y in zip(a,b)])
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def clamp(x,lo,hi): return max(lo,min(hi,x))
def fmt(xs,nd=3): return "["+", ".join(f"{x:.{nd}f}" for x in xs)+"]"
def bar(label,value,scale=40):
    n=int(clamp(abs(value),0,1)*scale) if abs(value)<=1 else int(min(scale,abs(value)))
    print(f"{label:<28} {value:8.3f} "+"#"*n)


def percentile(xs,q):
    if not xs: return 0.0
    s=sorted(xs); pos=q*(len(s)-1); lo=int(pos); hi=min(lo+1,len(s)-1)
    return s[lo]+(s[hi]-s[lo])*(pos-lo)
def median(xs): return percentile(xs,0.5)
def correlation(a,b):
    ma,mb=mean(a),mean(b)
    num=sum((x-ma)*(y-mb) for x,y in zip(a,b))
    den=math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b)) or 1.0
    return num/den
def zscores(xs):
    m,s=mean(xs),std(xs) or 1.0
    return [(x-m)/s for x in xs]
def train_test_split(X,y,test_frac=0.25,seed=42):
    idx=list(range(len(y))); random.Random(seed).shuffle(idx)
    cut=int(len(y)*(1-test_frac)); tr,te=idx[:cut],idx[cut:]
    return [X[i] for i in tr],[X[i] for i in te],[y[i] for i in tr],[y[i] for i in te]
def summary_stats(xs,label="values"):
    print(f"{label}: n={len(xs)} mean={mean(xs):.3f} median={median(xs):.3f} "
          f"std={std(xs):.3f} min={min(xs):.3f} max={max(xs):.3f} "
          f"p25={percentile(xs,0.25):.3f} p75={percentile(xs,0.75):.3f}")
def ascii_histogram(xs,bins=10,label="histogram"):
    lo,hi=min(xs),max(xs); width=(hi-lo)/bins or 1.0
    counts=[0]*bins
    for x in xs: counts[min(bins-1,int((x-lo)/width))]+=1
    peak=max(counts) or 1
    print(label)
    for i,c in enumerate(counts):
        print(f" {lo+i*width:7.2f} |"+"#"*int(c/peak*36)+f" {c}")
    return counts

def haar_step(x):
    n=len(x)//2
    approx=[(x[2*i]+x[2*i+1])/math.sqrt(2) for i in range(n)]
    detail=[(x[2*i]-x[2*i+1])/math.sqrt(2) for i in range(n)]
    return approx,detail

def haar_inverse(approx,detail):
    out=[]
    for a,d in zip(approx,detail):
        out.append((a+d)/math.sqrt(2)); out.append((a-d)/math.sqrt(2))
    return out

def dwt(x,levels):
    details=[]; cur=x[:]
    for _ in range(levels):
        cur,d=haar_step(cur); details.append(d)
    return cur,details

def idwt(approx,details):
    cur=approx[:]
    for d in reversed(details): cur=haar_inverse(cur,d)
    return cur

def threshold(vals,t,mode):
    if mode=="hard": return [v if abs(v)>t else 0.0 for v in vals]
    return [math.copysign(max(0,abs(v)-t),v) for v in vals]

def snr(clean,signal):
    noise=[c-s for c,s in zip(clean,signal)]
    return 10*math.log10((variance(clean)+1e-12)/(variance(noise)+1e-12))

def denoise(x,levels,t,mode):
    approx,details=dwt(x,levels)
    return idwt(approx,[threshold(d,t,mode) for d in details])

def main():
    print("=== Wavelet Denoising Simulator (Haar) ===")
    n=128
    clean=[math.sin(t/9)+ (1.2 if 40<t<70 else 0) for t in range(n)]
    noisy=[c+random.gauss(0,0.35) for c in clean]
    print(f"Noisy SNR: {snr(clean,noisy):.2f} dB, RMSE={rmse(clean,noisy):.3f}")
    approx,details=dwt(noisy,3)
    print("Detail energy per level:",fmt([sum(d*d for d in lev) for lev in details],2))
    for mode in ("hard","soft"):
        for t in (0.3,0.6,1.0):
            out=denoise(noisy,3,t,mode)
            print(f"{mode} threshold={t}: SNR={snr(clean,out):.2f} dB RMSE={rmse(clean,out):.3f}")
    exact=idwt(*dwt(noisy,4))
    print(f"Round-trip max error: {max(abs(a-b) for a,b in zip(noisy,exact)):.2e}")
    print("Wavelets keep sharp jumps that Fourier smoothing would blur.")

if __name__=="__main__":
    main()
