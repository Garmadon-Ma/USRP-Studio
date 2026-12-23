// Offline batch port of recovery.py for 400 kS/s, 16 sps, span 4, alpha .5.
// No changes to the GUI's receiver. Coefficients and maps come from labview_compat.py.
#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>
#include <array>
#include <numeric>
#include <cstdint>
using C=std::complex<double>;
using V=std::vector<C>;
using namespace std;
constexpr double pi=3.14159265358979323846;
constexpr int L=1024;
static inline C unit(C x){return x/abs(x);}
static inline C osc(double x){return {cos(x),sin(x)};}
static double power(const V& x){
    double s=0;
    for(C y:x) s+=norm(y);
    return s/x.size();
}
static double increment(const V& x){
    C s=0;
    for(size_t i=1;i<x.size();++i) s+=x[i]*conj(x[i-1]);
    return arg(s);
}
static void rotate_signal(V& x,double rate){
    C step=osc(rate), phase=1;
    for(size_t i=0;i<x.size();++i){
        if(!(i%256))phase=osc(rate*i);
        x[i]*=phase;
        phase*=step;
    }
}
// All FIR outputs have zero startup state. Remove group delay as in TruncatedMatchedFilter.
static V matched(const V& x,const double* taps){
    int n=x.size()-32;
    V y(n);
    auto src=reinterpret_cast<const double*>(x.data());
    auto dst=reinterpret_cast<double*>(y.data());
    for(int j=-32;j<=32;++j){
        double h=taps[j+32];
        int offset=2*j;
        #pragma omp simd
        for(int i=max(0,-offset);i<2*n;++i)dst[i]+=src[i+offset]*h;
    }
    return y;
}
static double timing(const V& x){
    int n=x.size()-64;
    double s[16]={};
    for(int i=0;i<n;++i)s[i%16]+=norm(x[i+64])*(1.-abs(i*2./n-1.));
    C sum=0;
    for(int j=0;j<16;++j)sum+=s[j]*osc(-2*pi*j/16);
    double t=-arg(sum)*16/(2*pi);
    if(t<0)t+=16;
    return t<1?t+16:t;
}
static V shift_signal(const V& x,double t,const double* c,int stride){
    int whole=floor(t);
    double frac=t-whole;
    double w[26];
    auto coeff=[&](int k,double f){
        double p=f*128;
        int i=(int)p;
        return c[k*128+i]+(p-i)*(c[k*128+i+1]-c[k*128+i]);
    };
    for(int k=0;k<13;++k){
        w[12-k]=coeff(k,frac);
        w[13+k]=frac?coeff(k,1-frac):0.;
    }
    int n=x.size()-whole-13;
    V y(n/stride);
    if(stride==1){
        auto src=reinterpret_cast<const double*>(x.data());
        auto dst=reinterpret_cast<double*>(y.data());
        for(int j=0;j<26;++j){
            int offset=2*(whole-12+j);
            #pragma omp simd
            for(int i=max(0,-offset);i<2*n;++i)dst[i]+=src[i+offset]*w[j];
        }
    } else {
        for(int i=0;i<n/stride;++i){
            int a=i*stride+whole-12;
            for(int j=max(0,-a);j<26;++j)y[i]+=x[a+j]*w[j];
        }
    }
    return y;
}
struct Mod {
    V pts,outer;
    double threshold,pwr;
    bool qam;
    int nearest(C x,bool corner=false)const{
        const V& a=corner && abs(x)>threshold ? outer:pts;
        int idx=0;
        double b=norm(x-a[0]);
        for(int k=1;k<(int)a.size();++k){
            double d=norm(x-a[k]);
            if(d<b){b=d;idx=k;}
        }
        return idx;
    }
    C decide(C x,bool corner)const{
        const V& a=corner && abs(x)>threshold ? outer:pts;
        return a[nearest(x,corner)];
    }
    void normalize(V& x)const{
        double g=sqrt(pwr/power(x));
        for(auto& a:x)a*=g;
    }
    double fine(V& x)const{
        normalize(x);
        V e(x.size());
        C ph=1;
        for(size_t i=0;i<x.size();++i){
            e[i]=conj(decide(conj(ph)*x[i],qam))*x[i];
            ph=unit(e[i]);
        }
        double a=increment(e);
        rotate_signal(x,-a);
        return a;
    }
    double psk_detect(V& x,V& d)const{
        V u=x;
        normalize(u);
        array<C,9> h;
        h.fill(unit(conj(pts[0])*u[0]));
        C err=0;
        int n=x.size(),count=0;
        double freq=0;
        for(int direction=0;direction<2;++direction){
            for(int i=0;i<n;++i){
                C ph=accumulate(h.begin(),h.end(),C(0));
                err+=conj(accumulate(h.begin()+5,h.end(),C(0)))*accumulate(h.begin(),h.begin()+4,C(0));
                ++count;
                int k=direction?n-1-i:i;
                C sample=direction?x[k]:u[k];
                if(!direction || i<=n/2)d[k]=decide(conj(ph*(err/double(count)))*sample,false);
                for(int j=8;j>0;--j)h[j]=h[j-1];
                h[0]=conj(d[k])*sample;
            }
            if(!direction){freq=arg(err)/5.;reverse(h.begin(),h.end());err=conj(err);}
        }
        return freq;
    }
    double qam_detect(V& x,V& d)const{
        normalize(x);
        array<C,17> h;
        h.fill(1.);
        double freq=0,fb=exp(-1./.6329575614929199);
        C err=0;
        int n=x.size();
        for(int direction=0;direction<2;++direction){
            C prev=0;
            for(int i=0;i<n;++i){
                int k=direction?n-1-i:i;
                for(auto& e:h){e=(1.-fb)*e+fb*prev;prev=e;}
                C recent=accumulate(h.begin(),h.begin()+8,C(0));
                C older=accumulate(h.rbegin(),h.rbegin()+8,C(0));
                C mean=(err+unit(recent*conj(older)))/double(i+1);
                err=unit(mean);
                C ph=(recent+older+h[8])*mean;
                d[k]=decide(x[k]*conj(ph)/abs(ph),!direction);
                for(int j=16;j>0;--j)h[j]=h[j-1];
                h[0]=unit(x[k]*conj(d[k]));
            }
            if(!direction){freq=arg(err)/9.;reverse(h.begin(),h.end());err=conj(err);}
        }
        return freq;
    }
};
static bool run(const C* input,int len,const Mod& m,const double* taps,const double* c,double* diagnostics){
    V x(input,input+len);
    if(!(power(x)>=1e-18))return false;
    double f=increment(x);
    V tmp=x;
    rotate_signal(tmp,-f);
    V filtered=matched(tmp,taps);
    double t=timing(filtered);
    V z;
    if(m.qam || m.pts.size()>=8)z=shift_signal(filtered,t,c,16);
    else{
        int off=nearbyint(t);
        int stop=off+((int(filtered.size())-off-1)/16)*16-8;
        for(int j=off;j<stop;j+=16)z.push_back(filtered[j]);
    }
    double fine=m.fine(z);
    V d(z.size());
    double det=m.qam?m.qam_detect(z,d):m.psk_detect(z,d);
    f+=(fine+det)/16.;
    V shifted=shift_signal(x,t,c,1);
    rotate_signal(shifted,-f);
    // Only symbol centers enter the phase fit, error, and occupation check.
    V y((shifted.size()-32)/16);
    for(int i=0;i<int(y.size());++i){
        for(int j=max(-32,-16*i);j<=32;++j)y[i]+=shifted[16*i+j]*taps[32+j];
    }
    int n=min(y.size(),d.size());
    double center=(n-1)*.5,sum=0,numer=0,den=0,p1=0,p2=0,unwrap=0,last=0;
    for(int i=0;i<n;++i){
        double ph=arg(y[i]*conj(d[i]));
        if(ph-last>pi)unwrap-=2*pi;
        if(ph-last< -pi)unwrap+=2*pi;
        last=ph;
        sum+=ph+unwrap;
        numer+=(i-center)*(ph+unwrap);
        den+=(i-center)*(i-center);
        p1+=norm(y[i]);p2+=norm(d[i]);
    }
    double gain=sqrt(p1/p2),slope=numer/den,intercept=sum/n-center*slope;
    double residual=0;
    uint64_t used=0;
    for(int i=0;i<(int)y.size();++i){
        C u=y[i]*osc(-intercept-slope*i)/gain;
        if(i<n)residual+=norm(u-d[i]);
        if(i>=2)used|=uint64_t(1)<<m.nearest(u);
    }
    double error=sqrt(residual/p2);
    int occupied=__builtin_popcountll(used);
    diagnostics[0]=error;
    diagnostics[1]=(f+slope/16.)*400000/(2*pi);
    diagnostics[2]=t;
    diagnostics[3]=occupied;
    double limit=m.qam?.18:min(.25,.65*sin(pi/m.pts.size()));
    return error<limit && occupied>=int(ceil(.6*m.pts.size()));
}
extern "C" void scan(const complex<float>* data,int blocks,const int* starts,int count,
                     const C* map,int order,int qam,double threshold,const double* taps,
                     const double* coeff,unsigned char* accepted,double* info,int workers){
    Mod m;
    m.pts.assign(map,map+order);
    m.pwr=power(m.pts);
    m.qam=qam;
    m.threshold=threshold;
    if(qam)for(C pt:m.pts)if(abs(pt)>threshold)m.outer.push_back(pt);
    #pragma omp parallel for schedule(dynamic,16) num_threads(workers)
    for(int i=0;i<count;++i){
        int first=starts[i],end=first+16;
        int a=first*L-(first?128:0),b=end*L+(end<blocks?128:0);
        V x(data+a,data+b);
        accepted[i]=run(x.data(),b-a,m,taps,coeff,info+4*i);
    }
}

