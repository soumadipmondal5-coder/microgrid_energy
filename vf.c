/* Learned cost-to-go: stochastic dynamic programming over days, with the battery energy, the month's peak so far and the net-load regime as state.
   Each past day is replayed under every action (import cap a[ic], grid charging target md[im]); sim() stores the cost, final energy and realised peak. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
static double mx(double a,double b){return a>b?a:b;} static double mn(double a,double b){return a<b?a:b;}
static void loc(const double*g,int n,double x,int*i,double*w){ int k=0; if(x<=g[0]){*i=0;*w=0;return;} while(k<n-2&&x>g[k+1])k++; *i=k; *w=mn((x-g[k])/(g[k+1]-g[k]),k==n-2?1e9:1.); }
/* net,pr: D x 24; reg: D regime index; T: NR x NR transition matrix; V: out (NS+1) x NR x NE x NP, stage s = s full days left in the month */
void vfit(int D,const double*net,const double*pr,const int*reg,const double*wd,int NR,const double*T,int NS,int NE,const double*eg,int NP,const double*pg,int NA,const double*a,int NM,const double*md,
          double U,double pmax,double eta,double k,double tariff,double peak,double pen,double gmax,double gmin,double gcost,double gstart,double*V){
  int M0=NM; NM*=2;                                                                  /* modes: grid charging target, without and with the genset */
  int NX=NE*NA*NM; long N=(long)D*NX; float*c=malloc(N*sizeof(float)),*wE=malloc(N*sizeof(float)),*r=malloc(N*sizeof(float)); int*iE=malloc(N*sizeof(int)); double*cnt=calloc(NR,sizeof(double));
  for(int d=0;d<D;d++){ cnt[reg[d]]+=wd[d]; for(int e=0;e<NE;e++)for(int j=0;j<NA;j++)for(int m=0;m<NM;m++){ double E=eg[e],C=0,R=0,cap=a[j],tg=md[m%M0]*U,gp=0; int gs=m>=M0;
      for(int h=0;h<24;h++){ double x=net[d*24+h],pb=0; if(gs&&x-mn(E,pmax)>cap){ double g=mn(mx(x-mn(E,pmax)-cap,gmin),gmax); x-=g; C+=g*gcost; if(gp==0)C+=gstart; gp=g; } else gp=0; if(x>cap)pb=mn(mn(x-cap,pmax),E); else if(x<0)pb=-mn(-x,mn(pmax,(U-E)/eta)); if(x<cap&&E<tg)pb=-mx(-pb,mn(cap-x,mn(pmax,(tg-E)/eta)));
        double im=mx(x-pb,0),dd=mx(pb,0),dep=1-E/U; C+=im*(pr[d*24+h]+tariff)+k*((dep+dd/U)*(dep+dd/U)-dep*dep); R=mx(R,im); E-=pb>=0?pb:pb*eta; }
      long q=(long)d*NX+(e*NA+j)*NM+m; c[q]=C; r[q]=R; int i; double w; loc(eg,NE,E,&i,&w); iE[q]=i; wE[q]=mn(w,1); } }
  int S=NR*NE*NP; double*A=malloc(S*sizeof(double)),*B=malloc(D*(size_t)(NE*NP)*sizeof(double)); memset(A,0,S*sizeof(double));
  for(int month=0;month<2;month++){ if(month){ double*A2=malloc(S*sizeof(double)); for(int g=0;g<NR;g++)for(int e=0;e<NE;e++)for(int p=0;p<NP;p++)A2[(g*NE+e)*NP+p]=peak*pg[p]+A[(g*NE+e)*NP]; memcpy(A,A2,S*sizeof(double)); free(A2);} else for(int g=0;g<NR;g++)for(int e=0;e<NE;e++)for(int p=0;p<NP;p++)A[(g*NE+e)*NP+p]=peak*pg[p]-pen*eg[e];
    if(month)memcpy(V,A,S*sizeof(double));
    for(int s=1;s<=NS;s++){
      for(int d=0;d<D;d++){ const double*n=A+reg[d]*NE*NP; for(int e=0;e<NE;e++){ double*restrict o=B+((size_t)d*NE+e)*NP; for(int p=0;p<NP;p++)o[p]=1e18;
          for(int x=0;x<NA*NM;x++){ long q=(long)d*NX+e*NA*NM+x; const double*restrict u=n+iE[q]*NP; const double*restrict v=u+NP; double w1=wE[q],w0=1-w1,cq=c[q],w; int i; loc(pg,NP,r[q],&i,&w); if(r[q]>pg[NP-1]){i=NP-2;w=(r[q]-pg[i])/(pg[i+1]-pg[i]);}
            double at=cq+w0*((1-w)*u[i]+w*u[i+1])+w1*((1-w)*v[i]+w*v[i+1]); int p0=0; while(p0<NP&&pg[p0]<r[q])p0++;
            for(int p=0;p<p0;p++) o[p]=at<o[p]?at:o[p];
            for(int p=p0;p<NP;p++){ double z=cq+w0*u[p]+w1*v[p]; o[p]=z<o[p]?z:o[p]; } } } }
      memset(A,0,S*sizeof(double));
      for(int g=0;g<NR;g++)for(int d=0;d<D;d++){ double w=T[g*NR+reg[d]]*wd[d]/cnt[reg[d]]; for(int x=0;x<NE*NP;x++)A[g*NE*NP+x]+=w*B[(size_t)d*NE*NP+x]; }
      if(month)memcpy(V+(size_t)s*S,A,S*sizeof(double)); } }
  free(c);free(wE);free(r);free(iE);free(cnt);free(A);free(B); }
/* Stochastic dynamic programming over the forecast hours h0..H-1. The hourly net load takes NZ values x[h][z] that follow a Markov chain Tz (persistent forecast errors).
   Vend: NZ x NE x NP cost-to-go after hour H-1. At hour B the month ends: the peak is paid and Vnew (NZ x NE x NP) is unused, the state p restarts at zero. Out: cost-to-go at the start of hour h0 for each z of that hour. */
void hdp(int H,int h0,int B,int NZ,const double*x,const double*pr,const double*Tz,int NE,const double*eg,int NP,const double*pg,int NA,const double*a,
         double U,double pmax,double eta,double k,double tariff,double peak,int NG,const double*gg,double gcost,const double*Vend,double*out){
  int S=NZ*NE*NP; double*V=malloc(S*sizeof(double)),*W=malloc(S*sizeof(double)); memcpy(V,Vend,S*sizeof(double)); double de=eg[1]-eg[0];
  for(int h=H-1;h>=h0;h--){
    if(h==H-1)memcpy(W,V,S*sizeof(double)); else for(int z=0;z<NZ;z++){ double*w=W+z*NE*NP; memset(w,0,NE*NP*sizeof(double)); for(int y=0;y<NZ;y++){ double t=Tz[z*NZ+y]; const double*v=V+y*NE*NP; for(int q=0;q<NE*NP;q++)w[q]+=t*v[q]; } }
    if(h==B-1) for(int z=0;z<NZ;z++)for(int e=0;e<NE;e++){ double*w=W+(z*NE+e)*NP,b=w[0]; for(int p=0;p<NP;p++)w[p]=b+peak*pg[p]; }        /* hour h is the last of its month */
    for(int z=0;z<NZ;z++){ double n=x[h*NZ+z]; const double*W0=W+z*NE*NP; for(int e=0;e<NE;e++){ double E=eg[e]; double*o=V+(z*NE+e)*NP; for(int p=0;p<NP;p++)o[p]=1e18; for(int jg=0;jg<NG;jg++){ if(jg&&n<gg[jg]*.5)break; double n=x[h*NZ+z]-gg[jg],last=-1;
        for(int j=0;j<NA;j++){ double i=a[j],lo=mx(n-mn(E,pmax),0),hi=mx(n+mn((U-E)/eta,pmax),0); i=mn(mx(i,lo),mx(hi,lo)); if(i==last)continue; last=i;
          double pb=n-i,E1; if(pb<0){ pb=-mn(-pb,mn((U-E)/eta,pmax)); E1=E-pb*eta; } else E1=E-pb;
          double d=mx(pb,0),dep=1-E/U,c=gg[jg]*gcost+i*(pr[h]+tariff)+k*((dep+d/U)*(dep+d/U)-dep*dep); int ie=(int)(E1/de); if(ie>NE-2)ie=NE-2; double we=E1/de-ie; const double*u=W0+ie*NP,*v=u+NP;
          int ip; double wp; loc(pg,NP,i,&ip,&wp); double at=(1-we)*((1-wp)*u[ip]+wp*u[ip+1])+we*((1-wp)*v[ip]+wp*v[ip+1]);
          for(int p=0;p<NP;p++){ double y=c+(pg[p]>=i?(1-we)*u[p]+we*v[p]:at); if(y<o[p])o[p]=y; } } } } } }
  memcpy(out,V,S*sizeof(double)); free(V); free(W); }
