/* Objective of the particle swarm baseline: same arithmetic as simulate.PSO.f, one call prices n particles over H hours. */
#include <math.h>
#include <stdlib.h>
static double mx(double a,double b){return a>b?a:b;} static double mn(double a,double b){return a<b?a:b;}
void psof(int n,int H,const double*x,const double*net0,const double*pr,double e0,double ref,double lam,double pw,int exp_,
          double tariff,double peak,double gmax,double gmin,double gcost,double gstart,double U,double k,double eta,double pmax,double*out,double*opk){
  for(int i=0;i<n;i++){ double E=e0,c=0,pk=ref,gp=0; const double*b=x+i*2*H,*gg=b+H;
    for(int h=0;h<H;h++){ double g=mn(mx(gg[h],0),gmax); if(g<gmin)g=0; c+=g*gcost; if(g>0&&gp==0)c+=gstart; gp=g;
      double net=net0[h]-g, pb=mn(mx(b[h],-mn(pmax,(U-E)/eta)),mn(pmax,E)); if(net-pb<0&&pb>0)pb=mx(net,0); double r=net-pb;
      c+=mx(r,0)*(pr[h]+tariff); if(exp_)c-=mx(-r,0)*mx(pr[h],0); pk=mx(pk,r);
      double d=mx(pb,0),dep=1-E/U; c+=k*((dep+d/U)*(dep+d/U)-dep*dep); E-= pb>=0?pb:pb*eta; }
    out[i]=c+pw*peak*pk-lam*E; opk[i]=pk; } }
/* Smallest import cap that a perfectly informed battery (energy s0 at the start) could have held over n hours; bisection as in simulate.hindsight_peak. */
double hcap(int n,const double*net,double cap,double pmax,double eta,double s0){
  double lo=0,hi=0; for(int i=0;i<n;i++) hi=mx(hi,net[i]);
  for(int k=0;k<18;k++){ double c=(lo+hi)/2,s=s0; int ok=1;
    for(int i=0;i<n;i++){ double x=net[i]; if(x>c){ if(x-c>pmax||s<x-c-1e-9){ok=0;break;} s-=x-c; } else s=mn(cap,s+eta*mn(c-x,pmax)); }
    if(ok)hi=c; else lo=c; }
  return hi; }
