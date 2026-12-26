#define main sim_main
#include "sim.cpp"
#undef main
int main(){ auto maps=load_all(); const Map& M=maps[1]; RNG rng(0); int p,g[4]; sample_start(M,1,0,rng,p,g);
 for(int t=1;t<=40;t++){ int gn[4]; ghost_act(3,M,p,g,1,rng,gn);
   printf("t=%d g=(%d,%d) d=%d opts:",t,M.rr[g[0]],M.cc[g[0]],M.d(p,g[0]));
   for(int gm:M.gl[g[0]]){auto s=g3_score_scalar(M,p,&gm,1);printf(" (%d,%d)S=%d,d=%d",M.rr[gm],M.cc[gm],s.first,s.second);} printf(" -> (%d,%d)\n",M.rr[gn[0]],M.cc[gn[0]]);
   if(gn[0]==p) {printf("cap\n");break;} g[0]=gn[0]; }
 printf("pac (%d,%d)\n",M.rr[p],M.cc[p]); }
