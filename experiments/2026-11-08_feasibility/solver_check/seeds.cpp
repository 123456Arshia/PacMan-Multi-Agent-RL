#include "common.hpp"
int main(){ Maze m; m.load("/home/user/Dqn/third_party/qt-pac-man/game_objects/map_objects/map.txt"); int N=m.N;
 for(int i=0;i<5;i++){ std::mt19937_64 rng(i); std::uniform_int_distribution<int> U(0,N-1); int p,a,b; while(true){p=U(rng);a=U(rng);b=U(rng); if(m.D(p,a)>=8&&m.D(p,b)>=8)break;}
 printf("seed %d: pac (%d,%d) g1 (%d,%d) g2 (%d,%d)\n",i,m.rr[p],m.cc[p],m.rr[a],m.cc[a],m.rr[b],m.cc[b]); } }
