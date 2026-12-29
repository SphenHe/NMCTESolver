// 原题专用：Woodcock 虚碰撞 + 随机探测点下一事件估计，不读取 Python 配置。
// 输出：屏蔽右端 x、群号、历史数、通量、绝对标准误差。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
using namespace std;
constexpr double pi=3.141592653589793, majorant=.16;
struct Vec { double x,y,z; };
// [material][group]: absorption, same-group scattering, downscatter
struct XS { double a,s,d; double total() const {return a+s+d;} };
const XS xs[2][2]={{{.005,.060,.040},{.010,.150,0}},{{.015,.040,.040},{.060,.080,0}}};
bool source(Vec p){return p.x>=2 && p.x<=5 && abs(p.y)<=3 && abs(p.z)<=3;}
double exit_face(double x,double u){return u==0 ? INFINITY : (copysign(3.,u)-x)/u;}
void check(int end, int N){
    mt19937_64 rng(91037+end);
    auto U=[&](){return generate_canonical<double,53>(rng);};
    double sum[2]={},sq[2]={};
    for(int i=0;i<N;++i){
        Vec p={2+3*U(),6*U()-3,6*U()-3};
        int g=0;
        double score[2]={};
        while(true){
            // 只在出生和真实散射后计分。探测点在体积内均匀抽样，已对应体积平均。
            double dx=end+5+5*U()-p.x,dy=12*U()-6-p.y,dz=12*U()-6-p.z;
            double r=sqrt(dx*dx+dy*dy+dz*dz);
            double l1=max(0.,25-max(10.,p.x))*r/dx, l2=(end-max(25.,p.x))*r/dx;
            if(source(p)) l1+=r*min({(5-p.x)/dx,exit_face(p.y,dy),exit_face(p.z,dz)});
            score[g]+=exp(-xs[0][g].total()*l1-xs[1][g].total()*l2)/(4*pi*r*r);
            double z=2*U()-1, a=2*pi*U(), b=sqrt(1-z*z);
            Vec u={b*cos(a),b*sin(a),z};
            bool alive=false;
            while(true){
                double t=-log1p(-U())/majorant;
                p={p.x+t*u.x,p.y+t*u.y,p.z+t*u.z};
                // 屏蔽后全是真空，直达探测器的贡献已计入，不必再跟踪到右边界。
                if(p.x<=0 || p.x>=end || abs(p.y)>=15 || abs(p.z)>=15) break;
                if(p.x<10 && !source(p)) continue;
                XS m=xs[p.x>=25][g];
                if(U()*majorant>=m.total()) continue;
                double q=U()*m.total();
                if(q<m.a) break;
                if(q<m.a+m.d) g=1;
                alive=true; break;
            }
            if(!alive) break;
        }
        // 同一条历史的多次发射相关，必须先求和再平方。
        for(int j=0;j<2;++j){sum[j]+=score[j];sq[j]+=score[j]*score[j];}
    }
    for(int j=0;j<2;++j){
        double mean=sum[j]/N, se=sqrt((sq[j]/N-mean*mean)/(N-1));
        printf("%d %d %d %.12g %.12g\n",end,j+1,N,mean,se);
    }
}
int main(){check(40,3000000);check(55,6000000);}
