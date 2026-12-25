#include "cubepos.h"
#include <exception>
#include <iostream>
#include <sys/time.h>
using namespace std;

#define ROT2(cc, a, b){\
  unsigned char t = cc[a];\
  cc[a] = cc[b];\
  cc[b] = t;\
}

#define ROT4(cc,a,b,c,d){ \
  unsigned char t = cc[d]; \
  cc[d] = cc[c]; \
  cc[c] = cc[b]; \
  cc[b] = cc[a]; \
  cc[a] = t; \
}
#define ROT22(cc,a,b,c,d)ROT2(cc,a,c)ROT2(cc,b,d)

#define EDGE4FLIP(a,b,c,d){ \
  unsigned char t = edges[d]; \
  edges[d] = edge_flip(edges[c]); \
  edges[c] = edge_flip(edges[b]); \
  edges[b] = edge_flip(edges[a]); \
  edges[a] = edge_flip(t); \
}

#define CORNER4FLIP(a,b,c,d){ \
  unsigned char t = corners[d];\
  corners[d] = corner_orient_inc[ corners[c] ];\
  corners[c] = corner_orient_dec[ corners[b] ];\
  corners[b] = corner_orient_inc[ corners[a] ];\
  corners[a] = corner_orient_dec[ t ];\
}

const cubepos identity_cube(0,0,0);
unsigned char cubepos::corner_orient_inc[CUBIES], cubepos::corner_orient_dec[CUBIES], cubepos::corner_orient_neg_strip[CUBIES], cubepos::mod24[2*CUBIES];
char cubepos::faces[FACES] = {'U', 'F', 'R', 'D', 'B', 'L'};
unsigned char cubepos::inv_move[NMOVES];
const int INVALID = 99;
static unsigned char lookup_edge_cubie[FACES*FACES];
static unsigned char lookup_corner_cubie[FACES*FACES*FACES];
static unsigned char sm_corner_order[8];
static unsigned char sm_edge_order[12];
static unsigned sm_edge_flipped[12];
static unsigned char corner_trans[NMOVES][CUBIES];
static unsigned char edge_trans[NMOVES][CUBIES];
static char faces[FACES];
static unsigned char inv_move[NMOVES];
static char static_buf[200];

unsigned char cubepos::face_map[M][FACES], cubepos::move_map[M][NMOVES];
unsigned char cubepos::invm[M], cubepos::mm[M][M];
unsigned char cubepos::rot_edge[M][CUBIES], cubepos::rot_corner[M][CUBIES]; 
unsigned char cubepos::canon_seq[CANONSEQSTATES][NMOVES];
int cubepos::canon_seq_mask[CANONSEQSTATES];
int cubepos::canon_seq_mask_ext[CANONSEQSTATES];

constexpr unsigned char edge_trans_perm[FACES][4] = {{0,2,3,1},{3,7,11,6},{2,5,10,7},{9,11,10,8},{0,4,8,5},{1,6,9,4}};
constexpr unsigned char corner_trans_perm[FACES][4] = {{0,1,3,2},{2,3,7,6},{3,1,5,7},{4,6,7,5},{1,0,4,5},{0,2,6,4}}; 
static unsigned char corner_orient_inc[CUBIES], corner_orient_dec[CUBIES], corner_orient_neg_strip[CUBIES], mod24[2*CUBIES];
constexpr unsigned char edge_change[FACES] = {0,0,1,0,0,1};
static const unsigned char corner_change[FACES][4] = {{0,0,0,0},{1,2,1,2},{1,2,1,2},{0,0,0,0},{1,2,1,2},{1,2,1,2}};
static const char *sing_solved = "UF UR UB UL DF DR DB DL FR FL BR BL UFR URB UBL ULF DRF DFL DLB DBR";
static const char *const smedges[] = {"UB", "BU", "UL", "LU", "UR", "RU", "UF", "FU", "LB", "BL",
"RB", "BR", "LF", "FL", "RF", "FR", "DB", "BD", "DL", "LD", "DR", "RD", "DF", "FD"};
static const char *const smcorners [] = {"UBL", "URB", "ULF", "UFR", "DLB", "DBR", "DFL", "DRF",
"LUB", "BUR", "FUL", "RUF", "BDL", "RDB", "LDF", "FDR", "BLU", "RBU", "LFU", "FRU", "LBD", "BRD",
"FLD", "RFD", "ULB", "UBR", "UFL", "URF", "DBL", "DRB", "DLF", "DFR", "LBU", "BRU", "FLU", "RFU",
"BLD", "RBD", "LFD", "FRD", "BUL", "RUB", "LUF", "FUR", "LDB", "BDR", "FDL", "RDF", };
static const char *const axis_permute_map[] = {"UFR", "URF", "FRU", "FUR", "RUF", "RFU"};
static const char *const axis_negate_map[] = {"UFR", "UFL", "UBL", "UBR", "DBR", "DBL", "DFL", "DFR"};


void error (const char *s){
  cerr << s << endl;
  if (*s == '!') exit(10);
}

static double start;
double walltime(){
  struct timeval tv;
  gettimeofday(&tv,0);
  return tv.tv_sec + 0.000001 *tv.tv_usec;
}

double duration(){
  double now = walltime();
  double r = now - start;
  return r;
}

void cubepos::move (int m){
  const unsigned char *p = corner_trans[m];
  corners[0] = p[corners[0]];
  corners[1] = p[corners[1]];
  corners[2] = p[corners[2]];
  corners[3] = p[corners[3]];
  corners[4] = p[corners[4]];
  corners[5] = p[corners[5]];
  corners[6] = p[corners[6]];
  corners[7] = p[corners[7]];

  p = edge_trans[m];
  edges[0] = p[edges[0]];
  edges[1] = p[edges[1]]; 
  edges[2] = p[edges[2]]; 
  edges[3] = p[edges[3]];
  edges[4] = p[edges[4]];
  edges[5] = p[edges[5]];
  edges[6] = p[edges[6]];
  edges[7] = p[edges[7]];
  edges[8] = p[edges[8]];
  edges[9] = p[edges[9]];
  edges[10] = p[edges[10]];
  edges[11] = p[edges[11]];

}

void cubepos::movepc(int move){
  switch (move) {
    case 0: ROT4(edges,0,2,3,1);
            ROT4(corners,0,1,3,2);
            break;
    case 1: ROT22(edges, 0, 2, 3,1);
            ROT22(corners, 0,1,3,2);
            break;
    case 2: ROT4(edges,1,3,2,0);
            ROT4(corners,2,3,1,0);
            break;
    case 3: ROT4(edges,3,7,11,6);
            CORNER4FLIP(3,7,6,2);
            break;
    case 4: ROT22(edges,3,7,11,6);
            ROT22(corners,2,3,7,6);
            break;
    case 5: ROT4(edges,6,11,7,3);
            CORNER4FLIP(3,2,6,7)
            break;
    case 6: EDGE4FLIP(2,5,10,7);
            CORNER4FLIP(1,5,7,3);
            break;
    case 7: ROT22(edges,2,5,10,7);
            ROT22(corners,3,1,5,7);
            break;
    case 8: EDGE4FLIP(7,10,5,2);
            CORNER4FLIP(1,3,7,5);
            break;
    case 9: ROT4(edges,9,11,10,8);
            ROT4(corners,4,6,7,5);
            break;
    case 10: ROT22(edges, 9, 11, 10, 8);
            ROT22(corners, 4,6,7,5);
            break;
    case 11: ROT4(edges,8,10,11,9);
             ROT4(corners, 5,7,6,4);
            break;
    case 12: ROT4(edges,0,4,8,5);
            CORNER4FLIP(0,4,5,1);
            break;
    case 13: ROT22(edges,0,4,8,5);
            ROT22(corners,1,0,4,5);
            break;
    case 14: ROT4(edges,5,8,4,0);
            CORNER4FLIP(0,1,5,4);
            break;
    case 15: EDGE4FLIP(1,6,9,4);
            CORNER4FLIP(2,6,4,0);
            break;
    case 16: ROT22(edges,1,6,9,4);
            ROT22(corners,0,2,6,4);
            break;
    case 17: EDGE4FLIP(4,9,6,1);
            CORNER4FLIP(2,0,4,6);
            break;
  }
}


void cubepos::init(){
  static int initialised = 0;
  if (initialised) return;
  
  for (int i =0; i<CUBIES; ++i){
    int perm = corner_perm(i);
    int ori = corner_orient(i);
    corner_orient_inc[i] = corner_val(perm,(ori+1)%3);
    corner_orient_dec[i] = corner_val(perm,(ori+2)%3);
    corner_orient_neg_strip[i] = corner_val(0,(3-ori)%3);
    mod24[i] = mod24[i+CUBIES] = i;
  }

  for (int m = 0; m<NMOVES; ++m){
    for (int c = 0; c<CUBIES; ++c){
        edge_trans[m][c] = c;
        corner_trans[m][c] = c;
    }
  }

  for (int f = 0; f< FACES; ++f){
    for (int t = 0; t<3; ++t){
      int m = f* TWISTS +t;
      int is_quarter = (t==0 | t == 2);
      int perm_inc = t+1;
      if (m < 0) continue;
      for (int i =0; i<4; ++i){
        int ii = (i+perm_inc) %4;
      
        for (int o = 0; o < 2; o++){
          int oo = o;
          if (is_quarter) oo ^= edge_change[f];
          edge_trans[m][edge_val(edge_trans_perm[f][i],o)] = edge_val(edge_trans_perm[f][ii],oo);
        }

        for (int o = 0; o <3; o++){
          int oo=o;
          if (is_quarter) oo = (corner_change[f][i] + oo) % 3;
          corner_trans[m][corner_val(corner_trans_perm[f][i],o)] = corner_val(corner_trans_perm[f][ii],oo);
          
        }
      }
    
    }
  }

  for (int m = 0; m<NMOVES; ++m){ inv_move[m] = TWISTS * (m/TWISTS) + (NMOVES - m -1)% TWISTS;
  }

  memset(lookup_edge_cubie,INVALID,sizeof(lookup_edge_cubie));
  memset(lookup_corner_cubie,INVALID,sizeof(lookup_corner_cubie));
  for (int i = 0; i< CUBIES; i++){
  const char *tmp = NULL;
  lookup_corner_cubie[parse_cubie(tmp = smcorners[i]) - 6*6*6 ] = i;
  lookup_corner_cubie[parse_cubie(tmp = smcorners[CUBIES+i]) -6*6*6] = CUBIES + i;
  lookup_edge_cubie[parse_cubie(tmp = smedges[i]) - 6*6] =i;
  }

  const char *p = sing_solved;
  for (int i = 0; i<12; i++){
  int cv = parse_edge(p);
  sm_edge_order[i] = edge_perm(cv);
  sm_edge_flipped[i] = edge_orient(cv);
  }

  for (int i = 0; i<8; i++) sm_corner_order[i] = corner_perm(parse_corner(p));

  unsigned char face_to_m[FACES*FACES*FACES];

  for (int i = 0; i<6; i++) parse_corner_to_facemap(axis_permute_map[i], face_map[8*i]);
  for (int i = 0; i<8; i++) parse_corner_to_facemap(axis_negate_map[i], face_map[i]);
  for (int i = 0; i<6; i++){
    for (int j = 1; j <8; j++){
        face_map_multiply(face_map[8*i], face_map[j], face_map[8*i+j]);
    }
  }

  for (int i =0; i < M; i++){
    int v = face_map[i][0]*36 + face_map[i][1] *6 + face_map[i][2];
    face_to_m[v] = i;
  }

  unsigned char tfaces[6];
  for (int i = 0; i < M; i++){
    for (int j = 0; j <M; j++){
    face_map_multiply(face_map[i], face_map[j], tfaces);
    int v = tfaces[0]*36 + tfaces[1]*6 + tfaces[2];
    mm[i][j] = face_to_m[v];
    if (mm[i][j]==0) invm[i] = j;
  }
  }
  for (int m = 0; m < M; m ++){
    int is_neg = (m ^ (m >> 3)) & 1;
    for (int f = 0; f < 6; f++){
      for (int t = 0; t < TWISTS; t++){
        if (is_neg) move_map[m][f*TWISTS +t] = face_map[m][f] * TWISTS + TWISTS -1 -t;
        else move_map[m][f*TWISTS +t] = face_map[m][f] * TWISTS + t;
      }
    }
  }

  for (int m = 0; m <M; m++){
    for (int c = 0; c < CUBIES; c++){
      int v = 0;
      for (int i=0; i <2; i++) v = 6*v + face_map[m][parse_face(smedges[c][i])];
      rot_edge[m][c] = lookup_edge_cubie[v];
      v = 0;
      for (int i=0; i <3; i++) v = 6*v + face_map[m][parse_face(smcorners[c][i])];
      rot_corner[m][c] = mod24[lookup_corner_cubie[v]];
    }
  }

  for (int s = 0; s< CANONSEQSTATES; s++){
    int prevface = (s-1) % FACES;
    canon_seq_mask[s] = (1 <<NMOVES) - 1;
    for (int mv = 0; mv < NMOVES; mv++){
      int f = mv/TWISTS;
      int is_plus = 0;
      if (s != 0 && ((prevface == f) || (prevface == f + 3))) { /* illegal */
      canon_seq[s][mv] = INVALID;
      canon_seq_mask[s] &= ~(1 << mv);
      }
      else{
        canon_seq[s][mv] = f + 1 + FACES * is_plus;
      }
    }
    canon_seq_mask_ext[s] = canon_seq_mask[s];
  }
}

moveseq cubepos::invert_sequence(const moveseq &sequence){
  unsigned int len = sequence.size();
  moveseq r(len);
  for (unsigned int i = 0; i < len; i++) r[len-i-1] = invert_move(sequence[i]);
  return r;
}


void cubepos::invert_into(cubepos &dst)const{
  for (int i = 0; i < 8; i++){
    int cval = corners[i];
    dst.corners[corner_perm(cval)] = corner_orient_sub( i, cval );
  }
  for (int i = 0; i < 12; i++){
    int eval = edges[i];
    dst.edges[edge_perm(eval)] = edge_val(i, edge_orient(eval));
  }
}

cubepos::cubepos(int,int,int){
  for (int i =0; i< 8; ++i){ corners[i] = corner_val(i,0);}
  for (int i = 0; i<12; ++i){ edges[i] = edge_val(i,0);}
  init();
}

void cubepos::mul(const cubepos &a, const cubepos &b, cubepos &r){
  for (int i =0; i < 8; i++){
  int cc = a.corners[i];
  r.corners[i] = corner_orient_add(b.corners[corner_perm(cc)],cc);
  }

  for (int i = 0; i < 12; i++){
  int cc = a.edges[i];
  r.edges[i] = edge_orient_add(b.edges[edge_perm(cc)],cc);
  }
}

void cubepos::skip_whitespace(const char *&p){
  while (isspace(*p)) p++;
}

int cubepos::parse_face(const char *&p){
  int f = parse_face(*p);
  if (f >= 0) p++;
  return f;
}

int cubepos::parse_face(char f){
  switch(f) {
    case 'u' : case 'U': return 0;
    case 'f' : case 'F': return 1;
    case 'r' : case 'R': return 2;
    case 'd' : case 'D': return 3;
    case 'b' : case 'B': return 4;
    case 'l' : case 'L': return 5;
    default: return -1;
  }
}

int cubepos::parse_move(const char *&p){
  skip_whitespace(p);
  const char *q = p;
  int f = parse_face(q);
  if (f < 0) return -1;
  int t = 0;
  switch (*q) {
      case '1': case '+': t = 0;
        break;
      case '2': t=1;
        break;
      case'3': case '\'': case '-': t = TWISTS -1; 
        break;
      default: return -1;
  }
  p = q+1;
  return f*TWISTS + t;
}

void cubepos::append_move(char *&p, int mv ){
append_face (p, mv /TWISTS);
*p++ = "123"[mv % TWISTS];
*p = 0;
}

moveseq cubepos::parse_moveseq(const char *&p){
  moveseq r;
  int mv;
  while ((mv = parse_move(p)) >= 0) r.push_back(mv);
  return r;
}

void cubepos::append_moveseq(char *&p, const moveseq &seq){
  *p = 0;
  for (unsigned int i =0; i < seq.size(); i++) append_move(p, seq[i]);
}

char *cubepos::moveseq_string(const moveseq &seq){
  if (seq.size() > 65)
    throw "Can't print a move sequence that long";
  char *p = static_buf;
  append_moveseq(p, seq);
  return static_buf;
}

char *cubepos::Singmaster_string() const{
  cubepos cp;
  invert_into(cp);
  char *p = static_buf;
  for (int i = 0; i < 12; i++){
    if (i!=0) *p++ = ' ';
    int j = sm_edge_order[i];
    const char *q = smedges[cp.edges[j] ^ sm_edge_flipped[i]];
    *p++ = *q++;
    *p++ = *q++;
  }
  for (int i = 0; i<8; i++){
    *p++ = ' ';
    int j = sm_corner_order[i];
    const char *q = smcorners[cp.corners[j]];
    *p++ = *q++;
    *p++ = *q++;
    *p++ = *q++;
  }
  *p = 0;
  return static_buf;
}

const char *cubepos::parse_Singmaster(const char *p){
  if (strncmp(p, "SING ",5)==0) p+=5;
  int m = 0;
  for (int i=0; i<12; i++){
    int c = parse_edge(p) ^ sm_edge_flipped[i];
    if (c < 0) return "No such edge!";
    edges[edge_perm(c)] = edge_val(sm_edge_order[i], edge_orient(c));
    m |= 1 << i;
  }

  for (int i = 0; i < 8; i++){
    int cval = parse_corner(p);
    if (cval < 0) return "No such corner!";
    corners[corner_perm(cval)] = corner_orient_sub(sm_corner_order[i],cval);
    m |= 1 <<(i+12);
  }
  skip_whitespace(p);
  if (*p) return "Extra stuff after Singmaster representation";
  if (m!= ((1 << 20) -1)) return "Missing at least one cubie";
  return 0;
}

void cubepos::remap_into(int m, cubepos &dst) const{
  int mprime = invm[m];
  for (int i=0; i<8; i++){
    int c1 = rot_corner[mprime][i];
    int c2 = corner_orient_add(corners[corner_perm(c1)],c1);
    dst.corners[i] = rot_corner[m][c2];
  }
  for (int i=0; i<12; i++){
    int c1 = rot_edge[mprime][i*2];
    int c2 = edge_orient_add(edges[edge_perm(c1)],c1);
    dst.edges[i] = rot_edge[m][c2];
  }
}

void cubepos::canon_into48_aux(cubepos &dst) const{
  for (int m = 1; m<M; m++){
    int mprime = invm[m];
    int is_less = 0;
    for (int i=0; i<8; i++){
    int c1 = rot_corner[mprime][i];
    int c2 = corner_orient_add(corners[corner_perm(c1)],c1);
    int t = rot_corner[m][c2];
    if (is_less || t < dst.corners[i]) {
      dst.corners[i] = t;
      is_less = 1;
    }
    else if (t > dst.corners[i]) goto nextm;
  }
  for (int i=0; i<12; i++){
    int c1 = rot_edge[mprime][i*2];
    int c2 = edge_orient_add(edges[edge_perm(c1)],c1);
    int t = rot_edge[m][c2];
    if (is_less || t < dst.edges[i]){
    dst.edges[i] = rot_edge[m][c2];
    is_less = 1;
    }
    else if (t > dst.edges[i]) goto nextm;
  }
nextm: ;
  }
} 

void cubepos::canon_into48(cubepos &dst) const{
  dst = *this;
  canon_into48_aux(dst);
}

void cubepos::randomise(){
  int parity = 0;
  for (int i = 0; i<7; i++){
    int j = i + (int)((8-i) * myrand());
    if (i != j){
      swap(corners[i], corners[j]);
      parity++;
    }
  }
  for (int i = 0; i < 11; i++){
    int j = i + (int)((12-i)*myrand());
    if (i!=j){
      swap(edges[i], edges[j]);
      parity++;
    }
  }
  if (parity & 1) swap(edges[10], edges[11]);
  int s = 24;
  for (int i = 0; i < 7; i++){
    int a = (int)(3*myrand());
    s -= a;
    corners[i] = corner_val(corner_perm(corners[i]), a);
  }
  corners[7] = corner_val(corner_perm(corners[7]), s%3);
  s=0;
  for (int i = 0; i < 11; i++){
    int a = (int)(2*myrand());
    edges[i] = edge_orient_add(edges[i],a);
    s ^= a;
  }
  edges[11] ^= s;
}

void cubepos::canon_into96(cubepos &dst) const{
  cubepos cpi;
  invert_into(cpi);
  if (*this < cpi){
    dst = *this;
  }
  else{
    dst = cpi;
  }
  canon_into48_aux(dst);
  cpi.canon_into48_aux(dst);
}

static int parse_cubie(const char *&p){
  cubepos::skip_whitespace(p);
  int v =1;
  int f =0;
  while ((f=cubepos::parse_face(p)) >=0){
    v = v*6 + f;
    if ( v>=2 * 6 * 6 * 6) return -1;
  }
  return v;
}

static int parse_edge(const char *&p){
  int c = parse_cubie(p);
  if ((c < 6) | (c >= 2*6*6)) return -1;
  c = lookup_edge_cubie[c-6*6];
  if (c == INVALID) return -1;
  return c;
}

static int parse_corner(const char *&p) {
  int c = parse_cubie(p);
  if (c < 6 | c>=2 * 6* 6 * 6) return -1;
  c = lookup_corner_cubie[c-6*6*6];
  if (c == INVALID | c >= CUBIES) return -1;
  return c;
}

static void parse_corner_to_facemap(const char *p, unsigned char *a){
  for (int i = 0; i <3; i++){
    int f = cubepos::parse_face(p[i]);
    a[i] = f;
    a[i+3] = (f+3) % FACES;
  }
}

static void face_map_multiply(unsigned char *a, unsigned char *b, unsigned char *c){
  for (int i=0; i < 6; i++) c[i] = b[a[i]];
}


