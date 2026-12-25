// cubepos.h : A header file for cubepos class
//
#include "cubedefs.h"
#include <stdio.h>
#include <cstring>
#ifndef CUBE_POS
#define CUBE_POS

extern const class cubepos identity_cube;
/*
Top      Middle   Bottom
Edge Reps:
# 0 #    4 # 5    # 8 #
1 # 2    # # #    9 # 10
# 3 #    6 # 7    # 11 # 

Corner Reps:
0 # 1    # # #    4 # 5
# # #    # # #    # # #
2 # 3    # # #    6 # 7
*/
class cubepos{
  public:
    #pragma member declarations  
    unsigned char corners[8];
    unsigned char edges[12];
    static unsigned char corner_orient_inc[CUBIES], corner_orient_dec[CUBIES], corner_orient_neg_strip[CUBIES], mod24[2*CUBIES];
    static unsigned char inv_move[NMOVES];
    static char faces[FACES];
    static unsigned char face_map[M][FACES], move_map[M][NMOVES];
    static unsigned char invm[M], mm[M][M];
    static unsigned char rot_edge[M][CUBIES], rot_corner[M][CUBIES]; 
    static unsigned char canon_seq[CANONSEQSTATES][NMOVES];
    static int canon_seq_mask[CANONSEQSTATES];
    static int canon_seq_mask_ext[CANONSEQSTATES];

#pragma member instantiations
    //These define the permutations of the corners for a clockwise rotation of each face in the order: U,F,R,D,B,L 

    #pragma method instantiations
    inline bool operator< (const cubepos &cp) const {
      return std::memcmp(this, &(cp), sizeof(cp)) < 0;
    }
    inline bool operator== (const cubepos &cp) const {
      return std::memcmp(this, &(cp), sizeof(cp)) == 0;
    }
    inline bool operator!= (const cubepos &cp) const {
      return std::memcmp(this, &(cp), sizeof(cp)) != 0;
    }
    static inline int edge_perm (int cubieval){
      return cubieval >> 1;
    }
    static inline int edge_orient(int cubieval){
      return cubieval & 1;
    }
    static inline int corner_perm ( int cubieval){
      return cubieval & 7;
    }
    static inline int corner_orient(int cubieval){
      return cubieval >>3;
    }
    static inline int edge_flip(int cubieval){
      return cubieval ^ 1;
    }
    static inline int edge_val(int perm, int ori){
      return perm * 2 + ori;
    }
    static inline int corner_val(int perm, int ori){
      return ori * 8 + perm;
    }
    static inline int edge_orient_add(int cv1, int cv2){
      return cv1 ^ edge_orient(cv2);
    }
    static inline int corner_orient_add(int cv1, int cv2){
      return mod24[cv1 + (cv2 & 24)];
    }
    static inline int corner_orient_sub(int cv1, int cv2){
      return cv1 + corner_orient_neg_strip[cv2];
    }
    static inline int next_cs(int cs, int mv){
      return canon_seq[cs][mv];
    }
    static inline int cs_mask(int cs){
      return canon_seq_mask[cs];
    }
    static inline int cs_mask_ext(int cs){
      return canon_seq_mask_ext[cs];
    }
      
    #pragma method declarations
    void move(int move);
    void movepc(int move);
    static void init();
    inline cubepos(const cubepos &cp = identity_cube){
      *this = cp;
    }
    static moveseq invert_sequence(const moveseq &sequence);
    void invert_into(cubepos &dst) const;

    static int invert_move(int move){
      return inv_move[move];
    }

    static void mul(const cubepos &a, const cubepos &b, cubepos &r);
    inline static void mulpc(const cubepos &a, const cubepos &b, cubepos &r){
      mul(b,a,r);
    }
    
    static void skip_whitespace(const char *&p);
    static int parse_face(const char *&p);
    static int parse_face(char f);
    static void append_face(char *&p, int f){
      *p++ = faces[f];
    }
    static int parse_move(const char *&p);
    static void append_move(char *&p, int mv);
    static moveseq parse_moveseq(const char *&p);
    static void append_moveseq(char *&p, const moveseq &seq);
    static char* moveseq_string(const moveseq &seq); 
    const char *parse_Singmaster(const char *p);
    char *Singmaster_string() const;
    cubepos(int,int,int);
    void remap_into(int m, cubepos &dst) const;
    void canon_into48(cubepos &dst) const;
    void canon_into48_aux(cubepos &dst) const;
    void canon_into96(cubepos &dst) const;
    void randomise();
};

static cubepos cubepos_init_hack(1,2,3);
static int parse_cubie(const char *&p);
static int parse_corner(const char *&p);
static int parse_edge(const char *&p);
static void parse_corner_to_facemap(const char *p, unsigned char *a);
static void face_map_multiply(unsigned char *a, unsigned char *b, unsigned char *c);
#endif 

