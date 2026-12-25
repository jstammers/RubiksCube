//
// cubedefs.h : A collection of useful definitions
//

#ifndef CUBEDEFS
#define CUBEDEFS value
#include <vector>
#include <stdlib.h>
const int NMOVES =  18;
const int TWISTS = 3;
const int FACES = 6;
const int M = 48;
const int CUBIES = 24;

const int ALLMOVEMASK = (1 << NMOVES) - 1;
const int ALLMOVEMASK_EXT = (1 << NMOVES) - 1;
const int CANONSEQSTATES = FACES + 1;
const int CANONSEQSTART = 0;

void error (const char *s);

inline double myrand(){
  return drand48();
}

inline int random_move(){
  return (int)(NMOVES * myrand());
}

inline int random_move_ext(){
  return (int)(NMOVES * myrand());
}

double walltime();
double duration();

typedef std::vector<int> moveseq;
typedef enum { U = 0,
  U2,
  U3,
  D,
  D2,
  D3,
  F1,
  F2,
  F3,
  B,
  B2,
  B3,
  R,
  R2,
  R3,
  L,
  L2,
  L3
} MOVE;

#endif /* ifndef CUBEDEFS */
