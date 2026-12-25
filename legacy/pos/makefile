CC = g++
CFLAGS=-I.
DEPS = cubedefs.h cubepos.h
SRC = cubepos.cpp

all: cubepos

debug: CFLAGS += -g
debug: SRC += cubepos_test.cpp

debug: $(DEPS)
	$(CC) $(CFLAGS) -o cubepos_test ${SRC}

cubepos: $(DEPS)
	$(CC) $(CFLAGS) -o $@ ${SRC}

#%.o: %.c $(DEPS)
#	$(CC) -c $(CFLAGS) -o $@ $<

clean:
	rm *.o cubepos
