CC ?= gcc
CXX ?= g++

# rand() and srand() are those of random_engine.cpp: the numbers do not depend on the system.
# Without contractions, the rounding does not depend on the processor
FLAGS=-O3 -ffp-contract=off
CFLAGS=$(FLAGS) -std=gnu11 -Drand=ndbench_rand -Dsrand=ndbench_srand
OBJECTS=exploimmun.o rng.o networks.o scores.o newman_ziff.o random_engine.o
BIN=exploimmun

all: $(BIN)

$(BIN): $(OBJECTS)
	$(CXX) $(OBJECTS) -lm -o $@

%.o: %.c $(wildcard *.h)
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.cpp
	$(CXX) $(FLAGS) -c $< -o $@

clean:
	rm -f $(BIN) *.o
