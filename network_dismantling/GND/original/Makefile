# Where Boost is installed. The default is the active environment
PREFIX ?= $(CONDA_PREFIX)
CXX ?= g++

# Without contractions, the rounding does not depend on the processor
FLAGS=-Wall -O3 -march=native -ffp-contract=off -std=gnu++17
BIN=GND

all: $(BIN)

GND: GND.cpp GND.h
	${CXX} ${FLAGS} GND.cpp -I$(PREFIX)/include -L$(PREFIX)/lib -Wl,-rpath,$(PREFIX)/lib -lboost_program_options -o $@

clean:
	rm -f $(BIN) *.o
