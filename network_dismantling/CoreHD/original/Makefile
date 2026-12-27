# Where Boost is installed. The default is the active environment
PREFIX ?= $(CONDA_PREFIX)
CXX ?= g++

FLAGS=-Wall -O3 -march=native -std=gnu++11
BIN=coreHD

all: $(BIN)

coreHD: TAbyTwoCoreV01.cpp zhjrandom.h
	${CXX} ${FLAGS} TAbyTwoCoreV01.cpp -I$(PREFIX)/include -L$(PREFIX)/lib -Wl,-rpath,$(PREFIX)/lib -lboost_program_options -o $@

clean:
	rm -f $(BIN) *.o
