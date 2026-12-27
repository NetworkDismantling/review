CXX ?= g++

# Boost is the one of the environment
PREFIX ?= $(CONDA_PREFIX)

# The published results were computed on processors with fused multiply-add, that GCC uses wherever it can:
# without it the rounding is different, and so are some of the nodes
FLAGS = -O3 -march=native -ffp-contract=fast -std=gnu++14 -isystem $(PREFIX)/include
LINK_FLAGS = -L$(PREFIX)/lib -Wl,-rpath,$(PREFIX)/lib -lboost_program_options
BIN = decycler reverse-greedy

all: $(BIN)

decycler: decycler.o random_engine.o
	$(CXX) $^ -o $@ $(LINK_FLAGS)

reverse-greedy: reverse-greedy.o
	$(CXX) $^ -o $@ $(LINK_FLAGS)

%.o: %.cpp $(wildcard *.hpp *.h)
	$(CXX) $(FLAGS) -c $< -o $@

clean:
	rm -f $(BIN) *.o
