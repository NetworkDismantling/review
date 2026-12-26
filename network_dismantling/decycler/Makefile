PYTHON_VERSION := $(shell python -c "import sys;t='{v[0]}.{v[1]}'.format(v=list(sys.version_info[:2]));sys.stdout.write(t)")
PYTHON_LOCATION := $(CONDA_PREFIX)
#PYTHON_INC := $(PYTHON_LOCATION)/include/python$(PYTHON_VERSION)m
PYTHON_INC := $(PYTHON_LOCATION)/include/python$(PYTHON_VERSION)
BOOST_INC := $(PYTHON_LOCATION)/include/
BOOST_LIB_LOCATION := $(PYTHON_LOCATION)/lib
BOOST_LIB_VERSION := $(shell python -c "import sys;t='{v[0]}.{v[1]}'.format(v=list(sys.version_info[:2]));sys.stdout.write(t.replace('.', ''))")
BOOST_LIB_FILE := boost_python$(BOOST_LIB_VERSION)

# Allow overriding compiler (e.g., CXX=clang++ make)
CXX ?= g++

FLAGS := -Wall -O3 -march=native -g -Wno-deprecated -Wno-deprecated-declarations -DBOOST -std=gnu++14
CInc := -I$(BOOST_INC) -I.
CLinkFlags = -L$(BOOST_LIB_LOCATION) -Wl,-rpath,$(BOOST_LIB_LOCATION) -lboost_program_options

# Apple clang has no OpenMP runtime: build the serial version there. Set OMP=0 to do so elsewhere.
ifeq ($(shell uname -s),Darwin)
	OMP ?= 0
else
	OMP ?= 1
endif

ifeq ($(OMP),1)
	FLAGS += -fopenmp -DOMP
else
	FLAGS += -Wno-unknown-pragmas
endif

BIN=decycler reverse-greedy

all: $(BIN)

decycler: decycler.cpp proba.hpp real_type.hpp mes.hpp
	${CXX} ${FLAGS} ${CInc} decycler.cpp ${LIBS} -o $@ $(CLinkFlags)

reverse-greedy: reverse-greedy.cpp real_type.hpp
	${CXX} ${FLAGS} ${CInc} reverse-greedy.cpp ${LIBS} -o $@ $(CLinkFlags)
clean:
	rm -f $(BIN) *.o

